"""Session-code headroom: leak guard, planted-δ recovery, δ = 0 check, test pairings."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from post_training_analysis.gru_step import GruStep  # noqa: E402
from post_training_analysis.session_code_headroom import (  # noqa: E402
    DeltaFitter,
    SessionBatch,
    check_zero_delta,
    convergence_summary,
    run_headroom,
    trial_log_likelihoods,
)

H, E, OBS = 6, 3, 2


def _toy_step(seed: int = 0, n_actions: int = 2) -> GruStep:
    rng = np.random.default_rng(seed)
    return GruStep(
        w_i=jnp.asarray(rng.normal(0, 0.8, (OBS + E, 3 * H)), dtype=jnp.float32),
        w_h=jnp.asarray(rng.normal(0, 0.4, (H, 3 * H)), dtype=jnp.float32),
        b=jnp.asarray(rng.normal(0, 0.1, (3 * H,)), dtype=jnp.float32),
        readout_w=jnp.asarray(rng.normal(0, 1.5, (H, n_actions)), dtype=jnp.float32),
        readout_b=jnp.zeros((n_actions,), dtype=jnp.float32),
    )


def _simulate(step: GruStep, context: np.ndarray, lengths, seed: int = 1):
    """Choices sampled from the toy model; reward random. Returns obs [T, S, 2], target [T, S]."""
    rng = np.random.default_rng(seed)
    S, T = len(lengths), int(max(lengths))
    obs = -np.ones((T, S, OBS), dtype=np.float32)
    target = -np.ones((T, S), dtype=int)
    for s, n in enumerate(lengths):
        h = jnp.zeros((H,))
        x = -np.ones(OBS, dtype=np.float32)
        for t in range(n):
            h = step.step(h, jnp.asarray(x), jnp.asarray(context[s]))
            p_right = float(1.0 / (1.0 + np.exp(-float(step.logit_diff(h)))))
            choice = int(rng.random() < p_right)
            obs[t, s] = x
            target[t, s] = choice
            x = np.array([choice, rng.integers(0, 2)], dtype=np.float32)
    return obs, target


def _batch(obs, target, context, subjects, sessions, scored=None, order_index=None) -> SessionBatch:
    scored = np.ones(len(sessions), dtype=bool) if scored is None else np.asarray(scored, dtype=bool)
    return SessionBatch(
        subject_id=tuple(subjects), session_id=tuple(sessions), obs=obs, target=target,
        context=np.asarray(context, dtype=np.float32), length=(target >= 0).sum(axis=0),
        scored=scored, order_index=None if order_index is None else np.asarray(order_index),
    )


class HeadroomTest(unittest.TestCase):
    def setUp(self) -> None:
        self.step = _toy_step()

    def test_planted_delta_is_recovered(self):
        base = np.zeros((2, E), dtype=np.float32)
        planted = np.array([[0.8, -0.6, 0.4], [-0.5, 0.7, -0.3]], dtype=np.float32)
        obs, target = _simulate(self.step, base + planted, [3000, 3000])
        fitter = DeltaFitter(self.step, n_steps=400, lr=0.05)
        delta, grad_norm = fitter.fit(obs, target, base, target >= 0, sigma=2.0)  # weak next to 3000 trials
        # Finite samples: each session's error is well under the planted size.
        error = np.linalg.norm(delta - planted, axis=1) / np.linalg.norm(planted, axis=1)
        self.assertTrue(np.all(error < 0.5), error)
        # z units: 3000 trials make the curvature about 1e3, so a norm below 1 is within 1e-3 of the optimum.
        self.assertTrue(np.all(grad_norm < 1.0), grad_norm)
        # A strong prior pulls δ toward 0 (the data still move it a little: 3000 trials).
        shrunk, _ = fitter.fit(obs, target, base, target >= 0, sigma=0.01)
        ratio = np.linalg.norm(shrunk, axis=1) / np.linalg.norm(delta, axis=1)
        self.assertTrue(np.all(ratio < 0.25), ratio)

    def test_test_a_never_sees_trials_after_n(self):
        context = np.zeros((3, E), dtype=np.float32)
        obs, target = _simulate(self.step, context, [200, 180, 220])
        fitter = DeltaFitter(self.step, n_steps=50, lr=0.05)
        kwargs = dict(n_fit=[40], lags=[1], sigmas=[1.0], min_scored=20, seed=0)
        batch = _batch(obs, target, context, ["m1", "m1", "m2"], ["m1_a", "m1_b", "m2_a"])
        _, deltas = run_headroom(fitter, batch, **kwargs)
        # Flip every label after trial 40, and its echo in the next observation.
        obs2, target2 = obs.copy(), target.copy()
        late = target2[40:] >= 0
        target2[40:][late] = 1 - target2[40:][late]
        obs2[41:, :, 0] = np.where(obs2[41:, :, 0] >= 0, 1 - obs2[41:, :, 0], obs2[41:, :, 0])
        _, deltas2 = run_headroom(fitter, _batch(obs2, target2, context, batch.subject_id, batch.session_id), **kwargs)
        cols = [c for c in deltas.columns if c.startswith("delta_")]
        a1 = deltas[deltas["kind"] == "A"][cols].to_numpy()
        a2 = deltas2[deltas2["kind"] == "A"][cols].to_numpy()
        np.testing.assert_array_equal(a1, a2)
        full1 = deltas[deltas["kind"] == "full"][cols].to_numpy()
        full2 = deltas2[deltas2["kind"] == "full"][cols].to_numpy()
        self.assertFalse(np.allclose(full1, full2))  # the check would catch a leak

    def test_pairings_and_scores(self):
        context = np.zeros((4, E), dtype=np.float32)
        obs, target = _simulate(self.step, context, [150, 160, 170, 140])
        fitter = DeltaFitter(self.step, n_steps=20, lr=0.05)
        # Session order 01 (fit), 03 (score), 05 (fit), 07 (score), listed out of order.
        sessions = ["m_2024-01-03", "m_2024-01-01", "m_2024-01-07", "m_2024-01-05"]
        scored = [True, False, True, False]
        batch = _batch(obs, target, context, ["m"] * 4, sessions, scored)
        scores, deltas = run_headroom(fitter, batch, n_fit=[25], lags=[1, 2, 3], sigmas=[0.5, 2.0],
                                      min_scored=50, seed=0)
        self.assertEqual(set(scores["session_id"]), {"m_2024-01-03", "m_2024-01-07"})  # scored only

        def pairs(test, k):
            rows = scores[(scores["test"] == test) & (scores["k"] == k) & (scores["sigma"] == 0.5)]
            return dict(zip(rows["session_id"], rows["source_session_id"]))

        self.assertEqual(pairs("B", 1), {"m_2024-01-03": "m_2024-01-01", "m_2024-01-07": "m_2024-01-05"})
        self.assertEqual(pairs("B", 2), {"m_2024-01-07": "m_2024-01-03"})
        self.assertEqual(pairs("B", 3), {"m_2024-01-07": "m_2024-01-01"})
        self.assertEqual(pairs("B_self", 0), {"m_2024-01-03": "m_2024-01-03", "m_2024-01-07": "m_2024-01-07"})
        rand = pairs("B_random", 0)
        self.assertTrue(all(k != v for k, v in rand.items()))
        other = scores[scores["test"] == "A_other"]
        self.assertTrue((other["session_id"] != other["source_session_id"]).all())
        a = scores[(scores["test"] == "A") & (scores["sigma"] == 0.5)].set_index("session_id")
        self.assertEqual(a.loc["m_2024-01-03", "n_scored"], 150 - 25)
        # ll_zero is the δ = 0 sum over the same trials (column 0 is m_2024-01-03).
        ll = np.asarray(trial_log_likelihoods(self.step, jnp.asarray(obs), jnp.asarray(target),
                                              jnp.asarray(context)))
        self.assertAlmostEqual(a.loc["m_2024-01-03", "ll_zero"], float(ll[25:150, 0].sum()), places=3)
        self.assertEqual(set(deltas["kind"]), {"A", "full", "half1", "half2"})
        full = deltas[(deltas["kind"] == "full") & (deltas["sigma"] == 0.5)]
        self.assertEqual(sorted(full["role"]), ["fit", "fit", "score", "score"])  # every session

    def test_chunked_fit_equals_one_batch(self):
        context = np.zeros((3, E), dtype=np.float32)
        obs, target = _simulate(self.step, context, [80, 90, 70])
        whole = DeltaFitter(self.step, n_steps=30, lr=0.05)
        chunked = DeltaFitter(self.step, n_steps=30, lr=0.05, max_columns=2)
        d1, _ = whole.fit(obs, target, context, target >= 0, sigma=0.5)
        d2, _ = chunked.fit(obs, target, context, target >= 0, sigma=0.5)
        np.testing.assert_allclose(d1, d2, atol=1e-5)
        batch = _batch(obs, target, context, ["m"] * 3, ["s1", "s2", "s3"])
        np.testing.assert_allclose(whole.session_ll(batch, d1, target >= 0),
                                   chunked.session_ll(batch, d1, target >= 0), rtol=1e-6)

    def test_lags_keep_gaps_of_sessions_without_a_role(self):
        context = np.zeros((3, E), dtype=np.float32)
        obs, target = _simulate(self.step, context, [120, 130, 110])
        fitter = DeltaFitter(self.step, n_steps=5, lr=0.05)
        # Full order 01 (fit), 03 (score), 05 (no role, not in the batch), 07 (score).
        batch = _batch(obs, target, context, ["m"] * 3, ["m_2024-01-01", "m_2024-01-03", "m_2024-01-07"],
                       scored=[False, True, True], order_index=[0, 1, 3])
        scores, _ = run_headroom(fitter, batch, n_fit=[25], lags=[1, 2, 3], sigmas=[1.0], min_scored=20, seed=0)

        def pairs(k):
            rows = scores[(scores["test"] == "B") & (scores["k"] == k)]
            return dict(zip(rows["session_id"], rows["source_session_id"]))

        self.assertEqual(pairs(1), {"m_2024-01-03": "m_2024-01-01"})  # 07's lag-1 source (05) is absent
        self.assertEqual(pairs(2), {"m_2024-01-07": "m_2024-01-03"})
        self.assertEqual(pairs(3), {"m_2024-01-07": "m_2024-01-01"})

    def test_a_control_sources_come_from_long_enough_sessions(self):
        context = np.zeros((3, E), dtype=np.float32)
        obs, target = _simulate(self.step, context, [200, 60, 210])
        fitter = DeltaFitter(self.step, n_steps=5, lr=0.05)
        batch = _batch(obs, target, context, ["m"] * 3, ["m_a", "m_b", "m_c"])
        for seed in range(5):  # any draw: the short session m_b is never a source
            scores, _ = run_headroom(fitter, batch, n_fit=[100], lags=[1], sigmas=[1.0], min_scored=50, seed=seed)
            other = scores[scores["test"] == "A_other"]
            self.assertEqual(dict(zip(other["session_id"], other["source_session_id"])),
                             {"m_a": "m_c", "m_c": "m_a"})

    def test_zero_delta_check_against_predictions(self):
        context = np.zeros((2, E), dtype=np.float32)
        obs, target = _simulate(self.step, context, [30, 25])
        batch = _batch(obs, target, context, ["m", "m"], ["s1", "s2"])
        ll = np.asarray(trial_log_likelihoods(self.step, jnp.asarray(obs), jnp.asarray(target),
                                              jnp.asarray(context)))
        rows = []
        for s, session in enumerate(batch.session_id):
            for t in range(int(batch.length[s])):
                p_obs = float(np.exp(ll[t, s]))
                p_right = p_obs if target[t, s] == 1 else 1 - p_obs
                rows.append({"session_id": session, "trial": t, "response": int(target[t, s]),
                             "p_left": 1 - p_right, "p_right": p_right})
        self.assertLess(check_zero_delta(self.step, batch, pd.DataFrame(rows)), 1e-5)
        bad = pd.DataFrame(rows)
        bad.loc[3, ["p_left", "p_right"]] = np.nan
        with self.assertRaises(ValueError):
            check_zero_delta(self.step, batch, bad)

    def test_zero_delta_check_with_ignored_trials(self):
        step = _toy_step(n_actions=3)
        context = np.zeros((2, E), dtype=np.float32)
        rng = np.random.default_rng(2)
        lengths = [30, 25]
        obs = -np.ones((30, 2, OBS), dtype=np.float32)
        target = -np.ones((30, 2), dtype=int)
        for s, n in enumerate(lengths):
            target[:n, s] = rng.integers(0, 3, n)  # 2 = ignore
            obs[1:n, s, 0] = target[: n - 1, s]
            obs[1:n, s, 1] = rng.integers(0, 2, n - 1)
        batch = _batch(obs, target, context, ["m", "m"], ["s1", "s2"])
        c_seq = jnp.broadcast_to(jnp.asarray(context)[None], (30,) + context.shape)
        probs = np.asarray(jax.nn.softmax(step.run(jnp.asarray(obs), c_seq) @ step.readout_w + step.readout_b))
        rows = [{"session_id": session, "trial": t, "response": int(target[t, s]), "p_left": probs[t, s, 0],
                 "p_right": probs[t, s, 1], "p_ignore": probs[t, s, 2]}
                for s, session in enumerate(batch.session_id) for t in range(lengths[s])]
        self.assertLess(check_zero_delta(step, batch, pd.DataFrame(rows)), 1e-5)

    def test_non_finite_gradient_norm_is_not_converged(self):
        deltas = pd.DataFrame({"kind": ["A"] * 3, "sigma": [1.0] * 3, "grad_norm": [0.001, np.nan, 0.02]})
        (row,) = convergence_summary(deltas, 0.01)
        self.assertEqual((row["n_fits"], row["n_non_finite"], row["n_not_converged"]), (3, 1, 2))
        self.assertAlmostEqual(row["max_grad_norm"], 0.02)


if __name__ == "__main__":
    unittest.main()
