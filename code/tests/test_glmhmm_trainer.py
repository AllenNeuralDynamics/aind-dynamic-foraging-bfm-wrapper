"""GLMHMMTrainer: data marshalling, GRU-identical scoring, and an end-to-end fit."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from base.types import DatasetBundle
from model_trainers.glmhmm_trainer import _pack, _sessions, score_sessions
from utils.multisubject import compute_train_eval_session_ids

try:
    import aind_dynamic_foraging_models.glm_hmm  # noqa: F401

    from model_trainers.glmhmm_trainer import GLMHMMTrainer

    HAS_GLMHMM = True
    # Prior.mean (the global-centred refit prior) arrived in foraging-models 0.27.0.
    HAS_PRIOR_MEAN = "mean" in aind_dynamic_foraging_models.glm_hmm.Prior._fields
    # Prior.transition_concentration (a centred transition prior) arrived after 0.27.1.
    HAS_TRANSITION_CONCENTRATION = (
        "transition_concentration" in aind_dynamic_foraging_models.glm_hmm.Prior._fields)
except ImportError:  # pragma: no cover - exercised only without the glmhmm extra
    HAS_GLMHMM = HAS_PRIOR_MEAN = HAS_TRANSITION_CONCENTRATION = False


def _make_frame(subjects=("m0", "m1", "m2"), n_sessions=4, n_trials=80, seed=0, stage=True):
    """A trial frame shaped like the wrapper's raw dataframe, with ignores and blocks of
    disengagement so a two-state model has something to find."""
    rng = np.random.default_rng(seed)
    rows = []
    for subject in subjects:
        for session in range(n_sessions):
            engaged = True
            for trial in range(n_trials):
                if rng.random() < 0.05:
                    engaged = not engaged
                if engaged:
                    response = int(rng.random() < 0.6)
                else:
                    response = 2 if rng.random() < 0.7 else int(rng.integers(0, 2))
                row = {
                    "subject_id": subject,
                    "ses_idx": f"{subject}_s{session}",
                    "trial": trial,
                    "animal_response": response,
                    "earned_reward": bool(response != 2 and rng.random() < 0.4),
                }
                if stage:
                    row["current_stage_actual"] = "STAGE_FINAL" if session >= 2 else "STAGE_2"
                rows.append(row)
    return pd.DataFrame(rows)


def _split(frame):
    """The loader's per-subject even/odd session split, as bundle metadata carries it."""
    train, evals = [], []
    for _, rows in frame.groupby("subject_id", sort=False):
        ids = list(dict.fromkeys(rows["ses_idx"]))
        t, e = compute_train_eval_session_ids(ids, 2)
        train += t
        evals += e
    return {"train_session_ids": train, "eval_session_ids": evals, "ignore_policy": "include"}


class TestSessions(unittest.TestCase):
    """Session extraction keeps every trial and follows the loader's order."""

    def test_keeps_ignores_and_order(self):
        """All trials, including ignores, in the requested session order."""
        frame = _make_frame()
        records = _sessions(frame, ["m1_s2", "m0_s0"])
        self.assertEqual([r["ses_idx"] for r in records], ["m1_s2", "m0_s0"])
        self.assertEqual(len(records[0]["choices"]), 80)
        self.assertIn(2, set(np.concatenate([r["choices"] for r in records])))
        self.assertEqual(records[0]["subject_id"], "m1")
        self.assertEqual(records[0]["stage"][0], "STAGE_FINAL")

    def test_trials_are_sorted_within_a_session(self):
        """Rows out of order come back sorted by trial."""
        frame = _make_frame().sample(frac=1.0, random_state=0)
        record = _sessions(frame, ["m0_s1"])[0]
        np.testing.assert_array_equal(record["trial"], np.arange(80))

    def test_missing_columns_and_bad_codes_raise(self):
        """A frame without the required columns, or with an unknown response, fails."""
        with self.assertRaises(ValueError):
            _sessions(pd.DataFrame({"subject_id": ["m0"]}), ["s"])
        frame = _make_frame()
        frame.loc[0, "animal_response"] = 5
        with self.assertRaises(ValueError):
            _sessions(frame, ["m0_s0"])


class TestScoring(unittest.TestCase):
    """Scores go through rnn_utils and the GRU's own three-way decomposition."""

    def setUp(self):
        """Two sessions with known predictive probabilities."""
        self.records = _sessions(_make_frame(n_trials=30), ["m0_s0", "m0_s1"])
        rng = np.random.default_rng(1)
        self.log_probs = [np.log(rng.dirichlet(np.ones(3), size=len(r["choices"])))
                          for r in self.records]

    def test_matches_the_geometric_mean_of_observed_probabilities(self):
        """eval_likelihood = exp(mean log p(observed)); the log-lik sum pools exactly."""
        scores = score_sessions(self.records, self.log_probs)
        observed = np.concatenate([lp[np.arange(len(r["choices"])), r["choices"]]
                                   for r, lp in zip(self.records, self.log_probs)])
        self.assertEqual(scores["num_eval_trials"], 60)
        self.assertAlmostEqual(scores["eval_log_lik_sum"], observed.sum(), places=8)
        self.assertAlmostEqual(scores["eval_likelihood"], np.exp(observed.mean()), places=5)

    def test_decomposition_keys_and_lr_engaged(self):
        """LR_engaged renormalises over left/right on engaged trials, as for the GRU."""
        scores = score_sessions(self.records, self.log_probs)
        for key in ("eval_likelihood_LR_engaged", "eval_likelihood_engage",
                    "engage_ignore_base_rate", "engage_ignore_pr_auc"):
            self.assertIn(key, scores)
        lr = []
        for r, lp in zip(self.records, self.log_probs):
            p = np.exp(lp[:, :2])
            p /= p.sum(1, keepdims=True)
            engaged = r["choices"] != 2
            lr.append(np.log(p[np.flatnonzero(engaged), r["choices"][engaged]]))
        self.assertAlmostEqual(scores["eval_likelihood_LR_engaged"],
                               np.exp(np.concatenate(lr).mean()), places=5)

    def test_mask_restricts_the_scored_trials(self):
        """A mask scores only the selected trials, with padding still masked."""
        scores = score_sessions(self.records, self.log_probs,
                                lambda r: np.arange(len(r["choices"])) < 10)
        self.assertEqual(scores["num_eval_trials"], 20)
        labels, logits = _pack(self.records, self.log_probs)
        self.assertEqual(labels.shape, (30, 2, 1))
        self.assertEqual(logits.shape, (30, 2, 3))


@unittest.skipUnless(HAS_GLMHMM, "needs aind-dynamic-foraging-models[glmhmm]")
class TestFit(unittest.TestCase):
    """End to end on a small synthetic cohort."""

    class _Run:
        """Captures summary keys and logged objects like a W&B run."""

        def __init__(self):
            """Empty summary and log."""
            self.summary, self.logged = {}, []

        def log(self, payload, **_):
            """Record a log call."""
            self.logged.append(payload)

        def log_artifact(self, artifact):
            """Record an uploaded artifact."""
            self.logged.append(artifact)

    def _bundle(self, ignore_policy="include"):
        """Training cohort m0-m2 and held-out cohort h0-h1, split as the loader splits."""
        train = _make_frame(("m0", "m1", "m2"), seed=0)
        heldout = _make_frame(("h0", "h1"), seed=1)
        metadata = {**_split(train), "ignore_policy": ignore_policy}
        return DatasetBundle(
            raw=train, train_set=None, eval_set=None, metadata=metadata,
            extras={"heldout_raw": heldout, "heldout_metadata": _split(heldout)},
        )

    def _trainer(self, out, **kwargs):
        """A small, fast configuration."""
        settings = dict(num_states=2, n_lags=2, num_restarts=2, max_em_iters=25,
                        output_dir=out, seed=0)
        settings.update(kwargs)
        return GLMHMMTrainer(**settings)

    def test_fit_reports_every_key_and_writes_artifacts(self):
        """Zero-shot, matched, decomposition, stage split, selection score, and files."""
        with tempfile.TemporaryDirectory() as out:
            run = self._Run()
            summary = self._trainer(out).fit(self._bundle(), loggers={"wandb": run})
            for key in (
                "heldout/eval_likelihood", "heldout/zero_shot/eval_likelihood",
                "heldout/final/eval_likelihood", "heldout/final/eval_likelihood_LR_engaged",
                "heldout/final/eval_likelihood_engage", "heldout/final/engage_ignore_pr_auc",
                "heldout/eval_log_lik_sum", "heldout/num_eval_trials",
                "heldout/final/eval_likelihood_mature", "heldout/final/eval_likelihood_nonmature",
                "heldout/train_likelihood", "glmhmm/select/eval_likelihood",
                "glmhmm/global/log_joint",
            ):
                self.assertIn(key, summary)
                self.assertIn(key, run.summary)
            for key in ("heldout/eval_likelihood", "heldout/zero_shot/eval_likelihood"):
                self.assertTrue(1 / 3 < summary[key] < 1, (key, summary[key]))
            # The GRU's zero-shot key covers every held-out session; ours covers eval only.
            self.assertNotIn("heldout/test_likelihood", summary)
            self.assertEqual(summary["heldout/zero_shot/num_eval_trials"],
                             summary["heldout/num_eval_trials"])
            # Matched scores the held-out cohort's eval (odd) sessions: 2 subjects x 2 x 80.
            self.assertEqual(summary["heldout/num_eval_trials"], 2 * 2 * 80)
            self.assertEqual(summary["heldout/num_eval_subjects"], 2)
            self.assertEqual(summary["heldout/eval_likelihood"],
                             summary["heldout/final/eval_likelihood"])
            self.assertTrue(any("heldout/per_subject" in p for p in run.logged))
            folder = Path(out) / "glmhmm"
            record = json.loads((folder / "fit.json").read_text())
            self.assertEqual(sorted(record["subjects"]), ["h0", "h1"])
            per_subject = pd.read_csv(folder / "heldout_per_subject.csv")
            self.assertEqual(int(per_subject["n_eval_trials"].sum()),
                             summary["heldout/num_eval_trials"])
            # Iteration counts are EM updates: never more than max_em_iters (25 here), and one
            # fewer than the log-joint trace, which also holds the starting point.
            self.assertLessEqual(summary["glmhmm/global/em_iters"], 25)
            self.assertEqual(summary["glmhmm/global/em_iters"],
                             len(record["global_log_joint_trace"]) - 1)
            self.assertTrue((per_subject["em_iters"] <= 25).all())
            trials = pd.read_parquet(folder / "heldout_trials.parquet")
            self.assertEqual(len(trials), 2 * 4 * 80)  # every held-out session, both splits
            probs = np.exp(trials[["logp_left", "logp_right", "logp_ignore"]].to_numpy())
            np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-5)
            np.testing.assert_allclose(trials[["smoothed_0", "smoothed_1"]].sum(1), 1.0,
                                       atol=1e-5)
            # The output folder is uploaded to W&B, so it outlives the local results.
            artifacts = [p for p in run.logged if getattr(p, "type", None) == "glmhmm-output"]
            self.assertEqual(len(artifacts), 1)
            self.assertTrue(artifacts[0].name.startswith("glmhmm-output-"))
            self.assertLessEqual({"fit.json", "heldout_per_subject.csv", "heldout_trials.parquet"},
                                 set(artifacts[0].manifest.entries))
            self.assertEqual(artifacts[0].metadata["num_states"], 2)

    def test_a_failed_artifact_upload_keeps_the_fit(self):
        """W&B refusing the artifact logs a warning; the fit, scores and files stand."""
        with tempfile.TemporaryDirectory() as out:
            run = self._Run()

            def refuse(artifact):
                """Fail like an unreachable W&B."""
                raise ConnectionError("W&B unreachable")

            run.log_artifact = refuse
            with self.assertLogs("model_trainers.glmhmm_trainer", level="WARNING") as logs:
                summary = self._trainer(out, num_states=1).fit(self._bundle(),
                                                               loggers={"wandb": run})
            self.assertTrue(any("could not log the output artifact" in m for m in logs.output))
            self.assertEqual(run.summary["heldout/eval_likelihood"],
                             summary["heldout/eval_likelihood"])
            self.assertTrue((Path(out) / "glmhmm" / "fit.json").exists())

    def test_workers_do_not_change_the_fit(self):
        """Restarts and refits run in threads give exactly the one-at-a-time scores."""
        scores = []
        for workers in (1, 3):
            with tempfile.TemporaryDirectory() as out:
                scores.append(self._trainer(out, num_workers=workers,
                                            save_posteriors=False).fit(self._bundle()))
        serial, parallel = scores
        for key in ("glmhmm/global/restart_log_joints", "glmhmm/global/restart_converged",
                    "glmhmm/select/eval_likelihood", "heldout/eval_likelihood",
                    "heldout/final/eval_likelihood_LR_engaged", "heldout/eval_log_lik_sum"):
            self.assertEqual(serial[key], parallel[key], key)
        self.assertEqual(len(serial["glmhmm/global/restart_converged"]), 2)
        with self.assertRaises(ValueError):
            self._trainer("unused", num_workers=0)

    def test_a_loaded_global_fit_reproduces_the_scores(self):
        """Loading an earlier run's global fit gives that run's selection and held-out scores."""
        import shutil

        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as fits, \
                tempfile.TemporaryDirectory() as second:
            original = self._trainer(first, save_posteriors=False).fit(self._bundle())
            shutil.copy(Path(first) / "glmhmm" / "fit.json", Path(fits) / "hurdle_K2_L2.json")
            rescored = self._trainer(second, save_posteriors=False,
                                     global_fit_dir=fits).fit(self._bundle())
            self.assertEqual(len(rescored["glmhmm/global/loaded_sha256"]), 64)
            for key in ("glmhmm/global/log_joint", "glmhmm/select/eval_likelihood",
                        "heldout/eval_likelihood", "heldout/zero_shot/eval_likelihood"):
                # the GRU-shared scoring code works in float32
                self.assertAlmostEqual(original[key], rescored[key], places=6, msg=key)
            with self.assertRaises(ValueError):   # a file fitted with another K is refused
                shutil.copy(Path(fits) / "hurdle_K2_L2.json", Path(fits) / "hurdle_K3_L2.json")
                self._trainer(second, num_states=3, global_fit_dir=fits).fit(self._bundle())
            with self.assertRaises(ValueError):   # and so is one fitted with another global prior
                self._trainer(second, prior_sigma_global=1.0,
                              global_fit_dir=fits).fit(self._bundle())
            # ... and one fitted on other training sessions: by the data digest, or for files
            # written before it, by the training-trial count.
            saved_path = Path(fits) / "hurdle_K2_L2.json"
            saved = json.loads(saved_path.read_text())
            for edit in ({"glmhmm/global/train_data_sha256": "0" * 64},
                         {"glmhmm/global/train_data_sha256": None,
                          "glmhmm/global/num_train_trials": 1}):
                changed = {**saved, "summary": {**saved["summary"], **edit}}
                if changed["summary"]["glmhmm/global/train_data_sha256"] is None:
                    del changed["summary"]["glmhmm/global/train_data_sha256"]
                saved_path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    self._trainer(second, global_fit_dir=fits).fit(self._bundle())
            legacy = {**saved, "summary": dict(saved["summary"])}
            del legacy["summary"]["glmhmm/global/train_data_sha256"]
            saved_path.write_text(json.dumps(legacy))
            with self.assertLogs("model_trainers.glmhmm_trainer", "WARNING"):
                old_file = self._trainer(second, save_posteriors=False,
                                         global_fit_dir=fits).fit(self._bundle())
            self.assertEqual(old_file["glmhmm/global/loaded_data_check"], "num_train_trials")
            self.assertNotIn("glmhmm/global/train_data_sha256", old_file)   # never vouched for
            self.assertEqual(rescored["glmhmm/global/train_data_sha256"],
                             original["glmhmm/global/train_data_sha256"])
            self.assertEqual(rescored["glmhmm/global/loaded_data_check"], "train_data_sha256")

    def test_split_states_keep_the_smaller_fit_likelihood(self):
        """Each state split into equal copies, with no noise, predicts exactly as the K0 fit."""
        from aind_dynamic_foraging_models.glm_hmm import (
            GLMHMM,
            make_buckets,
            predictive_log_probs,
        )
        from jax.experimental import enable_x64

        from model_trainers.glmhmm_trainer import _split_states

        bundle = self._bundle()
        with tempfile.TemporaryDirectory() as out:
            self._trainer(out, save_posteriors=False,
                          select_on_train_subjects=False).fit(bundle)
            saved = json.loads((Path(out) / "glmhmm" / "fit.json").read_text())["global"]
        arrays = {"initial_probs": np.asarray(saved["initial_probs"]),
                  "transition_matrix": np.asarray(saved["transition_matrix"]),
                  **{k: np.asarray(v) for k, v in saved["emissions"].items()}}
        records = _sessions(bundle.raw, bundle.metadata["train_session_ids"])
        buckets = make_buckets([(r["choices"], r["rewards"]) for r in records], 2)

        def log_lik(num_states, start):
            """Summed one-step predictive log probability of the observed choices."""
            model = GLMHMM(num_states, 2, "hurdle")
            with enable_x64():
                params, _ = model.initialize(**start)
            lp = predictive_log_probs(model, params, buckets)
            return sum(lp[i][np.arange(len(r["choices"])), r["choices"]].sum()
                       for i, r in enumerate(records))

        reference = log_lik(2, arrays)
        for num_states in (4, 6):
            split = _split_states(arrays, num_states)
            self.assertEqual(split["transition_matrix"].shape, (num_states, num_states))
            np.testing.assert_allclose(split["transition_matrix"].sum(1), 1.0, rtol=1e-12)
            np.testing.assert_allclose(log_lik(num_states, split), reference, rtol=1e-10)
        for num_states in (2, 3):   # not a larger multiple of K0 = 2
            with self.assertRaises(ValueError):
                _split_states(arrays, num_states)

    def test_a_global_fit_started_from_a_smaller_fit(self):
        """init_fit: start 0 is the noiseless split; the kept fit is never below its start."""
        import hashlib

        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self._trainer(first, save_posteriors=False,
                          select_on_train_subjects=False).fit(self._bundle())
            seed = Path(first) / "glmhmm" / "fit.json"
            grown = self._trainer(second, num_states=4, save_posteriors=False,
                                  init_fit=str(seed)).fit(self._bundle())
            joints = grown["glmhmm/global/restart_log_joints"]
            self.assertEqual(len(joints), 1 + 2)   # the noiseless split + num_restarts
            self.assertEqual(grown["glmhmm/global/log_joint"], max(joints))
            # EM never lowers the log joint: the floor is the split's own K-state log joint.
            self.assertGreaterEqual(joints[0], grown["glmhmm/global/init_fit_start_log_joint"])
            self.assertGreaterEqual(grown["glmhmm/global/log_joint"],
                                    grown["glmhmm/global/init_fit_start_log_joint"])
            self.assertEqual(grown["glmhmm/global/init_fit"], str(seed))
            self.assertEqual(grown["glmhmm/global/init_fit_num_states"], 2)
            self.assertEqual(grown["glmhmm/global/init_fit_sha256"],
                             hashlib.sha256(seed.read_bytes()).hexdigest())
            self.assertEqual(grown["glmhmm/global/init_fit_data_check"], "train_data_sha256")
            self.assertIn("heldout/eval_likelihood", grown)
            record = json.loads((Path(second) / "glmhmm" / "fit.json").read_text())
            self.assertEqual(record["config"]["init_fit"], str(seed))
            self.assertEqual(np.asarray(record["global"]["transition_matrix"]).shape, (4, 4))
            # Refused: K not a larger multiple of K0, another emission or global prior, other
            # training sessions, and init_fit together with global_fit_dir.
            for kwargs in ({"num_states": 3}, {"num_states": 2}, {"emission": "reference"},
                           {"prior_sigma_global": 1.0}):
                with self.assertRaises(ValueError, msg=kwargs):
                    self._trainer(second, **{"num_states": 4, **kwargs},
                                  init_fit=str(seed)).fit(self._bundle())
            saved = json.loads(seed.read_text())
            saved["summary"]["glmhmm/global/train_data_sha256"] = "0" * 64
            seed.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                self._trainer(second, num_states=4, init_fit=str(seed)).fit(self._bundle())
            with self.assertRaises(ValueError):
                self._trainer(second, num_states=4, init_fit=str(seed), global_fit_dir=first)

    @unittest.skipUnless(HAS_PRIOR_MEAN, "needs aind-dynamic-foraging-models >= 0.27.0")
    def test_subject_prior_centre(self):
        """Centring the refit prior on the global weights changes the refits; others refused."""
        scores = {}
        for centre in ("zero", "global"):
            with tempfile.TemporaryDirectory() as out:
                scores[centre] = self._trainer(out, subject_prior_center=centre,
                                               save_posteriors=False).fit(self._bundle())
        self.assertEqual(scores["global"]["glmhmm/subject_prior_center"], "global")
        self.assertEqual(scores["zero"]["glmhmm/global/log_joint"],
                         scores["global"]["glmhmm/global/log_joint"])   # global fit untouched
        self.assertNotEqual(scores["zero"]["heldout/eval_likelihood"],
                            scores["global"]["heldout/eval_likelihood"])
        with self.assertRaises(ValueError):
            self._trainer("unused", subject_prior_center="mean")

    @unittest.skipUnless(HAS_TRANSITION_CONCENTRATION,
                         "needs aind-dynamic-foraging-models with Prior.transition_concentration")
    def test_subject_transition_strength(self):
        """A strong transition prior holds each refit's A at the global fit's; None is today's."""
        fits, scores = {}, {}
        for strength in (None, 1e8):
            with tempfile.TemporaryDirectory() as out:
                scores[strength] = self._trainer(out, transition_strength_subject=strength,
                                                 save_posteriors=False).fit(self._bundle())
                fits[strength] = json.loads((Path(out) / "glmhmm" / "fit.json").read_text())
        held = fits[1e8]
        A_global = np.asarray(held["global"]["transition_matrix"])
        for params in held["subjects"].values():
            np.testing.assert_allclose(params["transition_matrix"], A_global, atol=1e-4)
        free = [np.abs(np.asarray(p["transition_matrix"]) - A_global).max()
                for p in fits[None]["subjects"].values()]
        self.assertGreater(max(free), 1e-3)   # without the prior, the refits move A
        self.assertEqual(scores[1e8]["glmhmm/transition_strength_subject"], 1e8)
        self.assertIsNone(scores[None]["glmhmm/transition_strength_subject"])
        self.assertEqual(scores[None]["glmhmm/global/log_joint"],
                         scores[1e8]["glmhmm/global/log_joint"])   # global fit untouched
        for bad in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self._trainer("unused", transition_strength_subject=bad)

    def test_releasing_compiled_code_does_not_change_the_fit(self):
        """Clearing JAX's caches between every subject (#119) gives the same scores."""
        from unittest import mock

        import jax
        from model_trainers import glmhmm_trainer

        scores, calls = [], []
        real_clear = jax.clear_caches
        for every in (1000, 1):
            with tempfile.TemporaryDirectory() as out, \
                    mock.patch.object(glmhmm_trainer, "RELEASE_EVERY", every), \
                    mock.patch.object(jax, "clear_caches", side_effect=real_clear) as clear:
                scores.append(self._trainer(out, num_workers=2).fit(self._bundle()))
                calls.append(clear.call_count)
        default, released = scores
        for key in ("glmhmm/global/log_joint", "glmhmm/select/eval_likelihood",
                    "heldout/eval_likelihood", "heldout/eval_log_lik_sum"):
            self.assertEqual(default[key], released[key], key)
        # Global fit, then one release per subject in each refit phase and the posterior pass.
        self.assertGreater(calls[1], calls[0])
        self.assertGreaterEqual(calls[1], 1 + 3 + 2 + 2)

    @unittest.skipUnless(Path("/proc/self/maps").exists(), "memory maps are read from Linux /proc")
    def test_releasing_compiled_code_returns_its_memory_maps(self):
        """Many bucket shapes compiled, then released: the process's map count falls back (#119)."""
        from aind_dynamic_foraging_models.glm_hmm import GLMHMM, fit_em, make_buckets
        from model_trainers.glmhmm_trainer import _release_compiled

        def maps():
            with open("/proc/self/maps") as f:
                return sum(1 for _ in f)

        model = GLMHMM(2, 2, "hurdle")
        params, props = model.initialize()
        rng = np.random.default_rng(0)
        _release_compiled("setup")
        before = maps()
        for n_trials in range(64, 64 * 13, 64):       # 12 bucket shapes, each compiled anew
            choices = rng.integers(0, 3, n_trials)
            fit_em(model, params, props, make_buckets([(choices, rng.random(n_trials) < 0.4)], 2),
                   max_iters=1)
        compiled = maps()
        _release_compiled("test")
        released = maps()
        self.assertGreater(compiled - before, 100)                 # compiling did map memory
        self.assertLess(released - before, (compiled - before) / 4)  # and releasing returned it

    def test_per_subject_log_lik_sums_pool_to_the_headline(self):
        """Pooled per-subject log-lik sums and trial counts reproduce heldout/eval_likelihood."""
        with tempfile.TemporaryDirectory() as out:
            summary = self._trainer(out, num_states=1, save_posteriors=False).fit(
                self._bundle())
            per_subject = pd.read_csv(Path(out) / "glmhmm" / "heldout_per_subject.csv")
            pooled = np.exp(per_subject["eval_log_lik_sum"].sum()
                            / per_subject["n_eval_trials"].sum())
            self.assertAlmostEqual(pooled, summary["heldout/eval_likelihood"], places=5)

    def test_reference_emission_runs(self):
        """The reference parameterisation goes through the same protocol."""
        with tempfile.TemporaryDirectory() as out:
            summary = self._trainer(out, emission="reference", select_on_train_subjects=False,
                                    save_posteriors=False).fit(self._bundle())
            self.assertTrue(1 / 3 < summary["heldout/eval_likelihood"] < 1)
            self.assertNotIn("glmhmm/select/eval_likelihood", summary)

    def test_a_failed_parquet_write_keeps_scores_and_fit_json(self):
        """No parquet engine: W&B still gets every score, and fit.json is written."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as out:
            run = self._Run()
            with mock.patch.object(pd.DataFrame, "to_parquet",
                                   side_effect=ImportError("no parquet engine")):
                with self.assertLogs("model_trainers.glmhmm_trainer", level="ERROR"):
                    summary = self._trainer(out, num_states=1).fit(self._bundle(),
                                                                   loggers={"wandb": run})
            self.assertIn("heldout/eval_likelihood", run.summary)
            self.assertEqual(run.summary["heldout/eval_likelihood"],
                             summary["heldout/eval_likelihood"])
            self.assertTrue((Path(out) / "glmhmm" / "fit.json").exists())
            self.assertFalse((Path(out) / "glmhmm" / "heldout_trials.parquet").exists())

    def test_requires_ignores_included(self):
        """A two-way data config is refused: the model has an ignore outcome."""
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaises(ValueError):
                self._trainer(out).fit(self._bundle(ignore_policy="exclude"))

    def test_skips_heldout_without_a_cohort(self):
        """No held-out cohort: fit and selection run, held-out keys are absent."""
        bundle = self._bundle()
        bundle.extras = {}
        with tempfile.TemporaryDirectory() as out:
            summary = self._trainer(out, num_states=1).fit(bundle)
        self.assertNotIn("heldout/eval_likelihood", summary)
        self.assertIn("glmhmm/select/eval_likelihood", summary)


class TestRunnerWiring(unittest.TestCase):
    """glmhmm is a multisubject model type the runner hands the held-out cohort to."""

    def test_multisubject_type(self):
        """_is_multisubject_personalized_run accepts glmhmm."""
        from types import SimpleNamespace

        from training_runner import _is_multisubject_personalized_run

        cfg = SimpleNamespace(model=SimpleNamespace(
            type="glmhmm", architecture=SimpleNamespace(multisubject=True)))
        self.assertTrue(_is_multisubject_personalized_run(cfg))

    def test_heldout_loader_never_inherits_training_subject_ids(self):
        """Explicit training ids are cleared; an explicit held-out subset is honoured."""
        from types import SimpleNamespace

        from training_runner import _baseline_rl_heldout_loader_kwargs

        training_only = SimpleNamespace(subject_ids=["m0", "m1"], test_subject_ids=None)
        kwargs = _baseline_rl_heldout_loader_kwargs(training_only)
        self.assertIn("subject_ids", kwargs)
        self.assertIsNone(kwargs["subject_ids"])
        self.assertEqual(kwargs["split"], "heldout")
        subset = SimpleNamespace(subject_ids=["m0"], test_subject_ids=["h0", "h1"])
        self.assertEqual(_baseline_rl_heldout_loader_kwargs(subset)["subject_ids"], ["h0", "h1"])

    def test_missing_stage_column_warns_and_omits_the_split(self):
        """Without the stage column the split is absent and a warning says why."""
        if not HAS_GLMHMM:
            self.skipTest("needs aind-dynamic-foraging-models[glmhmm]")
        train = _make_frame(("m0", "m1"), stage=False)
        heldout = _make_frame(("h0",), seed=1, stage=False)
        bundle = DatasetBundle(raw=train, train_set=None, eval_set=None,
                               metadata=_split(train),
                               extras={"heldout_raw": heldout,
                                       "heldout_metadata": _split(heldout)})
        with tempfile.TemporaryDirectory() as out:
            trainer = GLMHMMTrainer(num_states=1, n_lags=2, max_em_iters=10, output_dir=out,
                                    select_on_train_subjects=False, save_posteriors=False)
            with self.assertLogs("model_trainers.glmhmm_trainer", level="WARNING") as logs:
                summary = trainer.fit(bundle)
        self.assertTrue(any("current_stage_actual" in line for line in logs.output))
        self.assertNotIn("heldout/final/eval_likelihood_mature", summary)


if __name__ == "__main__":
    unittest.main()
