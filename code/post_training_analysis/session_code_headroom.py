"""How much could a per-session code add? Fit a free session vector on a frozen GRU, score other trials.

Wrapper #139, studies #189 (study 19, variant ``headroom-e8``). The GRU's context is the subject
code plus the session offset (``gru_step.subject_context``). Here a free vector δ (one per
session, the size of the context) is added to that context, fitted with the model frozen, and
scored on trials it never saw, always against δ = 0 on the same trials:

* **A** — fit δ on the first ``N`` trials of a scored session (the sequence is cut at ``N``, so no
  later label can reach the fit) and score the rest. ``A_other`` scores the same trials with the
  δ fitted on the first ``N`` trials of another scored session of the same mouse: if it helps as
  much, the gain is a mis-fitted subject code, not something about the session.
* **B** — fit δ on all trials of every session of the mouse (fit and scored roles) and score each
  scored session with the δ of the session ``L`` places earlier in the mouse's own session order
  (``B``; ``L = 1`` is the session just before, of either role), or of a random other session
  of the mouse (``B_random``). The GRU restarts each session, so only δ carries anything across
  sessions. ``B_self`` scores a session with its own δ: an in-sample ceiling, not a test.
* **C** — fit δ on each half of a scored session (``half1``, ``half2``); the study compares their
  agreement within a session with their agreement across sessions of the mouse.

δ is a MAP fit of ``z = δ / σ``: summed negative log-likelihood of the fit trials + ‖z‖² / 2, Adam
with a cosine-decayed step (in units of σ, so the same at every σ). The final gradient norm with
respect to z is recorded per fit, and the manifest summarizes it per kind and σ. Every σ of the
grid is run (σ = multiplier × the spread of the held-out mice's subject codes); choosing σ
(e.g. by cross-fitting over mice) is the study's job.

Inputs: a finished source run (``--model-dir``) and a ``heldout_rescore`` output
(``--rescore-dir``) holding the tuned held-out subject codes. Every test scores only the
re-score's scored sessions; test B also fits δ on the fit (tuned) sessions as sources. Before any
fit the tool checks that its own forward pass with δ = 0 reproduces the re-score's per-trial
predictions.

Outputs in ``--output-dir``: ``scores.csv`` (one row per test, N or L, σ and scored session:
trials scored, summed log-likelihood with δ and with δ = 0), ``deltas.csv`` (every fitted δ with
its session's role and final gradient norm), ``manifest.json`` (inputs and their digests, grids,
the δ = 0 check, convergence per kind and σ).

Run from the wrapper's ``code/``::

    python -m post_training_analysis.session_code_headroom \\
        --model-dir <source run dir> --rescore-dir <heldout_rescore output> --output-dir <out>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionBatch:
    """Sessions as padded arrays (time first), with the model's own context per session."""

    subject_id: tuple[str, ...]
    session_id: tuple[str, ...]
    obs: np.ndarray  # [T, S, F] observation inputs (previous choice/reward; padding rows < 0)
    target: np.ndarray  # [T, S] int, the response; -1 on padding
    context: np.ndarray  # [S, E] subject code + session offset, as the model computes it
    length: np.ndarray  # [S] number of real trials
    scored: np.ndarray  # [S] bool, a scored session (else a fit session of the subject code)
    # [S] rank in the mouse's full session order, sessions without a role included; None when
    # the batch holds every session of each mouse (the rank is then the order within the batch).
    order_index: np.ndarray | None = None

    @property
    def n_sessions(self) -> int:
        return int(self.target.shape[1])

    def subset(self, cols: Sequence[int]) -> "SessionBatch":
        cols = list(cols)
        return SessionBatch(
            subject_id=tuple(self.subject_id[i] for i in cols),
            session_id=tuple(self.session_id[i] for i in cols),
            obs=self.obs[:, cols], target=self.target[:, cols], context=self.context[cols],
            length=self.length[cols], scored=self.scored[cols],
            order_index=None if self.order_index is None else self.order_index[cols],
        )


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ── Model pieces (pure jax, so δ is a plain input) ───────────────────────────────────────────


def trial_log_likelihoods(step: Any, obs: Any, target: Any, context: Any) -> Any:
    """log p(observed response) per trial, [T, S]; 0 where ``target`` < 0.

    ``context`` is [S, E], held fixed through each session. The readout reads the state after
    each input, as in the trained network.
    """
    import jax
    import jax.numpy as jnp

    c_seq = jnp.broadcast_to(context[None], (obs.shape[0],) + context.shape)
    states = step.run(obs, c_seq)
    logits = states @ step.readout_w + step.readout_b
    log_p = jax.nn.log_softmax(logits, axis=-1)
    safe = jnp.where(target >= 0, target, 0).astype(jnp.int32)
    picked = jnp.take_along_axis(log_p, safe[..., None], axis=-1)[..., 0]
    return jnp.where(target >= 0, picked, 0.0)


class DeltaFitter:
    """Compiled scoring and MAP δ fitting for one model; reuse it across calls.

    δ = σ z is fitted through z, so the step size and the gradient check are in units of σ at
    every σ. Arrays are passed to the compiled functions as arguments, so one compilation serves
    every call of the same shape. Fits run over at most ``max_columns`` sessions at a time
    (sessions are independent), to bound GPU memory.
    """

    def __init__(self, step: Any, *, n_steps: int, lr: float, max_columns: int = 2500) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self.n_steps = int(n_steps)
        self.max_columns = int(max_columns)
        # Cosine decay to 1% of lr: a fixed Adam step keeps hopping around the optimum by about lr.
        optimizer = optax.adam(optax.cosine_decay_schedule(lr, self.n_steps, alpha=0.01))

        def loss(z, obs, target, context, mask, sigma):
            ll = trial_log_likelihoods(step, obs, target, context + sigma * z)
            per_session = -jnp.sum(ll * mask, axis=0) + 0.5 * jnp.sum(z**2, axis=-1)
            return jnp.sum(per_session)

        grad = jax.grad(loss)

        def update(z, opt_state, obs, target, context, mask, sigma):
            updates, opt_state = optimizer.update(
                grad(z, obs, target, context, mask, sigma), opt_state, z
            )
            return optax.apply_updates(z, updates), opt_state

        def session_ll(obs, target, context, mask):
            ll = trial_log_likelihoods(step, obs, target, context)
            return jnp.sum(ll * mask, axis=0)

        self._init = optimizer.init
        self._update = jax.jit(update)
        self._grad = jax.jit(grad)
        self._session_ll = jax.jit(session_ll)

    def _fit_chunk(self, obs, target, context, fit_mask, sigma):
        import jax.numpy as jnp

        args = (
            jnp.asarray(obs, dtype=jnp.float32),
            jnp.asarray(target),
            jnp.asarray(context, dtype=jnp.float32),
            jnp.asarray(fit_mask, dtype=jnp.float32),
            jnp.float32(sigma),
        )
        z = jnp.zeros_like(args[2])
        opt_state = self._init(z)
        for _ in range(self.n_steps):
            z, opt_state = self._update(z, opt_state, *args)
        grad_norm = jnp.linalg.norm(self._grad(z, *args), axis=-1)
        return float(sigma) * np.asarray(z), np.asarray(grad_norm)

    def fit(self, obs, target, context, fit_mask, *, sigma: float) -> tuple[np.ndarray, np.ndarray]:
        """MAP δ per session: Σ_t∈fit −log p + ‖δ / σ‖² / 2, fitted as z = δ / σ from 0.

        Returns δ [S, E] and the final gradient norm with respect to z per session.
        """
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"sigma must be finite and positive, got {sigma}.")
        n = np.asarray(target).shape[1]
        deltas, norms = [], []
        for lo in range(0, n, self.max_columns):
            cols = slice(lo, min(n, lo + self.max_columns))
            d, g = self._fit_chunk(obs[:, cols], target[:, cols], context[cols], fit_mask[:, cols], sigma)
            deltas.append(d)
            norms.append(g)
        return np.concatenate(deltas), np.concatenate(norms)

    def session_ll(self, batch: "SessionBatch", delta: np.ndarray, score_mask: np.ndarray) -> np.ndarray:
        """Σ log p over the ``score_mask`` trials of each session, with context + δ. [S]

        Runs over at most ``max_columns`` sessions at a time, as ``fit`` does.
        """
        import jax.numpy as jnp

        n = batch.n_sessions
        out = []
        for lo in range(0, n, self.max_columns):
            cols = slice(lo, min(n, lo + self.max_columns))
            out.append(np.asarray(self._session_ll(
                jnp.asarray(batch.obs[:, cols], dtype=jnp.float32),
                jnp.asarray(batch.target[:, cols]),
                jnp.asarray(batch.context[cols] + delta[cols], dtype=jnp.float32),
                jnp.asarray(score_mask[:, cols], dtype=jnp.float32),
            ), dtype=float))
        return np.concatenate(out)


# ── Data ─────────────────────────────────────────────────────────────────────────────────────


def session_batch(tuned: Any) -> SessionBatch:
    """The re-score's fit and scored sessions from a ``heldout_rescore.TunedHeldoutModel``."""
    from post_training_analysis.gru_step import split_inputs, subject_context

    bundle = tuned.bundle
    data = bundle.extras["dataset"].get_all()
    xs, ys = np.asarray(data["xs"]), np.asarray(data["ys"])
    raw = bundle.raw
    # As ``evaluation.gru_evaluation.add_gru_model_results``: an "exclude" model has no column
    # rows for ignored trials.
    if str(bundle.metadata.get("ignore_policy", "exclude")) == "exclude" and "animal_response" in raw.columns:
        raw = raw[raw["animal_response"] != 2]
    column_sessions = list(dict.fromkeys(raw["ses_idx"].astype(str).tolist()))
    if len(column_sessions) != xs.shape[1]:
        raise ValueError(f"{len(column_sessions)} sessions in the raw table, {xs.shape[1]} columns.")
    counts = raw.groupby(raw["ses_idx"].astype(str), sort=False).size()
    valid = (ys[..., 0] >= 0).sum(axis=0)
    if not np.array_equal(counts.loc[column_sessions].to_numpy(), valid):
        raise ValueError("Trial counts per session do not match the dataset columns.")
    scored_ids = {str(s) for s in bundle.metadata.get("eval_session_ids") or []}
    fit_ids = {str(s) for s in bundle.metadata.get("train_session_ids") or []}
    columns = [i for i, s in enumerate(column_sessions) if s in scored_ids or s in fit_ids]
    if not any(column_sessions[i] in scored_ids for i in columns):
        raise ValueError("No scored sessions in the re-score bundle.")
    session_conditioning = str(tuned.architecture.get("session_encoding_type", "none")).lower() != "none"
    subj, sess, obs = split_inputs(xs[:, columns], session_conditioning=session_conditioning)
    first_rows = raw.drop_duplicates("ses_idx")
    keys = first_rows["ses_idx"].astype(str)
    subject_of = dict(zip(keys, first_rows["subject_id"].astype(str)))
    # Outputs name sessions by their database id, as the re-score's tables do.
    source_column = "source_ses_idx" if "source_ses_idx" in first_rows.columns else "ses_idx"
    source_of = dict(zip(keys, first_rows[source_column].astype(str)))
    # Rank of every loader session in its mouse's session order, before sessions without a role
    # are dropped, so that test B's lags keep the real gaps.
    by_mouse: dict[str, list[str]] = {}
    for key in column_sessions:
        by_mouse.setdefault(subject_of[key], []).append(key)
    full_rank = {key: r for keys_m in by_mouse.values()
                 for r, key in enumerate(sorted(keys_m, key=lambda k: source_of[k]))}
    context = subject_context(
        tuned.make_eval_network, tuned.params,
        np.asarray(subj[0], dtype=int), np.asarray(sess[0], dtype=int),
    )
    return SessionBatch(
        subject_id=tuple(subject_of[column_sessions[i]] for i in columns),
        session_id=tuple(source_of[column_sessions[i]] for i in columns),
        obs=np.asarray(obs, dtype=np.float32),
        target=np.asarray(ys[:, columns, 0], dtype=int),
        context=np.asarray(context, dtype=np.float32),
        length=valid[columns].astype(int),
        scored=np.asarray([column_sessions[i] in scored_ids for i in columns]),
        order_index=np.asarray([full_rank[column_sessions[i]] for i in columns], dtype=int),
    )


def check_zero_delta(step: Any, batch: SessionBatch, trial_predictions: pd.DataFrame,
                     *, max_columns: int = 2500) -> float:
    """Max |log p| difference between this tool's δ = 0 pass and the re-score's predictions.

    ``trial_predictions`` is the re-score's ``trial_predictions.csv.gz`` (``session_id`` is the
    database session id, ``response`` the observed choice). The forward pass runs over at most
    ``max_columns`` sessions at a time. A non-finite difference is an error.
    """
    import jax.numpy as jnp

    ll = np.concatenate([np.asarray(trial_log_likelihoods(
        step, jnp.asarray(batch.obs[:, lo:lo + max_columns]), jnp.asarray(batch.target[:, lo:lo + max_columns]),
        jnp.asarray(batch.context[lo:lo + max_columns]),
    )) for lo in range(0, batch.n_sessions, max_columns)], axis=1)
    preds = trial_predictions.copy()
    preds["session_id"] = preds["session_id"].astype(str)
    by_session = dict(tuple(preds.groupby("session_id", sort=False)))
    # A 3-action model's re-score fills p_ignore; a 2-action one leaves it NaN or absent.
    prob_cols = ["p_left", "p_right"]
    if "p_ignore" in preds.columns and preds["p_ignore"].notna().any():
        prob_cols.append("p_ignore")
    worst = 0.0
    for s, session in enumerate(batch.session_id):
        rows = by_session.get(session, preds.iloc[:0]).sort_values("trial")
        n = int(batch.length[s])
        if len(rows) != n:
            raise ValueError(f"Session {session}: {len(rows)} predictions, {n} trials.")
        response = batch.target[:n, s]
        if not np.array_equal(rows["response"].to_numpy(dtype=int), response):
            raise ValueError(f"Session {session}: responses differ from the re-score's.")
        probs = rows[prob_cols].to_numpy()
        theirs = np.log(probs[np.arange(n), response])
        diff = np.abs(theirs - ll[:n, s])
        if not np.all(np.isfinite(diff)):
            raise ValueError(f"Session {session}: non-finite log p in the δ = 0 check.")
        worst = max(worst, float(np.max(diff)))
    return worst


# ── Tests ────────────────────────────────────────────────────────────────────────────────────


def _mouse_order(batch: SessionBatch) -> dict[str, list[int]]:
    """Each mouse's session columns in session order."""
    order: dict[str, list[int]] = {}
    for s in sorted(range(batch.n_sessions), key=lambda i: batch.session_id[i]):
        order.setdefault(batch.subject_id[s], []).append(s)
    return order


def _other_session(rng: np.random.Generator, same_mouse: Sequence[int], s: int) -> int | None:
    others = [o for o in same_mouse if o != s]
    return int(rng.choice(others)) if others else None


def run_headroom(
    fitter: DeltaFitter,
    batch: SessionBatch,
    *,
    n_fit: Sequence[int],
    lags: Sequence[int],
    sigmas: Sequence[float],
    min_scored: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run tests A, B and C for every σ. Returns (scores, deltas)."""
    rng = np.random.default_rng(seed)
    scored_cols = np.flatnonzero(batch.scored)
    sb = batch.subset(scored_cols)  # scored sessions only: A, C and every scored target
    T, S = sb.target.shape
    t_index = np.arange(T)[:, None]
    real_s = sb.target >= 0
    order_scored = _mouse_order(sb)
    order_all = _mouse_order(batch)
    # Test B's lags count the mouse's full session order (``order_index``), so a session without
    # a role keeps its place; a source that is not in the batch is skipped.
    if batch.order_index is not None:
        rank = np.asarray(batch.order_index, dtype=int)
    else:
        rank = np.empty(batch.n_sessions, dtype=int)
        for cols in order_all.values():
            rank[cols] = np.arange(len(cols))
    at_rank = {(batch.subject_id[c], int(rank[c])): c for c in range(batch.n_sessions)}
    score_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    def record_deltas(kind: str, k: int, sigma: float, b: SessionBatch, cols, delta, grad_norm):
        for j, s in enumerate(cols):
            row = {"kind": kind, "k": k, "sigma": sigma, "subject_id": b.subject_id[s],
                   "session_id": b.session_id[s], "role": "score" if b.scored[s] else "fit",
                   "grad_norm": float(grad_norm[j])}
            row.update({f"delta_{d + 1}": float(v) for d, v in enumerate(delta[j])})
            delta_rows.append(row)

    def record_scores(test, k, sigma, targets, sources, ll_with, ll_zero, n_scored):
        """``targets`` index ``sb``; ``sources`` are session ids (or None)."""
        for s, src, a, b, n in zip(targets, sources, ll_with, ll_zero, n_scored):
            score_rows.append({"test": test, "k": k, "sigma": sigma,
                               "subject_id": sb.subject_id[s], "session_id": sb.session_id[s],
                               "source_session_id": src, "n_scored": int(n),
                               "ll_delta": float(a), "ll_zero": float(b)})

    # Pairings for the controls, fixed once so every σ uses the same pairs. Test A's control
    # draws its source among the mouse's other sessions that are long enough for that N.
    eligible_by_n = {n: [s for s in range(S) if sb.length[s] >= n + min_scored] for n in n_fit}
    other_by_n = {}
    for n, eligible in eligible_by_n.items():
        ok = set(eligible)
        other_by_n[n] = {s: _other_session(rng, [o for o in order_scored[sb.subject_id[s]] if o in ok], s)
                         for s in eligible}
    random_source = {
        j: _other_session(rng, order_all[batch.subject_id[c]], c) for j, c in enumerate(scored_cols)
    }

    for sigma in sigmas:
        # A: fit on the first N trials of a scored session (sequence cut at N), score the rest.
        for n in n_fit:
            eligible = eligible_by_n[n]
            if not eligible:
                continue
            cols = np.asarray(eligible)
            delta_a, gn = fitter.fit(sb.obs[:n, cols], sb.target[:n, cols], sb.context[cols],
                                     np.ones((n, len(cols))), sigma=sigma)
            record_deltas("A", n, sigma, sb, cols, delta_a, gn)
            delta_by_col = np.zeros_like(sb.context)
            delta_by_col[cols] = delta_a
            score_mask = real_s & (t_index >= n)
            ll_with = fitter.session_ll(sb, delta_by_col, score_mask)
            ll_zero = fitter.session_ll(sb, np.zeros_like(delta_by_col), score_mask)
            n_scored = score_mask.sum(axis=0)
            record_scores("A", n, sigma, cols, [None] * len(cols), ll_with[cols], ll_zero[cols], n_scored[cols])
            pairs = [(s, o) for s, o in other_by_n[n].items() if o is not None]
            if pairs:
                swapped = np.zeros_like(sb.context)
                for s, o in pairs:
                    swapped[s] = delta_by_col[o]
                ll_other = fitter.session_ll(sb, swapped, score_mask)
                tgt = [s for s, _ in pairs]
                record_scores("A_other", n, sigma, tgt, [sb.session_id[o] for _, o in pairs],
                              ll_other[tgt], ll_zero[tgt], n_scored[tgt])

        # Full-session δ of every session (fit and scored roles), the sources for B.
        delta_full, gn = fitter.fit(batch.obs, batch.target, batch.context, batch.target >= 0, sigma=sigma)
        record_deltas("full", 0, sigma, batch, range(batch.n_sessions), delta_full, gn)
        ll_zero_all = fitter.session_ll(sb, np.zeros_like(sb.context), real_s)
        n_all = real_s.sum(axis=0)

        def score_with_sources(test, k, source_of):
            moved = np.zeros_like(sb.context)
            tgt, src_ids = [], []
            for j, src in source_of.items():
                if src is None:
                    continue
                moved[j] = delta_full[src]
                tgt.append(j)
                src_ids.append(batch.session_id[src])
            if tgt:
                ll_with = fitter.session_ll(sb, moved, real_s)
                record_scores(test, k, sigma, tgt, src_ids, ll_with[tgt], ll_zero_all[tgt], n_all[tgt])

        for lag in lags:
            source_of = {j: at_rank.get((batch.subject_id[c], int(rank[c]) - lag))
                         for j, c in enumerate(scored_cols)}
            score_with_sources("B", lag, source_of)
        score_with_sources("B_random", 0, random_source)
        score_with_sources("B_self", 0, {j: int(c) for j, c in enumerate(scored_cols)})

        # C: each half of every scored session.
        half = (sb.length // 2)[None, :]
        for kind, mask in (("half1", real_s & (t_index < half)), ("half2", real_s & (t_index >= half))):
            delta_h, gn = fitter.fit(sb.obs, sb.target, sb.context, mask, sigma=sigma)
            record_deltas(kind, 0, sigma, sb, range(S), delta_h, gn)
        logger.info("sigma %.4g done: %d score rows, %d deltas", sigma, len(score_rows), len(delta_rows))

    return pd.DataFrame(score_rows), pd.DataFrame(delta_rows)


def convergence_summary(deltas: pd.DataFrame, threshold: float) -> list[dict[str, Any]]:
    """Fits per (kind, σ). A fit counts as converged only if its gradient norm is finite and below
    ``threshold``; ``max_grad_norm`` is over the finite norms (None if there are none)."""
    rows = []
    for (kind, sigma), g in deltas.groupby(["kind", "sigma"]):
        norm = g["grad_norm"].to_numpy(dtype=float)
        finite = np.isfinite(norm)
        rows.append({"kind": kind, "sigma": float(sigma), "n_fits": int(len(norm)),
                     "max_grad_norm": float(norm[finite].max()) if finite.any() else None,
                     "n_non_finite": int((~finite).sum()),
                     "n_not_converged": int((~(norm < threshold)).sum())})
    return rows


# ── CLI ──────────────────────────────────────────────────────────────────────────────────────


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def _ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", required=True, help="Source run dir (inputs.yaml + outputs/).")
    parser.add_argument("--rescore-dir", required=True, help="heldout_rescore output for that run.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-fit", default="25,50,100,200", help="Test A: fit-prefix lengths.")
    parser.add_argument("--lags", default="1,2,3,6,10",
                        help="Test B: lags in the mouse's full session order (sources of either "
                             "role; a source without a role is skipped).")
    parser.add_argument("--sigma-multipliers", default="0.03,0.05,0.1,0.15,0.2,0.3,0.5,1,3",
                        help="σ grid, in units of the reference spread (--sigma-spread).")
    parser.add_argument("--sigma-spread", type=float, default=None,
                        help="Reference spread for the σ grid; default: the RMS spread of the held-out "
                             "subject codes (needs two mice with different codes).")
    parser.add_argument("--n-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05, help="Adam's first step, in units of σ.")
    parser.add_argument("--max-columns", type=int, default=2500, help="Sessions per fit chunk.")
    parser.add_argument("--converged-grad-norm", type=float, default=0.01,
                        help="Manifest: a fit counts as converged below this gradient norm (z units).")
    parser.add_argument("--min-scored", type=int, default=50, help="Test A: least trials left to score.")
    parser.add_argument("--seed", type=int, default=0, help="Pairs for the A_other / B_random controls.")
    parser.add_argument("--max-sessions", type=int, default=None, help="Smoke runs: first K sessions.")
    parser.add_argument("--zero-delta-tolerance", type=float, default=1e-3)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    import jax

    from post_training_analysis.gru_step import GruStep

    # Full float32 matmuls: on an A100 the default (TF32) drifts over a session's ~1000 steps by
    # up to 0.007 in log p (study 19 smoke), which fails the delta = 0 check; on CPU it is 3e-6.
    jax.config.update("jax_default_matmul_precision", "highest")
    from post_training_analysis.heldout_rescore import rebuild_tuned_heldout_model

    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rescore_dir = Path(args.rescore_dir).expanduser()

    tuned = rebuild_tuned_heldout_model(args.model_dir, rescore_dir)
    batch = session_batch(tuned)
    if args.max_sessions is not None:
        batch = batch.subset(range(min(int(args.max_sessions), batch.n_sessions)))
    step = GruStep.from_params(tuned.params)

    predictions = pd.read_csv(rescore_dir / "trial_predictions.csv.gz")
    worst = check_zero_delta(step, batch, predictions, max_columns=args.max_columns)
    logger.info("delta = 0 reproduces the re-score: max |log p difference| = %.3g", worst)
    if worst > args.zero_delta_tolerance:
        raise ValueError(f"delta = 0 differs from the re-score by {worst:.3g} > {args.zero_delta_tolerance}.")

    embeddings = pd.read_csv(rescore_dir / "subject_embeddings.csv", dtype={"subject_id": str})
    codes = embeddings[[c for c in embeddings.columns if c.startswith("emb_")]].to_numpy()
    spread = (float(args.sigma_spread) if args.sigma_spread is not None
              else float(np.sqrt(np.mean(np.var(codes, axis=0)))))
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError(f"The σ reference spread is {spread} (one held-out mouse, or identical codes); "
                         "pass --sigma-spread.")
    sigmas = [m * spread for m in _floats(args.sigma_multipliers)]
    fitter = DeltaFitter(step, n_steps=args.n_steps, lr=args.lr, max_columns=args.max_columns)
    scores, deltas = run_headroom(
        fitter, batch, n_fit=_ints(args.n_fit), lags=_ints(args.lags), sigmas=sigmas,
        min_scored=args.min_scored, seed=args.seed,
    )
    scores.to_csv(out / "scores.csv", index=False)
    deltas.to_csv(out / "deltas.csv", index=False)
    manifest = {
        "tool": "post_training_analysis.session_code_headroom",
        "model_dir": str(Path(args.model_dir).expanduser().resolve()),
        "params_path": tuned.source_run.params_path,
        "params_sha256": _sha256_file(tuned.source_run.params_path),
        "rescore_dir": str(rescore_dir),
        "rescore_manifest_sha256": _sha256_file(rescore_dir / "manifest.json"),
        "subject_embeddings_sha256": _sha256_file(rescore_dir / "subject_embeddings.csv"),
        "session_lambda": tuned.session_lambda,
        "n_sessions": batch.n_sessions,
        "n_scored_sessions": int(batch.scored.sum()),
        "n_subjects": len(set(batch.subject_id)),
        "zero_delta_max_abs_log_p_difference": worst,
        "subject_code_spread": spread,
        "subject_code_spread_from": "--sigma-spread" if args.sigma_spread is not None else "subject codes",
        "sigma_multipliers": _floats(args.sigma_multipliers),
        "sigmas": sigmas,
        "n_fit": _ints(args.n_fit),
        "lags": _ints(args.lags),
        "n_steps": args.n_steps,
        "lr_sigma_units": args.lr,
        "max_columns": args.max_columns,
        "min_scored": args.min_scored,
        "seed": args.seed,
        "max_sessions": args.max_sessions,
        "converged_grad_norm": args.converged_grad_norm,
        "convergence": convergence_summary(deltas, args.converged_grad_norm),
        "outputs": {name: _sha256_file(out / name) for name in ("scores.csv", "deltas.csv")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("wrote %s", out)
    return manifest


if __name__ == "__main__":
    main()
