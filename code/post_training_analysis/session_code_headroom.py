"""How much could a per-session code add? Fit a free session vector on a frozen GRU, score other trials.

Wrapper #139, studies #189 (study 19, variant ``headroom-e8``). The GRU's context is the subject
code plus the session offset (``gru_step.subject_context``). Here a free vector δ (one per
session, the size of the context) is added to that context, fitted with the model frozen, and
scored on trials it never saw, always against δ = 0 on the same trials:

* **A** — fit δ on the first ``N`` trials of a scored session (the sequence is cut at ``N``, so no
  later label can reach the fit) and score the rest. ``A_other`` scores the same trials with the
  δ fitted on the first ``N`` trials of another scored session of the same mouse: if it helps as
  much, the gain is a mis-fitted subject code, not something about the session.
* **B** — fit δ on all trials of a scored session and score the scored session ``L`` places later
  in the mouse's scored-session order (``B``), or a random other scored session of the mouse
  (``B_random``). The GRU restarts each session, so only δ carries anything across days.
* **C** — fit δ on each half of a scored session (``half1``, ``half2``); the study compares their
  agreement within a session with their agreement across sessions of the mouse.

δ is a MAP fit: summed negative log-likelihood of the fit trials + ‖δ‖² / (2σ²), Adam with a
cosine-decayed step to convergence (the final gradient norm is recorded). Every σ of the grid is run (σ = multiplier × the spread of the held-out mice's
subject codes); choosing σ (e.g. by cross-fitting over mice) is the study's job.

Inputs: a finished source run (``--model-dir``) and a ``heldout_rescore`` output
(``--rescore-dir``) holding the tuned held-out subject codes. Only the re-score's scored sessions
are used. Before any fit the tool checks that its own forward pass with δ = 0 reproduces the
re-score's per-trial predictions.

Outputs in ``--output-dir``: ``scores.csv`` (one row per test, N or L, σ and scored session:
trials scored, summed log-likelihood with δ and with δ = 0), ``deltas.csv`` (every fitted δ with
its final gradient norm), ``manifest.json`` (inputs and their digests, grids, the δ = 0 check).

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
    """Scored sessions as padded arrays (time first), with the model's own context per session."""

    subject_id: tuple[str, ...]
    session_id: tuple[str, ...]
    obs: np.ndarray  # [T, S, F] observation inputs (previous choice/reward; padding rows < 0)
    target: np.ndarray  # [T, S] int, the response; -1 on padding
    context: np.ndarray  # [S, E] subject code + session offset, as the model computes it
    length: np.ndarray  # [S] number of real trials

    @property
    def n_sessions(self) -> int:
        return int(self.target.shape[1])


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
    """Compiled δ = 0 scoring and MAP δ fitting for one model; reuse it across calls.

    Arrays are passed to the compiled functions as arguments, so one compilation serves every
    call of the same shape (every σ of a grid).
    """

    def __init__(self, step: Any, *, n_steps: int, lr: float) -> None:
        import jax
        import jax.numpy as jnp
        import optax

        self.n_steps = int(n_steps)
        # Cosine decay to 1% of lr: a fixed Adam step keeps hopping around the optimum by about
        # lr, which matters when the prior is strong.
        optimizer = optax.adam(optax.cosine_decay_schedule(lr, self.n_steps, alpha=0.01))

        def loss(delta, obs, target, context, mask, inv_two_var):
            ll = trial_log_likelihoods(step, obs, target, context + delta)
            per_session = -jnp.sum(ll * mask, axis=0) + inv_two_var * jnp.sum(delta**2, axis=-1)
            return jnp.sum(per_session)

        grad = jax.grad(loss)

        def update(delta, opt_state, obs, target, context, mask, inv_two_var):
            updates, opt_state = optimizer.update(
                grad(delta, obs, target, context, mask, inv_two_var), opt_state, delta
            )
            return optax.apply_updates(delta, updates), opt_state

        def session_ll(obs, target, context, mask):
            ll = trial_log_likelihoods(step, obs, target, context)
            return jnp.sum(ll * mask, axis=0)

        self._init = optimizer.init
        self._update = jax.jit(update)
        self._grad = jax.jit(grad)
        self._session_ll = jax.jit(session_ll)

    def fit(self, obs, target, context, fit_mask, *, sigma: float) -> tuple[np.ndarray, np.ndarray]:
        """MAP δ per session: Σ_t∈fit −log p + ‖δ‖² / (2σ²), Adam (cosine-decayed) from δ = 0.

        Sessions are independent (δ_s touches only session s), so all are fitted in one batch.
        Returns δ [S, E] and the final gradient norm per session (a convergence check).
        """
        import jax.numpy as jnp

        args = (
            jnp.asarray(obs, dtype=jnp.float32),
            jnp.asarray(target),
            jnp.asarray(context, dtype=jnp.float32),
            jnp.asarray(fit_mask, dtype=jnp.float32),
            jnp.float32(0.0 if not np.isfinite(sigma) else 1.0 / (2.0 * float(sigma) ** 2)),
        )
        delta = jnp.zeros_like(args[2])
        opt_state = self._init(delta)
        for _ in range(self.n_steps):
            delta, opt_state = self._update(delta, opt_state, *args)
        grad_norm = jnp.linalg.norm(self._grad(delta, *args), axis=-1)
        return np.asarray(delta), np.asarray(grad_norm)

    def session_ll(self, batch: "SessionBatch", delta: np.ndarray, score_mask: np.ndarray) -> np.ndarray:
        """Σ log p over the ``score_mask`` trials of each session, with context + δ. [S]"""
        import jax.numpy as jnp

        return np.asarray(self._session_ll(
            jnp.asarray(batch.obs, dtype=jnp.float32),
            jnp.asarray(batch.target),
            jnp.asarray(batch.context + delta, dtype=jnp.float32),
            jnp.asarray(score_mask, dtype=jnp.float32),
        ), dtype=float)


# ── Data ─────────────────────────────────────────────────────────────────────────────────────


def scored_session_batch(tuned: Any) -> SessionBatch:
    """The re-score's scored sessions from a ``heldout_rescore.TunedHeldoutModel``."""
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
    columns = [i for i, s in enumerate(column_sessions) if s in scored_ids]
    if not columns:
        raise ValueError("No scored sessions in the re-score bundle.")
    session_conditioning = str(tuned.architecture.get("session_encoding_type", "none")).lower() != "none"
    subj, sess, obs = split_inputs(xs[:, columns], session_conditioning=session_conditioning)
    first_rows = raw.drop_duplicates("ses_idx")
    keys = first_rows["ses_idx"].astype(str)
    subject_of = dict(zip(keys, first_rows["subject_id"].astype(str)))
    # Outputs name sessions by their database id, as the re-score's tables do.
    source_column = "source_ses_idx" if "source_ses_idx" in first_rows.columns else "ses_idx"
    source_of = dict(zip(keys, first_rows[source_column].astype(str)))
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
    )


def check_zero_delta(step: Any, batch: SessionBatch, trial_predictions: pd.DataFrame) -> float:
    """Max |log p| difference between this tool's δ = 0 pass and the re-score's predictions.

    ``trial_predictions`` is the re-score's ``trial_predictions.csv.gz`` (``session_id`` is the
    database session id, ``response`` the observed choice).
    """
    import jax.numpy as jnp

    ll = np.asarray(trial_log_likelihoods(
        step, jnp.asarray(batch.obs), jnp.asarray(batch.target), jnp.asarray(batch.context)
    ))
    preds = trial_predictions.copy()
    preds["session_id"] = preds["session_id"].astype(str)
    worst = 0.0
    for s, session in enumerate(batch.session_id):
        rows = preds[preds["session_id"] == session].sort_values("trial")
        n = int(batch.length[s])
        if len(rows) != n:
            raise ValueError(f"Session {session}: {len(rows)} predictions, {n} trials.")
        response = batch.target[:n, s]
        if not np.array_equal(rows["response"].to_numpy(dtype=int), response):
            raise ValueError(f"Session {session}: responses differ from the re-score's.")
        probs = rows[["p_left", "p_right"]].to_numpy()
        theirs = np.log(probs[np.arange(n), response])
        worst = max(worst, float(np.max(np.abs(theirs - ll[:n, s]))))
    return worst


# ── Tests ────────────────────────────────────────────────────────────────────────────────────


def _scored_order(batch: SessionBatch) -> dict[str, list[int]]:
    """Each mouse's scored-session columns in session order."""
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
    T, S = batch.target.shape
    t_index = np.arange(T)[:, None]
    real = batch.target >= 0
    order = _scored_order(batch)
    score_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    def record_deltas(kind: str, k: int, sigma: float, cols: Sequence[int], delta, grad_norm):
        for j, s in enumerate(cols):
            row = {"kind": kind, "k": k, "sigma": sigma, "subject_id": batch.subject_id[s],
                   "session_id": batch.session_id[s], "grad_norm": float(grad_norm[j])}
            row.update({f"delta_{d + 1}": float(v) for d, v in enumerate(delta[j])})
            delta_rows.append(row)

    def record_scores(test, k, sigma, targets, sources, ll_with, ll_zero, n_scored):
        for s, src, a, b, n in zip(targets, sources, ll_with, ll_zero, n_scored):
            score_rows.append({"test": test, "k": k, "sigma": sigma,
                               "subject_id": batch.subject_id[s], "session_id": batch.session_id[s],
                               "source_session_id": None if src is None else batch.session_id[src],
                               "n_scored": int(n), "ll_delta": float(a), "ll_zero": float(b)})

    # Pairing for the A_other and B_random controls, fixed once so every σ uses the same pairs.
    other_of = {s: _other_session(rng, order[batch.subject_id[s]], s) for s in range(S)}

    for sigma in sigmas:
        # A: fit on the first N trials (sequence cut at N), score the rest.
        for n in n_fit:
            eligible = [s for s in range(S) if batch.length[s] >= n + min_scored]
            if not eligible:
                continue
            cols = np.asarray(eligible)
            delta_a, gn = fitter.fit(batch.obs[:n, cols], batch.target[:n, cols],
                                     batch.context[cols], np.ones((n, len(cols))), sigma=sigma)
            record_deltas("A", n, sigma, cols, delta_a, gn)
            delta_by_col = np.zeros_like(batch.context)
            delta_by_col[cols] = delta_a
            score_mask = real & (t_index >= n)
            ll_with = fitter.session_ll(batch, delta_by_col, score_mask)
            ll_zero = fitter.session_ll(batch, np.zeros_like(delta_by_col), score_mask)
            n_scored = score_mask.sum(axis=0)
            record_scores("A", n, sigma, cols, [None] * len(cols), ll_with[cols], ll_zero[cols], n_scored[cols])
            # A_other: the δ of another eligible scored session of the same mouse.
            eligible_set = set(eligible)
            pairs = [(s, other_of[s]) for s in eligible if other_of[s] in eligible_set]
            if pairs:
                swapped = np.zeros_like(batch.context)
                for s, o in pairs:
                    swapped[s] = delta_by_col[o]
                ll_other = fitter.session_ll(batch, swapped, score_mask)
                tgt = [s for s, _ in pairs]
                record_scores("A_other", n, sigma, tgt, [o for _, o in pairs],
                              ll_other[tgt], ll_zero[tgt], n_scored[tgt])

        # Full-session δ, the source for B.
        all_cols = np.arange(S)
        delta_full, gn = fitter.fit(batch.obs, batch.target, batch.context, real, sigma=sigma)
        record_deltas("full", 0, sigma, all_cols, delta_full, gn)
        ll_zero_all = fitter.session_ll(batch, np.zeros_like(delta_full), real)
        n_all = real.sum(axis=0)
        for lag in lags:
            pairs = [(cols_m[i], cols_m[i - lag]) for cols_m in order.values()
                     for i in range(lag, len(cols_m))]
            if not pairs:
                continue
            moved = np.zeros_like(delta_full)
            for s, src in pairs:
                moved[s] = delta_full[src]
            ll_with = fitter.session_ll(batch, moved, real)
            tgt = [s for s, _ in pairs]
            record_scores("B", lag, sigma, tgt, [src for _, src in pairs],
                          ll_with[tgt], ll_zero_all[tgt], n_all[tgt])
        pairs = [(s, other_of[s]) for s in range(S) if other_of[s] is not None]
        moved = np.zeros_like(delta_full)
        for s, src in pairs:
            moved[s] = delta_full[src]
        ll_with = fitter.session_ll(batch, moved, real)
        tgt = [s for s, _ in pairs]
        record_scores("B_random", 0, sigma, tgt, [src for _, src in pairs],
                      ll_with[tgt], ll_zero_all[tgt], n_all[tgt])

        # C: each half of every session.
        half = (batch.length // 2)[None, :]
        for kind, mask in (("half1", real & (t_index < half)), ("half2", real & (t_index >= half))):
            delta_h, gn = fitter.fit(batch.obs, batch.target, batch.context, mask, sigma=sigma)
            record_deltas(kind, 0, sigma, all_cols, delta_h, gn)
        logger.info("sigma %.4g done: %d score rows, %d deltas", sigma, len(score_rows), len(delta_rows))

    return pd.DataFrame(score_rows), pd.DataFrame(delta_rows)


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
    parser.add_argument("--lags", default="1,3,5", help="Test B: lags in scored-session order.")
    parser.add_argument("--sigma-multipliers", default="0.1,0.3,1,3,10",
                        help="σ grid, in units of the held-out subject codes' spread.")
    parser.add_argument("--n-steps", type=int, default=300)
    parser.add_argument("--lr-multiplier", type=float, default=0.5,
                        help="Adam's first step size, in units of the subject codes' spread.")
    parser.add_argument("--min-scored", type=int, default=50, help="Test A: least trials left to score.")
    parser.add_argument("--seed", type=int, default=0, help="Pairs for the A_other / B_random controls.")
    parser.add_argument("--max-sessions", type=int, default=None, help="Smoke runs: first K scored sessions.")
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
    batch = scored_session_batch(tuned)
    if args.max_sessions is not None:
        keep = list(range(min(int(args.max_sessions), batch.n_sessions)))
        batch = SessionBatch(
            subject_id=tuple(batch.subject_id[i] for i in keep),
            session_id=tuple(batch.session_id[i] for i in keep),
            obs=batch.obs[:, keep], target=batch.target[:, keep],
            context=batch.context[keep], length=batch.length[keep],
        )
    step = GruStep.from_params(tuned.params)

    predictions = pd.read_csv(rescore_dir / "trial_predictions.csv.gz")
    worst = check_zero_delta(step, batch, predictions)
    logger.info("delta = 0 reproduces the re-score: max |log p difference| = %.3g", worst)
    if worst > args.zero_delta_tolerance:
        raise ValueError(f"delta = 0 differs from the re-score by {worst:.3g} > {args.zero_delta_tolerance}.")

    embeddings = pd.read_csv(rescore_dir / "subject_embeddings.csv", dtype={"subject_id": str})
    codes = embeddings[[c for c in embeddings.columns if c.startswith("emb_")]].to_numpy()
    spread = float(np.sqrt(np.mean(np.var(codes, axis=0))))
    sigmas = [m * spread for m in _floats(args.sigma_multipliers)]
    lr = args.lr_multiplier * spread  # a step on the scale of the codes, not a fixed number

    fitter = DeltaFitter(step, n_steps=args.n_steps, lr=lr)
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
        "n_subjects": len(set(batch.subject_id)),
        "zero_delta_max_abs_log_p_difference": worst,
        "subject_code_spread": spread,
        "sigma_multipliers": _floats(args.sigma_multipliers),
        "sigmas": sigmas,
        "n_fit": _ints(args.n_fit),
        "lags": _ints(args.lags),
        "n_steps": args.n_steps,
        "lr_multiplier": args.lr_multiplier,
        "lr": lr,
        "min_scored": args.min_scored,
        "seed": args.seed,
        "max_sessions": args.max_sessions,
        "max_final_grad_norm": float(deltas["grad_norm"].max()) if len(deltas) else None,
        "outputs": {name: _sha256_file(out / name) for name in ("scores.csv", "deltas.csv")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("wrote %s", out)
    return manifest


if __name__ == "__main__":
    main()
