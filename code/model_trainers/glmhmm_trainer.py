"""GLM-HMM trainer: an input-driven HMM with GLM emissions over left / right / ignore.

Fits the GLM-HMM from ``aind_dynamic_foraging_models.glm_hmm`` (Ashwood et al. 2022, on
dynamax) through the same ``ModelTrainer`` interface as the other models, so it consumes the
identical ``DatasetBundle`` and is scored on the identical trials and split (study 14).

Protocol (Ashwood et al.'s global-then-individual recipe, aligned with the GRU's split):

1. **Global fit** on the training cohort's *train* sessions only -- what the GRU trains on.
   K = 1 is fitted first (convex); K > 1 starts from its weights plus noise, with restarts,
   or, with ``init_fit``, from a smaller fit's states split into copies (``_split_states``).
2. **Zero-shot**: held-out subjects' eval sessions scored with the global parameters ->
   ``heldout/zero_shot/*``: the same trials as the matched score, so the pair shows what the
   per-subject refit buys. Deliberately *not* ``heldout/test_likelihood``: the GRU fills that
   key from every held-out session, and only on its non-multisubject path, so one key would
   carry two trial sets (study 13 declined it for the same reason).
3. **Matched**: each held-out subject refitted (MAP, subject prior) on its train sessions,
   starting from the global parameters; its eval sessions scored -> ``heldout/eval_likelihood``
   and the ``heldout/final/*`` three-way decomposition that study 02 reads for the GRU.
4. **K selection**: the same per-subject protocol on the training cohort (train sessions
   fitted, eval sessions scored, pooled) -> ``glmhmm/select/*``. Never the global fit's own
   likelihood, which would reward states that encode differences between subjects.

Every score is the forward filter's one-step predictive, so a trial is predicted from its
session's earlier trials only, and it goes through ``rnn_utils`` and the GRU trainer's own
three-way decomposition, so each key is the same formula the GRU reports.

The model lives in ``aind-dynamic-foraging-models`` (``[glmhmm]`` extra); this module only
marshals data, runs the fits, and reports.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from base.interfaces import ModelTrainer
from base.types import DatasetBundle

logger = logging.getLogger(__name__)

IGNORE = 2
MATURE_STAGES = ("STAGE_FINAL", "GRADUATED")  # as utils.load_mice_database.MATURE_STAGES
STAGE_COLUMN = "current_stage_actual"
# Subjects refitted (and posterior passes run) between releases of compiled code. XLA's CPU JIT
# maps memory for every executable (~25 maps each) and never unmaps it, and a fit compiles one
# per bucket shape; the kernel caps a process at vm.max_map_count (65,530 on the HPC). Without
# releases, K >= 5 runs on study 14's cohort were killed while writing posteriors (#119).
RELEASE_EVERY = 100


def _release_compiled(phase: str) -> None:
    """Drop JAX's compiled executables, so their memory maps are returned to the kernel."""
    import jax

    jax.clear_caches()
    try:
        with open("/proc/self/maps") as maps:
            n_maps = sum(1 for _ in maps)
    except OSError:   # not Linux
        return
    logger.info("GLMHMMTrainer: released compiled code after %s (%d memory maps)", phase, n_maps)


def _train_data_sha256(records: List[Dict[str, Any]]) -> str:
    """Digest of the global fit's training data: each session's ids, choices and rewards."""
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: (str(r["subject_id"]), str(r["ses_idx"]))):
        h.update(f"{r['subject_id']}|{r['ses_idx']}|{len(r['choices'])}|".encode())
        h.update(np.asarray(r["choices"], np.int8).tobytes())
        h.update(np.asarray(r["rewards"], np.int8).tobytes())
    return h.hexdigest()


def _split_states(arrays: Mapping[str, Any], num_states: int) -> Dict[str, np.ndarray]:
    """A ``num_states``-state start from a K0-state fit: each state split into equal copies.

    The copies of a state share its emission weights, and its initial probability and every
    transition probability into it are divided equally among them, so each row still sums to
    1. Summed over copies, the chain is the K0 chain, so the start predicts exactly as the
    K0 fit. State k of the result is a copy of state k // (num_states / K0).

    Parameters
    ----------
    arrays : mapping
        ``initial_probs`` (K0,), ``transition_matrix`` (K0, K0) and the emission weights, each
        with the state first (the arrays ``GLMHMM.initialize`` takes).
    num_states : int
        K, a larger multiple of K0.

    Returns
    -------
    dict
        The same keys, for K states.
    """
    k0 = len(arrays["initial_probs"])
    if num_states <= k0 or num_states % k0:
        raise ValueError(f"init_fit has {k0} states; num_states must be a larger multiple of "
                         f"it, got {num_states}")
    copies = num_states // k0
    A = np.asarray(arrays["transition_matrix"], np.float64)
    out = {"initial_probs": np.repeat(np.asarray(arrays["initial_probs"], np.float64), copies)
           / copies,
           "transition_matrix": np.repeat(np.repeat(A, copies, axis=0), copies, axis=1) / copies}
    for name, value in arrays.items():
        if name not in out:
            out[name] = np.repeat(np.asarray(value, np.float64), copies, axis=0)
    return out


def _sessions(raw_df: pd.DataFrame, session_ids: List[Any]) -> List[Dict[str, Any]]:
    """One record per session, in ``session_ids`` order, every trial kept (ignores too).

    Parameters
    ----------
    raw_df : pd.DataFrame
        The bundle's trial frame (``subject_id``, ``ses_idx``, ``trial``,
        ``animal_response``, ``earned_reward``; optionally the stage column).
    session_ids : list
        Sessions to extract, in the loader's order (``metadata["train_session_ids"]`` or
        ``["eval_session_ids"]``).

    Returns
    -------
    list of dict
        ``subject_id``, ``ses_idx``, ``trial`` (array), ``choices`` (0/1/2), ``rewards`` (0/1)
        and ``stage`` (array of strings, or None).
    """
    required = {"subject_id", "ses_idx", "trial", "animal_response", "earned_reward"}
    missing = sorted(required - set(raw_df.columns))
    if missing:
        raise ValueError(f"Raw dataframe missing columns required by GLMHMMTrainer: {missing}")
    groups = {sid: g for sid, g in raw_df.groupby("ses_idx", sort=False)}
    records = []
    for session_id in session_ids:
        frame = groups.get(session_id)
        if frame is None or frame.empty:
            continue
        frame = frame.sort_values("trial")
        choices = frame["animal_response"].to_numpy(dtype=int)
        if not np.isin(choices, (0, 1, 2)).all():
            raise ValueError(f"session {session_id}: animal_response outside {{0, 1, 2}}")
        records.append({
            "subject_id": str(frame["subject_id"].iloc[0]),
            "ses_idx": session_id,
            "trial": frame["trial"].to_numpy(),
            "choices": choices,
            "rewards": frame["earned_reward"].to_numpy(dtype=float).astype(int),
            "stage": (frame[STAGE_COLUMN].astype(str).to_numpy()
                      if STAGE_COLUMN in frame.columns else None),
        })
    return records


def _by_subject(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group session records by subject, keeping order."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        out.setdefault(record["subject_id"], []).append(record)
    return out


def _pack(records, log_probs, mask_fn=None):
    """Labels (T, E, 1) and log-probability logits (T, E, 3) in the GRU's layout.

    ``log_probs[i]`` is session ``records[i]``'s one-step predictive, shape (T_i, 3). Padding
    and trials rejected by ``mask_fn(record) -> bool array`` get label -1, which ``rnn_utils``
    masks. Log probabilities are valid logits: their softmax is the probabilities.
    """
    n_max = max(len(r["choices"]) for r in records)
    labels = -np.ones((n_max, len(records), 1), dtype=np.int64)
    logits = np.zeros((n_max, len(records), 3))
    for column, (record, lp) in enumerate(zip(records, log_probs)):
        n = len(record["choices"])
        keep = np.ones(n, dtype=bool) if mask_fn is None else mask_fn(record)
        labels[:n, column, 0] = np.where(keep, record["choices"], -1)
        logits[:n, column] = lp
    return labels, logits


def score_sessions(records, log_probs, mask_fn=None) -> Dict[str, float]:
    """Pooled held-out metrics of predicted sessions, as the GRU computes them.

    Parameters
    ----------
    records : list of dict
        Session records (see :func:`_sessions`).
    log_probs : list of np.ndarray
        Matching one-step predictive log probabilities, (T_i, 3) each.
    mask_fn : callable, optional
        record -> bool array selecting the trials to score (e.g. by stage).

    Returns
    -------
    dict
        ``eval_likelihood`` (raw three-way), ``eval_log_lik_sum`` and ``num_eval_trials``
        (for exact pooling across runs), and the three-way decomposition
        (``eval_likelihood_LR_engaged``, ``eval_likelihood_engage``, ``engage_ignore_*``).
    """
    from disentangled_rnns.library import rnn_utils

    from model_trainers.gru_trainer import _threeway_likelihood_decomposition

    labels, logits = _pack(records, log_probs, mask_fn)
    n_trials = int(np.sum(labels >= 0))
    if n_trials == 0:
        return {"num_eval_trials": 0}
    log_lik = 0.0
    for column, lp in enumerate(log_probs):
        y = labels[: len(lp), column, 0]
        log_lik += float(np.sum(lp[np.flatnonzero(y >= 0), y[y >= 0]]))
    out = {
        "eval_likelihood": float(rnn_utils.normalized_likelihood(labels, logits)),
        "eval_log_lik_sum": log_lik,
        "num_eval_trials": n_trials,
    }
    out.update(_threeway_likelihood_decomposition(labels, logits, n_action_logits=3))
    return out


def _stage_masks():
    """Trial selectors for the mature / non-mature split of an eval score."""
    return {
        "mature": lambda r: np.isin(r["stage"], MATURE_STAGES),
        "nonmature": lambda r: ~np.isin(r["stage"], MATURE_STAGES),
    }


def _params_to_lists(params) -> Dict[str, Any]:
    """A fitted ParamsGLMHMM as nested lists, for JSON."""
    return {
        "initial_probs": np.asarray(params.initial.probs).tolist(),
        "transition_matrix": np.asarray(params.transitions.transition_matrix).tolist(),
        "emissions": {k: np.asarray(v).tolist() for k, v in params.emissions._asdict().items()},
    }


class GLMHMMTrainer(ModelTrainer):
    """Fit a GLM-HMM globally, refit it per subject, and score held-out subjects."""

    def __init__(
        self,
        num_states: int = 3,
        emission: str = "hurdle",
        design: str = "default",
        n_lags: int = 5,
        prior_sigma_global: float = 100.0,
        transition_alpha_global: float = 1.0,
        prior_sigma_subject: float = 2.0,
        transition_alpha_subject: float = 2.0,
        stickiness: float = 0.0,
        num_restarts: int = 10,
        init_noise: float = 0.2,
        em_tol: float = 1e-6,
        max_em_iters: int = 300,
        bucket_size: int = 64,
        num_newton_steps: int = 5,
        num_workers: int = 1,
        subject_prior_center: str = "zero",
        transition_strength_subject: Optional[float] = None,
        global_fit_dir: Optional[str] = None,
        init_fit: Optional[str] = None,
        select_on_train_subjects: bool = True,
        save_posteriors: bool = True,
        architecture: Mapping[str, Any] | Any = {},
        output_dir: str = "/results/outputs",
        seed: Optional[int] = None,
        **_: Any,
    ) -> None:
        """Store the fit settings (arguments arrive from Hydra's ``instantiate``).

        Parameters
        ----------
        num_states : int
            Number of latent states K.
        emission : {"hurdle", "reference"}
            Emission parameterisation (see the models package).
        design : str
            Named regressor design (``glm_hmm.design.DESIGNS``).
        n_lags : int
            Trials of history per regressor family.
        prior_sigma_global, transition_alpha_global : float
            Gaussian weight-prior SD and Dirichlet concentration for the global fit
            (Ashwood et al.: 100 and 1, i.e. close to maximum likelihood).
        prior_sigma_subject, transition_alpha_subject : float
            The same for every per-subject refit (Ashwood et al.: 2 and 2).
        stickiness : float
            Extra Dirichlet concentration on the diagonal of A, both fits.
        num_restarts : int
            Global-fit starts for K > 1.
        init_noise : float
            SD of the noise added to the K = 1 weights at each start.
        em_tol : float
            EM stops when the log joint improves by less than this many nats per trial.
        max_em_iters : int
            EM iteration cap, every fit.
        bucket_size : int
            Session-length granularity of the padded batches.
        num_newton_steps : int
            Newton iterations per emission M-step.
        num_workers : int
            Fits run at once, in threads: the global fit's restarts, then the per-subject
            refits. The fits do not depend on it. One CPU fit keeps about two cores busy; at
            4.9M trials and K = 10, ten workers finish the restarts 3x sooner on 8 cores and
            5x on 32.
        subject_prior_center : {"zero", "global"}
            Centre of the per-subject refits' Gaussian prior on the GLM weights: zero (Ashwood
            et al.), or the global fit's weights, so a subject with little data stays near the
            shared states instead of near "no history effect".
        transition_strength_subject : float, optional
            Centre the per-subject refits' transition prior on the global fit: Dirichlet rows
            with concentration 1 + c * A_global, i.e. c pseudo-transitions per row spread like
            the global row, so the MAP update is (counts + c * A_global) / (N + c). Replaces
            ``transition_alpha_subject`` and ``stickiness`` for A. None (default) keeps the
            Dirichlet(``transition_alpha_subject`` + ``stickiness`` on the diagonal) prior, which
            is centred on uniform rows when ``stickiness`` is 0.
        global_fit_dir : str, optional
            Load the global fit from ``<dir>/<emission>_K<num_states>_L<n_lags>.json`` (a copy of
            an earlier run's ``fit.json``) instead of fitting it; its sha256 is recorded. For
            rescoring the per-subject protocol without repeating the global fit.
        init_fit : str, optional
            Start the global fit from an earlier run's ``fit.json`` with K0 states, K a larger
            multiple of K0, instead of from the K = 1 weights: each K0 state is split into
            K / K0 equal copies (``_split_states``), which has exactly the K0 fit's data
            likelihood, and every restart adds ``init_noise`` to those weights. One more start,
            the noiseless split, is fitted first and is entry 0 of
            ``glmhmm/global/restart_log_joints``. EM never lowers the log joint, so the kept
            fit's K-state log joint is at least the split's own,
            ``glmhmm/global/init_fit_start_log_joint``. That is a floor on the K-state objective,
            not on the data likelihood: the K-state weight prior counts each copy's weights,
            so log joints are not comparable across K. The file must match this run's
            emission, lags, design and global prior, and its training sessions; its path,
            sha256 and K0 are recorded. Not with ``global_fit_dir``.
        select_on_train_subjects : bool
            Also run the per-subject protocol on the training cohort (the K-selection score).
        save_posteriors : bool
            Write per-trial predictive probabilities and state posteriors of every
            held-out session.
        architecture : mapping
            Unused; accepted for config compatibility (``multisubject``).
        output_dir : str
            Where fit artifacts are written.
        seed : int, optional
            Seeds the restarts.
        """
        super().__init__(seed=seed)
        if emission not in ("hurdle", "reference"):
            raise ValueError(f"emission must be 'hurdle' or 'reference'; got {emission!r}")
        if num_states < 1 or n_lags < 1 or num_workers < 1:
            raise ValueError("num_states, n_lags and num_workers must be positive")
        if subject_prior_center not in ("zero", "global"):
            raise ValueError("subject_prior_center must be 'zero' or 'global'; "
                             f"got {subject_prior_center!r}")
        self.num_states = int(num_states)
        self.emission = emission
        self.design = design
        self.n_lags = int(n_lags)
        self.prior_sigma_global = float(prior_sigma_global)
        self.transition_alpha_global = float(transition_alpha_global)
        self.prior_sigma_subject = float(prior_sigma_subject)
        self.transition_alpha_subject = float(transition_alpha_subject)
        self.stickiness = float(stickiness)
        self.num_restarts = int(num_restarts)
        self.init_noise = float(init_noise)
        self.em_tol = float(em_tol)
        self.max_em_iters = int(max_em_iters)
        self.bucket_size = int(bucket_size)
        self.num_newton_steps = int(num_newton_steps)
        self.num_workers = int(num_workers)
        if subject_prior_center == "global":
            # Fail here, not after the global fit: the prior's centre needs Prior.mean.
            from aind_dynamic_foraging_models.glm_hmm import Prior

            if "mean" not in Prior._fields:
                raise ImportError("subject_prior_center='global' needs aind-dynamic-foraging-"
                                  "models >= 0.27.0 (Prior.mean)")
        self.subject_prior_center = subject_prior_center
        if transition_strength_subject is not None:
            if not (np.isfinite(float(transition_strength_subject))
                    and float(transition_strength_subject) >= 0):
                raise ValueError("transition_strength_subject must be finite and >= 0, or None")
            from aind_dynamic_foraging_models.glm_hmm import Prior

            if "transition_concentration" not in Prior._fields:
                raise ImportError("transition_strength_subject needs aind-dynamic-foraging-"
                                  "models with Prior.transition_concentration (#92)")
        self.transition_strength_subject = (None if transition_strength_subject is None
                                            else float(transition_strength_subject))
        self.global_fit_dir = None if global_fit_dir is None else Path(global_fit_dir)
        if init_fit is not None and global_fit_dir is not None:
            raise ValueError("init_fit starts a global fit, global_fit_dir loads one: set one")
        self.init_fit = None if init_fit is None else str(init_fit)
        self.select_on_train_subjects = bool(select_on_train_subjects)
        self.save_posteriors = bool(save_posteriors)
        self.output_dir = Path(output_dir)

    # -- building blocks ------------------------------------------------------------------

    def _buckets(self, records):
        """Length-bucketed model inputs for these sessions (indices follow ``records``)."""
        from aind_dynamic_foraging_models.glm_hmm import make_buckets

        return make_buckets(
            [(r["choices"], r["rewards"]) for r in records], self.n_lags, self.design,
            self.bucket_size,
        )

    def _fit_global(self, records, key):
        """K = 1 first, then K > 1 from its weights plus noise, keeping the best start.

        With ``init_fit``, K > 1 starts from the saved fit's states split into copies instead,
        plus a noiseless start; the last element returned then records the saved file.
        """
        from aind_dynamic_foraging_models.glm_hmm import (
            GLMHMM,
            Prior,
            fit_em,
            fit_with_restarts,
            prepare_data,
        )

        prior = Prior(self.prior_sigma_global, self.transition_alpha_global, self.stickiness)
        buckets = self._buckets(records)
        if self.init_fit is not None:
            return self._fit_global_from_split(records, buckets, prior, key)
        single = GLMHMM(1, self.n_lags, self.emission, self.num_newton_steps)
        # One row compression for K = 1 and every restart: it depends on the data, not on K.
        prepared = prepare_data(single, buckets)
        params, props = single.initialize()
        base = fit_em(single, params, props, buckets, prior, self.max_em_iters, self.em_tol,
                      prepared=prepared)
        if self.num_states == 1:
            return single, base, [base], {}
        model = GLMHMM(self.num_states, self.n_lags, self.emission, self.num_newton_steps)
        start = {name: np.asarray(value)[0]
                 for name, value in base.params.emissions._asdict().items()}
        best, results = fit_with_restarts(
            model, buckets, key, self.num_restarts, prior, self.init_noise,
            self.max_em_iters, self.em_tol, max_workers=self.num_workers, prepared=prepared,
            **start,
        )
        return model, best, results, {}

    def _fit_global_from_split(self, records, buckets, prior, key):
        """The global fit from ``init_fit``'s states split into copies (see ``__init__``)."""
        from aind_dynamic_foraging_models.glm_hmm import (
            GLMHMM,
            fit_em,
            fit_with_restarts,
            prepare_data,
        )
        from jax.experimental import enable_x64

        path = Path(self.init_fit)
        _, arrays, digest, check = self._read_fit(
            path, records, ("emission", "n_lags", "design", "num_newton_steps",
                            "prior_sigma_global", "transition_alpha_global", "stickiness"))
        start = _split_states(arrays, self.num_states)
        model = GLMHMM(self.num_states, self.n_lags, self.emission, self.num_newton_steps)
        prepared = prepare_data(model, buckets)
        with enable_x64():   # keep the split exact: it predicts as the saved fit
            params, props = model.initialize(**start)
        floor = fit_em(model, params, props, buckets, prior, self.max_em_iters, self.em_tol,
                       prepared=prepared)
        _, results = fit_with_restarts(
            model, buckets, key, self.num_restarts, prior, self.init_noise,
            self.max_em_iters, self.em_tol, max_workers=self.num_workers, prepared=prepared,
            **start,
        )
        results = [floor] + results
        best = max(results, key=lambda r: r.log_joint[-1])
        return model, best, results, {
            "glmhmm/global/init_fit": str(path),
            "glmhmm/global/init_fit_sha256": digest,
            "glmhmm/global/init_fit_num_states": len(arrays["initial_probs"]),
            "glmhmm/global/init_fit_data_check": check,
            # The split's K-state log joint before any EM update: the kept fit is never below it.
            "glmhmm/global/init_fit_start_log_joint": float(floor.log_joint[0]),
        }

    def _read_fit(self, path, train_records, keys):
        """An earlier run's ``fit.json``: checked, then its parameter arrays and sha256.

        ``keys`` are the settings that must equal this trainer's. The file must have been
        fitted on exactly ``train_records``: files that record
        ``glmhmm/global/train_data_sha256`` are checked by it; older files only by their
        training-trial count, and the check used is returned.

        Returns
        -------
        tuple
            (the parsed file, its ``global`` parameters as float64 arrays keyed as
            ``GLMHMM.initialize`` takes them, the file's sha256, the data check).
        """
        raw = path.read_bytes()
        saved = json.loads(raw)
        for key in keys:
            if saved["config"][key] != getattr(self, key):
                raise ValueError(f"{path}: {key} is {saved['config'][key]!r}, this fit has "
                                 f"{getattr(self, key)!r}")
        recorded = saved["summary"].get("glmhmm/global/train_data_sha256")
        if recorded is not None:
            check = "train_data_sha256"
            if recorded != _train_data_sha256(train_records):
                raise ValueError(f"{path}: fitted on other training sessions than this run's")
        else:
            check = "num_train_trials"
            n_saved = saved["summary"]["glmhmm/global/num_train_trials"]
            n_here = int(sum(len(r["choices"]) for r in train_records))
            if n_saved != n_here:
                raise ValueError(f"{path}: fitted on {n_saved} training trials, this run has "
                                 f"{n_here}")
            logger.warning("GLMHMMTrainer: %s predates the training-data digest; checked only "
                           "its training-trial count (%d).", path, n_here)
        g = saved["global"]
        arrays = {"initial_probs": np.asarray(g["initial_probs"], np.float64),
                  "transition_matrix": np.asarray(g["transition_matrix"], np.float64),
                  **{k: np.asarray(v, np.float64) for k, v in g["emissions"].items()}}
        return saved, arrays, hashlib.sha256(raw).hexdigest(), check

    def _load_global(self, train_records):
        """The global fit from ``global_fit_dir``, its file, the file's sha256 and the data check.

        The saved fit must have been made on exactly this run's training sessions, or its
        scores would count sessions it was fitted on. Files that record
        ``glmhmm/global/train_data_sha256`` are checked by it; older files only by their
        training-trial count, and the check used is logged.
        """
        from aind_dynamic_foraging_models.glm_hmm import GLMHMM, FitResult
        from jax.experimental import enable_x64

        path = self.global_fit_dir / f"{self.emission}_K{self.num_states}_L{self.n_lags}.json"
        # The model, and every setting that shaped the global fit: fit.json records this
        # trainer's config beside the loaded fit, so a mismatch would misattribute it.
        saved, saved_arrays, digest, check = self._read_fit(
            path, train_records,
            ("emission", "num_states", "n_lags", "design", "num_newton_steps",
             "prior_sigma_global", "transition_alpha_global", "stickiness",
             "num_restarts", "init_noise"))
        model = GLMHMM(self.num_states, self.n_lags, self.emission, self.num_newton_steps)
        with enable_x64():   # without it, jnp rounds the saved float64 parameters to float32
            params, _ = model.initialize(**saved_arrays)
        loaded = {"initial_probs": params.initial.probs,
                  "transition_matrix": params.transitions.transition_matrix,
                  **params.emissions._asdict()}
        for name, value in saved_arrays.items():
            if not np.array_equal(np.asarray(loaded[name]), value):
                raise RuntimeError(f"{path}: {name} did not load exactly")
        fit = FitResult(params, np.asarray(saved["global_log_joint_trace"]),
                        bool(saved["summary"]["glmhmm/global/converged"]))
        return model, fit, path, digest, check

    def _refit_subjects(self, model, global_params, by_subject_train, by_subject_eval):
        """Per-subject MAP refits from the global fit; one-step predictive on eval sessions.

        Returns per-subject results and, for every eval session, its predictive log probs.
        """
        from aind_dynamic_foraging_models.glm_hmm import (
            Prior,
            fit_em,
            predictive_log_probs,
        )

        prior = Prior(self.prior_sigma_subject, self.transition_alpha_subject, self.stickiness)
        if self.subject_prior_center == "global":   # Prior.mean needs foraging-models >= 0.27.0
            prior = prior._replace(mean=global_params.emissions)
        if self.transition_strength_subject is not None:
            A = np.asarray(global_params.transitions.transition_matrix, np.float64)
            prior = prior._replace(
                transition_concentration=1.0 + self.transition_strength_subject * A)
        _, props = model.initialize()
        subjects = []
        for subject in by_subject_train:
            if by_subject_eval.get(subject):
                subjects.append(subject)
            else:
                # Never drop a subject silently: the comparators score every subject.
                logger.warning("GLMHMMTrainer: subject %s has no eval sessions; not scored.",
                               subject)

        def refit(subject):
            train_records, eval_records = by_subject_train[subject], by_subject_eval[subject]
            fit = fit_em(model, global_params, props, self._buckets(train_records), prior,
                         self.max_em_iters, self.em_tol)
            eval_lp = predictive_log_probs(model, fit.params, self._buckets(eval_records))
            train_lp = predictive_log_probs(model, fit.params, self._buckets(train_records))
            return {
                "fit": fit,
                "eval_records": eval_records,
                "eval_log_probs": [eval_lp[i] for i in range(len(eval_records))],
                "train_records": train_records,
                "train_log_probs": [train_lp[i] for i in range(len(train_records))],
            }

        # Subjects are independent; results keep the subjects' order whatever num_workers is.
        # Compiled code is released between chunks, never while worker threads run.
        results = {}
        for start in range(0, len(subjects), RELEASE_EVERY):
            chunk = subjects[start:start + RELEASE_EVERY]
            if self.num_workers > 1:
                with ThreadPoolExecutor(self.num_workers) as pool:
                    results.update(zip(chunk, pool.map(refit, chunk)))
            else:
                results.update((subject, refit(subject)) for subject in chunk)
            _release_compiled(f"{start + len(chunk)} of {len(subjects)} subject refits")
        return results

    def _pooled(self, refits, which="eval"):
        """Pooled score over every refitted subject's ``which`` sessions."""
        records = [r for res in refits.values() for r in res[f"{which}_records"]]
        log_probs = [lp for res in refits.values() for lp in res[f"{which}_log_probs"]]
        return records, log_probs

    # -- the fit --------------------------------------------------------------------------

    def fit(self, bundle: DatasetBundle, loggers: Optional[Dict[str, Any]] = None) -> Dict:
        """Global fit, zero-shot and matched held-out scores, and the K-selection score.

        Parameters
        ----------
        bundle : DatasetBundle
            The training cohort; ``extras["heldout_raw"]`` and ``extras["heldout_metadata"]``
            carry the held-out cohort from the same loader.
        loggers : dict, optional
            May contain a ``"wandb"`` run.

        Returns
        -------
        dict
            Summary of fits and scores (also written to ``output_dir``).
        """
        import jax

        started = time.time()
        wandb_run = (loggers or {}).get("wandb")
        metadata = dict(bundle.metadata or {})
        if metadata.get("ignore_policy", "include") != "include":
            raise ValueError(
                "GLMHMMTrainer models left/right/ignore and needs data.ignore_policy=include; "
                f"got {metadata.get('ignore_policy')!r}."
            )
        if bundle.raw is None or len(bundle.raw) == 0:
            raise ValueError("GLMHMMTrainer requires bundle.raw with trial-level rows.")

        train_records = _sessions(bundle.raw, list(metadata["train_session_ids"]))
        logger.info(
            "GLMHMMTrainer: global fit on %d train sessions (%d trials) of %d subjects; "
            "K=%d emission=%s L=%d",
            len(train_records), sum(len(r["choices"]) for r in train_records),
            len({r["subject_id"] for r in train_records}), self.num_states, self.emission,
            self.n_lags,
        )
        key = jax.random.PRNGKey(int(self.seed or 0))
        loaded, seeded = None, {}
        if self.global_fit_dir is not None:
            model, global_fit, path, digest, check = self._load_global(train_records)
            restarts, loaded = [global_fit], {"glmhmm/global/loaded_from": str(path),
                                              "glmhmm/global/loaded_sha256": digest,
                                              "glmhmm/global/loaded_data_check": check}
        else:
            model, global_fit, restarts, seeded = self._fit_global(train_records, key)
        _release_compiled("the global fit")
        global_seconds = time.time() - started
        logger.info("GLMHMMTrainer: global fit in %.0fs, log joint %.2f (%s)",
                    global_seconds, global_fit.log_joint[-1],
                    "converged" if global_fit.converged else "NOT converged")

        summary: Dict[str, Any] = {
            "glmhmm/num_states": self.num_states,
            "glmhmm/emission": self.emission,
            "glmhmm/n_lags": self.n_lags,
            "glmhmm/global/log_joint": float(global_fit.log_joint[-1]),
            # The trace also holds the starting point's log joint: updates are one fewer.
            "glmhmm/global/em_iters": int(len(global_fit.log_joint) - 1),
            "glmhmm/global/converged": bool(global_fit.converged),
            "glmhmm/global/restart_log_joints": [float(r.log_joint[-1]) for r in restarts],
            "glmhmm/global/restart_converged": [bool(r.converged) for r in restarts],
            "glmhmm/global/num_train_trials": int(sum(len(r["choices"]) for r in train_records)),
            "glmhmm/global/fit_seconds": float(global_seconds),
            "glmhmm/subject_prior_center": self.subject_prior_center,
            "glmhmm/transition_strength_subject": self.transition_strength_subject,
            **(loaded or {}),
            **seeded,
            # Only a fresh fit, or a loaded one whose digest matched, vouches for its training
            # sessions; a count-checked legacy file passes on no digest it never had.
            **({"glmhmm/global/train_data_sha256": _train_data_sha256(train_records)}
               if loaded is None or loaded["glmhmm/global/loaded_data_check"] == "train_data_sha256"
               else {}),
        }

        # K-selection score: the per-subject protocol on the training cohort.
        if self.select_on_train_subjects:
            select_eval = _sessions(bundle.raw, list(metadata["eval_session_ids"]))
            select = self._refit_subjects(
                model, global_fit.params, _by_subject(train_records), _by_subject(select_eval)
            )
            scores = score_sessions(*self._pooled(select))
            summary.update({f"glmhmm/select/{k}": v for k, v in scores.items()})
            logger.info("GLMHMMTrainer: K-selection score (training cohort, per-subject "
                        "refits) %.5f", scores.get("eval_likelihood", float("nan")))

        heldout_df = (bundle.extras or {}).get("heldout_raw")
        heldout_meta = (bundle.extras or {}).get("heldout_metadata") or {}
        refits: Dict[str, Any] = {}
        if heldout_df is None or len(heldout_df) == 0:
            logger.warning("GLMHMMTrainer: no bundle.extras['heldout_raw']; held-out scoring "
                           "skipped (scoring the training cohort would leak).")
        else:
            refits = self._score_heldout(model, global_fit.params, heldout_df, heldout_meta,
                                         summary)

        summary["glmhmm/fit_seconds"] = float(time.time() - started)
        # Metrics first: an artifact that fails to write must not cost the run its scores.
        if wandb_run is not None:
            for name, value in summary.items():
                wandb_run.summary[name] = value
            self._log_per_subject_table(wandb_run, refits)
        self._write_artifacts(model, global_fit, restarts, refits, summary)
        self._log_output_artifact(wandb_run)
        return summary

    def _score_heldout(self, model, global_params, heldout_df, heldout_meta, summary):
        """Zero-shot and matched scores of the held-out cohort, written into ``summary``."""
        from aind_dynamic_foraging_models.glm_hmm import predictive_log_probs

        if "train_session_ids" not in heldout_meta or "eval_session_ids" not in heldout_meta:
            raise ValueError("bundle.extras['heldout_metadata'] must carry the held-out "
                             "loader's train/eval session ids.")
        train = _sessions(heldout_df, list(heldout_meta["train_session_ids"]))
        evals = _sessions(heldout_df, list(heldout_meta["eval_session_ids"]))

        zero_shot_lp = predictive_log_probs(model, global_params, self._buckets(evals))
        zero_shot = score_sessions(evals, [zero_shot_lp[i] for i in range(len(evals))])
        summary.update({f"heldout/zero_shot/{k}": v for k, v in zero_shot.items()})

        refits = self._refit_subjects(model, global_params, _by_subject(train),
                                      _by_subject(evals))
        records, log_probs = self._pooled(refits)
        matched = score_sessions(records, log_probs)
        summary["heldout/eval_likelihood"] = matched.get("eval_likelihood")
        summary["heldout/eval_log_lik_sum"] = matched.get("eval_log_lik_sum")
        summary["heldout/num_eval_trials"] = matched.get("num_eval_trials")
        summary["heldout/num_eval_subjects"] = len(refits)
        summary["heldout/n_subjects_not_converged"] = int(
            sum(not res["fit"].converged for res in refits.values())
        )
        summary.update({f"heldout/final/{k}": v for k, v in matched.items()})
        train_score = score_sessions(*self._pooled(refits, "train"))
        summary["heldout/train_likelihood"] = train_score.get("eval_likelihood")
        if records and records[0]["stage"] is None:
            logger.warning(
                "GLMHMMTrainer: no %s column, so no mature/non-mature split of the held-out "
                "score. Add it to data.cols_to_retain (the default list projects it out).",
                STAGE_COLUMN,
            )
        elif records:
            for name, mask_fn in _stage_masks().items():
                by_stage = score_sessions(records, log_probs, mask_fn)
                for key in ("eval_likelihood", "eval_likelihood_LR_engaged", "num_eval_trials"):
                    if key in by_stage:
                        summary[f"heldout/final/{key}_{name}"] = by_stage[key]
        logger.info(
            "GLMHMMTrainer: held-out zero-shot %.5f, matched %.5f (LR engaged %.5f) over %d "
            "subjects", zero_shot.get("eval_likelihood", float("nan")),
            matched.get("eval_likelihood", float("nan")),
            matched.get("eval_likelihood_LR_engaged", float("nan")), len(refits),
        )
        return refits

    # -- reporting ------------------------------------------------------------------------

    def _per_subject_rows(self, refits):
        """One row per held-out subject: split sizes, convergence and its matched scores."""
        rows = []
        for subject, res in refits.items():
            scores = score_sessions(res["eval_records"], res["eval_log_probs"])
            rows.append({
                "subject_id": subject,
                "n_train_sessions": len(res["train_records"]),
                "n_eval_sessions": len(res["eval_records"]),
                "n_eval_trials": scores.get("num_eval_trials", 0),
                "eval_log_lik_sum": scores.get("eval_log_lik_sum"),
                "eval_likelihood": scores.get("eval_likelihood"),
                "eval_likelihood_LR_engaged": scores.get("eval_likelihood_LR_engaged"),
                "eval_likelihood_engage": scores.get("eval_likelihood_engage"),
                "em_iters": int(len(res["fit"].log_joint) - 1),
                "converged": bool(res["fit"].converged),
            })
        return rows

    def _log_per_subject_table(self, wandb_run, refits):
        """Per-subject matched scores as a W&B table (paired per-mouse comparisons)."""
        rows = self._per_subject_rows(refits)
        if not rows:
            return
        try:
            import wandb

            table = wandb.Table(columns=list(rows[0]))
            for row in rows:
                table.add_data(*row.values())
            wandb_run.log({"heldout/per_subject": table})
        except Exception:  # pragma: no cover - W&B availability
            logger.exception("Could not log the per-subject table; continuing.")

    def _config(self):
        """The settings that define this fit, as recorded in fit.json and the W&B artifact."""
        return {
            k: getattr(self, k) for k in (
                "num_states", "emission", "design", "n_lags", "prior_sigma_global",
                "transition_alpha_global", "prior_sigma_subject", "transition_alpha_subject",
                "stickiness", "num_restarts", "init_noise", "em_tol", "max_em_iters",
                "bucket_size", "num_newton_steps", "num_workers", "subject_prior_center",
                "transition_strength_subject", "init_fit", "seed",
            )
        }

    def _log_output_artifact(self, wandb_run):
        """Upload ``output_dir/glmhmm`` to W&B, so the fit outlives this filesystem.

        As the GRU's ``gru-output-<run id>`` and the HB trainer's posterior artifact. The
        files sit outside ``wandb_run.dir`` (on Beaker, under ``/results``), so without this
        the parameters and per-trial posteriors are lost when local results are cleaned up.
        A failed upload is logged and never fails the fit: the scores are already on W&B.
        """
        folder = self.output_dir / "glmhmm"
        if wandb_run is None or not folder.is_dir():
            return
        try:
            import wandb

            name = f"glmhmm-output-{getattr(wandb_run, 'id', None) or 'latest'}"
            artifact = wandb.Artifact(name, type="glmhmm-output", metadata=self._config())
            artifact.add_dir(str(folder))
            wandb_run.log_artifact(artifact)
            logger.info("GLMHMMTrainer: logged artifact %s", name)
        except Exception as error:  # never fail a finished fit over telemetry
            logger.warning("GLMHMMTrainer: could not log the output artifact: %s", error)

    def _write_artifacts(self, model, global_fit, restarts, refits, summary):
        """Parameters, per-subject scores and (optionally) per-trial outputs on disk."""
        from model_trainers.hb_trainer import _source_revisions

        out = self.output_dir / "glmhmm"
        out.mkdir(parents=True, exist_ok=True)
        record = {
            "config": self._config(),
            "summary": summary,
            "global": _params_to_lists(global_fit.params),
            "global_log_joint_trace": np.asarray(global_fit.log_joint).tolist(),
            "subjects": {s: _params_to_lists(res["fit"].params) for s, res in refits.items()},
            **_source_revisions(),
        }
        (out / "fit.json").write_text(json.dumps(record, indent=1, default=str))
        rows = self._per_subject_rows(refits)
        if rows:
            pd.DataFrame(rows).to_csv(out / "heldout_per_subject.csv", index=False)
        if self.save_posteriors and refits:
            try:
                self._write_posteriors(model, refits, out)
            except Exception:  # e.g. no parquet engine in the environment
                logger.exception("GLMHMMTrainer: could not write heldout_trials.parquet; "
                                 "the fit, scores and fit.json are unaffected.")
        logger.info("GLMHMMTrainer: wrote artifacts to %s", out)

    def _write_posteriors(self, model, refits, out):
        """Per-trial predictive and state posteriors of held-out sessions, one parquet.

        Rows are keyed by (subject_id, ses_idx, trial) with the split and stage, so the
        numbers can be joined with any other model's per-trial outputs. Smoothed posteriors
        use the whole session: they describe it, they never score it.
        """
        from aind_dynamic_foraging_models.glm_hmm import state_posteriors

        frames = []
        for n, (subject, res) in enumerate(refits.items(), start=1):
            if n % RELEASE_EVERY == 0:
                _release_compiled(f"posteriors of {n} subjects")
            for split in ("train", "eval"):
                records = res[f"{split}_records"]
                posts = state_posteriors(model, res["fit"].params, self._buckets(records))
                for i, (record, lp) in enumerate(zip(records, res[f"{split}_log_probs"])):
                    frame = {
                        "subject_id": subject,
                        "ses_idx": record["ses_idx"],
                        "trial": record["trial"],
                        "split": split,
                        "choice": record["choices"],
                        "logp_left": lp[:, 0].astype(np.float32),
                        "logp_right": lp[:, 1].astype(np.float32),
                        "logp_ignore": lp[:, 2].astype(np.float32),
                        "viterbi": posts[i]["viterbi"].astype(np.int8),
                    }
                    if record["stage"] is not None:
                        frame["stage"] = record["stage"]
                    for k in range(model.num_states):
                        frame[f"filtered_{k}"] = posts[i]["filtered"][:, k].astype(np.float32)
                        frame[f"smoothed_{k}"] = posts[i]["smoothed"][:, k].astype(np.float32)
                    frames.append(pd.DataFrame(frame))
        pd.concat(frames, ignore_index=True).to_parquet(out / "heldout_trials.parquet")
