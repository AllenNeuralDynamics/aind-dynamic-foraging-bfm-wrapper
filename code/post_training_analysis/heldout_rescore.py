"""Re-score held-out mice of a finished multisubject GRU with an explicit fit/score table.

Wrapper #126 (studies #148, study 17). This extends the re-score-only path of
``resume_heldout_beaker.py``: the same source run, the same held-out fine-tune
(``heldout_finetuning.run_heldout_subject_finetuning_from_config``, only the new subject
embeddings are tuned) and the same fine-tune settings, read from the source run's
``auto_heldout_finetune`` block. Three things differ:

* the held-out mice are an explicit list, not the source run's reserved set;
* an explicit per-session role table (``subject_id, session_id, role`` with role ``fit`` or
  ``score``) replaces the ``eval_every_n`` alternation. Pass A tunes the embedding on the
  ``fit`` sessions and scores the ``score`` sessions; ``--swap`` (pass B) inverts them.
  Sessions the loader has but the table lacks, and the reverse, are counted and listed in
  the manifest and are never used;
* W&B logging, if asked for, goes to a NEW run, never into the source run.

Outputs in ``--output-dir``: ``trial_predictions.csv.gz`` (p_left, p_right, p_ignore per
trial; p_ignore is NaN for a 2-way model), ``session_scores.csv`` and ``mouse_scores.csv``
(summed log-likelihoods and trial counts, left/right on engaged trials and full 3-way),
``subject_embeddings.csv`` (the fine-tuned embedding per mouse), the fine-tune's
``subject_index_map.json`` and ``session_context_map.json`` (session-conditioned models
only), a byte copy of the roles input (``roles.<ext>``), and ``manifest.json``. ``extract_heldout_trial_states`` rebuilds the tuned model
from these and the source run, and returns the held-out mice's per-trial GRU states.

``--session-lambda`` sets the session_curriculum_lambda used in BOTH the fine-tune and the
scoring forward pass: ``checkpoint`` (default) uses the selected checkpoint's own lambda, so
a checkpoint chosen at lambda = 0 is scored with the session delta off, as it was selected;
``1`` is the auto held-out fine-tune's behaviour (studies 01/02). The manifest and the
per-trial table record the checkpoint's lambda and the lambda used.

Run from the wrapper's ``code/``::

    python -m post_training_analysis.heldout_rescore \\
        --run-id <wandb_run_id> --entity AIND-disRNN --project mice_ignore_scaling \\
        --subjects heldout_mice.txt --roles sessions.csv [--swap] \\
        --output-dir /results/rescore
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROLES = ("fit", "score")
def roles_copy_name(roles_path: str | Path) -> str:
    """File name of the re-score's copy of its roles input: ``roles`` + the input's suffix."""
    return "roles" + Path(roles_path).suffix


MAP_FILES = {
    "subject_index_map": "subject_index_map.json",
    "session_context_map": "session_context_map.json",
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_subject_list(spec: str) -> list[str]:
    """Mouse ids from a file (one per line, ``#`` comments) or a comma-separated list."""
    path = Path(spec).expanduser()
    if path.is_file():
        tokens = [line.split("#", 1)[0].strip() for line in path.read_text().splitlines()]
    else:
        tokens = [token.strip() for token in spec.split(",")]
    subjects = [token for token in tokens if token]
    if not subjects:
        raise ValueError(f"No subject ids in {spec!r}.")
    if len(set(subjects)) != len(subjects):
        raise ValueError(f"Duplicate subject ids in {spec!r}.")
    return subjects


def read_role_table(path: str | Path) -> pd.DataFrame:
    """Read ``subject_id, session_id, role`` from a CSV or parquet file."""
    path = Path(path).expanduser()
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype=str)
    missing = {"subject_id", "session_id", "role"} - set(table.columns)
    if missing:
        raise ValueError(f"Role table {path} lacks columns {sorted(missing)}.")
    table = table[["subject_id", "session_id", "role"]].astype(str)
    bad_roles = sorted(set(table["role"]) - set(ROLES))
    if bad_roles:
        raise ValueError(f"Role table {path} has roles {bad_roles}; allowed: {list(ROLES)}.")
    duplicated = table.loc[table["session_id"].duplicated(), "session_id"].tolist()
    if duplicated:
        raise ValueError(f"Role table {path} lists sessions more than once: {duplicated[:10]}.")
    return table


def reconcile_session_roles(
    loader_sessions: pd.DataFrame,
    roles: pd.DataFrame,
    *,
    subjects: Sequence[str],
    swap: bool,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Map each mouse's sessions to fine-tune (adapt) and scored (test) lists.

    ``loader_sessions`` holds the ``subject_id, session_id`` pairs the data loader keeps.
    Only sessions present in both the loader and the role table are used; the others are
    reported. Pass A tunes on ``fit`` and scores ``score``; ``swap`` inverts that.
    """
    subjects = [str(subject) for subject in subjects]
    roles = roles[roles["subject_id"].isin(subjects)]
    loader = loader_sessions[["subject_id", "session_id"]].astype(str).drop_duplicates()
    merged = loader.merge(roles, on=["subject_id", "session_id"], how="outer", indicator=True)
    loader_only = merged[merged["_merge"] == "left_only"]
    table_only = merged[merged["_merge"] == "right_only"]
    used = merged[merged["_merge"] == "both"]

    tune_role, score_role = ("score", "fit") if swap else ("fit", "score")
    split: dict[str, dict[str, list[str]]] = {}
    incomplete: list[str] = []
    for subject in subjects:
        rows = used[used["subject_id"] == subject]
        adapt = sorted(rows.loc[rows["role"] == tune_role, "session_id"])
        test = sorted(rows.loc[rows["role"] == score_role, "session_id"])
        if not adapt or not test:
            incomplete.append(subject)
            continue
        split[subject] = {"adapt_session_ids": adapt, "test_session_ids": test}
    if incomplete:
        raise ValueError(
            "These mice lack a fine-tune or a scored session (or any session) after "
            f"reconciling the role table with the loader: {incomplete}."
        )

    def _listing(frame: pd.DataFrame) -> dict[str, Any]:
        return {"count": int(len(frame)), "session_ids": sorted(frame["session_id"].tolist())}

    report = {
        "n_subjects_requested": len(subjects),
        "n_subjects_scored": len(split),
        "subjects_without_loader_sessions": sorted(set(subjects) - set(loader["subject_id"])),
        "subjects_without_role_rows": sorted(set(subjects) - set(roles["subject_id"])),
        "sessions_in_loader_not_in_table": _listing(loader_only),
        "sessions_in_table_not_in_loader": _listing(table_only),
        "n_sessions_used": int(len(used)),
        "n_sessions_tuned": int(sum(len(v["adapt_session_ids"]) for v in split.values())),
        "n_sessions_scored": int(sum(len(v["test_session_ids"]) for v in split.values())),
    }
    for key in ("sessions_in_loader_not_in_table", "sessions_in_table_not_in_loader"):
        if report[key]["count"]:
            logger.warning("%s: %d session(s), not used.", key, report[key]["count"])
    return split, report


def build_rescore_bundle(
    *,
    source_run: Any,
    heldout_selector: Mapping[str, Any],
    fine_tune_cfg: Mapping[str, Any],
    roles: pd.DataFrame,
    swap: bool,
) -> tuple[Any, dict[str, Any]]:
    """Load the listed mice like the held-out fine-tune does, then apply the role table."""
    from data_loaders import mice as mice_loader
    from post_training_analysis import heldout_finetuning as hf
    from utils.multisubject import load_subject_index_map

    # Only mice new to the source run get a tuned embedding; a training mouse would keep its
    # frozen embedding and be "scored" on data it was trained on.
    source_subjects, _ = load_subject_index_map(source_run.subject_index_map_path)
    seen = sorted({str(s) for s in heldout_selector.get("test_subject_ids") or []} & {str(s) for s in source_subjects})
    if seen:
        raise ValueError(f"These mice are in the source run's training set, not held out: {seen}.")

    source_data_cfg = dict(source_run.run_config.get("data") or {})
    ignore_policy = str(source_data_cfg.get("ignore_policy", "exclude"))
    heldout_df, subject_ids = hf._load_heldout_snapshot_selection(heldout_selector=heldout_selector)
    heldout_df["subject_id"] = heldout_df["subject_id"].astype(str)
    heldout_df, timing_feature_map = hf._attach_heldout_timing_features(
        heldout_df, heldout_selector=heldout_selector, source_data_cfg=source_data_cfg
    )
    if timing_feature_map is not None:
        source_data_cfg = {**source_data_cfg, "features": timing_feature_map}
    heldout_df, source_data_cfg = hf._apply_heldout_choice_coding(
        heldout_df, source_data_cfg=source_data_cfg
    )

    kept =mice_loader._align_raw_df_with_valid_sessions(heldout_df, ignore_policy=ignore_policy)
    loader_sessions = kept[["subject_id", "ses_idx"]].rename(columns={"ses_idx": "session_id"})
    split, report = reconcile_session_roles(
        loader_sessions, roles, subjects=[str(s) for s in subject_ids], swap=swap
    )
    # Every loader session stays in the packed sequence, so each session keeps the
    # session index (and per-mouse maximum) it has in training; sessions without a role
    # are only left out of the fine-tune and the scoring.
    bundle = hf._build_local_heldout_bundle(
        heldout_df=heldout_df,
        heldout_subject_ids=[str(s) for s in subject_ids if str(s) in split],
        source_data_cfg=source_data_cfg,
        fine_tune_cfg=fine_tune_cfg,
        session_split_by_subject=split,
        allow_unassigned_sessions=True,
    )
    bundle.metadata["dataset_id"] = f"rescore_pass_{'B' if swap else 'A'}"
    return bundle, report


def summarize_scores(table: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Summed log-likelihoods and trial counts per group."""
    grouped = table.groupby(list(keys), sort=True)
    return grouped.agg(
        ll_lr_sum=("ll_lr", "sum"),
        n_engaged=("ll_lr", "count"),
        ll_3way_sum=("ll_3way", lambda v: v.sum(min_count=1)),
        n_trials_3way=("ll_3way", "count"),
    ).reset_index()


def checkpoint_lambda(model_dir: str | Path, step: int | None, *, final: bool = False) -> float | None:
    """The session_curriculum_lambda recorded for one checkpoint, if any.

    Looks up the step in ``checkpoints/index.json``, then in ``output_summary.json``'s
    checkpoint list; for the final params it falls back to the summary's
    ``session_curriculum.final_lambda``.
    """
    outputs = Path(model_dir) / "outputs"
    index_path = outputs / "checkpoints" / "index.json"
    summary_path = outputs / "output_summary.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if step is not None:
        for record in [*(index.get("checkpoints") or []), *(summary.get("checkpoints") or [])]:
            if record.get("step") is not None and int(record["step"]) == int(step):
                if record.get("session_curriculum_lambda") is not None:
                    return float(record["session_curriculum_lambda"])
    final_lambda = (summary.get("session_curriculum") or {}).get("final_lambda")
    return float(final_lambda) if final and final_lambda is not None else None


def rescore_finetune_config(
    model_dir: str | Path, subjects: Sequence[str], *, checkpoint: str | None = None
) -> dict[str, Any]:
    """The held-out fine-tune config for ``subjects``, read from the source run's
    ``auto_heldout_finetune`` block; ``checkpoint`` overrides its checkpoint policy."""
    import yaml

    from resume_heldout_beaker import _build_finetune_config

    source_cfg = yaml.safe_load((Path(model_dir) / "inputs.yaml").read_text())
    config = _build_finetune_config(source_cfg, Path(model_dir))
    if checkpoint is not None:
        config["source_run"]["checkpoint_policy"] = checkpoint
    config["heldout_subjects"]["test_subject_ids"] = list(subjects)
    return config


@dataclass(frozen=True)
class TunedHeldoutModel:
    """A re-score's tuned model, rebuilt from its saved outputs (``rebuild_tuned_heldout_model``)."""

    params: Any
    make_eval_network: Any
    bundle: Any
    source_run: Any
    architecture: dict[str, Any]
    manifest: dict[str, Any]
    session_lambda: float


def rebuild_tuned_heldout_model(
    model_dir: str | Path,
    rescore_dir: str | Path,
    *,
    roles: str | Path | None = None,
    extra_cols_to_retain: Sequence[str] = (),
) -> TunedHeldoutModel:
    """Rebuild the tuned held-out model of a re-score from its saved outputs.

    ``model_dir`` is the SOURCE run (e.g. its hydrated ``gru-output`` artifact);
    ``rescore_dir`` holds this tool's outputs (the ``heldout-rescore`` artifact):
    ``manifest.json``, ``subject_embeddings.csv``, ``subject_index_map.json`` and, for a
    session-conditioned model, ``session_context_map.json``. The fine-tune's own params are
    not read: the tuned model is the manifest's source checkpoint (checked by sha256) with
    the logged embeddings in the rows ``subject_index_map.json`` gives them. The held-out
    data are rebuilt as for scoring (``build_rescore_bundle``, same roles file and pass),
    and the rebuilt subject index and session context must equal the saved maps.
    ``roles`` defaults to the re-score's own copy of the roles file (``roles.<ext>`` in
    ``rescore_dir``), else the manifest's path; either way it must match the manifest's sha256.
    ``extra_cols_to_retain`` are raw columns to keep in ``bundle.raw``.
    """
    from post_training_analysis import heldout_finetuning as hf
    from post_training_analysis import gru_trial_states as gts
    from post_training_analysis.generative_analysis import resolve_model_run
    from utils.multisubject import (
        SUBJECT_TABLE_KEY,
        expand_local_multisubject_params,
        load_session_context_map,
        load_subject_index_map,
        resolve_subject_embedding_module_key,
    )

    model_dir = Path(model_dir).expanduser().resolve()
    rescore_dir = Path(rescore_dir).expanduser()
    manifest = json.loads((rescore_dir / "manifest.json").read_text())
    checkpoint = manifest["checkpoint"]
    if roles is None:
        local_copy = rescore_dir / roles_copy_name(manifest["roles"]["path"])
        roles = local_copy if local_copy.exists() else manifest["roles"]["path"]
    roles_path = Path(roles).expanduser()
    if _sha256_bytes(roles_path.read_bytes()) != manifest["roles"]["sha256"]:
        raise ValueError(f"Roles file {roles_path} is not the one the re-score used.")

    source_run = resolve_model_run(model_dir, split="train", checkpoint_policy=checkpoint["label"])
    if _sha256_bytes(Path(source_run.params_path).read_bytes()) != checkpoint["params_sha256"]:
        raise ValueError(f"{source_run.params_path} is not the checkpoint the re-score tuned.")
    subject_to_index, index_to_subject = load_subject_index_map(
        rescore_dir / MAP_FILES["subject_index_map"]
    )
    _, source_index_to_subject = load_subject_index_map(source_run.subject_index_map_path)
    n_source = len(source_index_to_subject)
    if any(index_to_subject[i] != source_index_to_subject[i] for i in range(n_source)):
        raise ValueError("The saved subject index map does not extend the source run's.")
    heldout_subjects = [index_to_subject[i] for i in range(n_source, len(index_to_subject))]

    config = rescore_finetune_config(model_dir, heldout_subjects, checkpoint=checkpoint["label"])
    resolved = hf._resolve_runtime_config(config, source_run=source_run, output_root_override=None)
    selector = dict(resolved["heldout_subjects"])
    selector["cols_to_retain"] = list(
        dict.fromkeys(
            [*(selector.get("cols_to_retain") or gts._DEFAULT_COLS_TO_RETAIN), *extra_cols_to_retain]
        )
    )
    target_bundle, _ = build_rescore_bundle(
        source_run=source_run,
        heldout_selector=selector,
        fine_tune_cfg=resolved["heldout_finetuning"],
        roles=read_role_table(roles_path),
        swap=bool(manifest["swap"]),
    )
    architecture = dict(source_run.run_config["model"].get("architecture") or {})
    bundle, _, appended_indices, rebuilt_subject_to_index, _ = hf._build_global_heldout_bundle(
        source_run=source_run,
        heldout_selector=selector,
        fine_tune_cfg=resolved["heldout_finetuning"],
        architecture=architecture,
        target_bundle=target_bundle,
    )
    if {str(k): int(v) for k, v in rebuilt_subject_to_index.items()} != {
        str(k): int(v) for k, v in subject_to_index.items()
    }:
        raise ValueError("The rebuilt subject index differs from the saved subject_index_map.json.")
    context_path = rescore_dir / MAP_FILES["session_context_map"]
    if context_path.exists():
        rebuilt_context = json.loads(json.dumps(bundle.metadata["session_context"], default=str))
        if rebuilt_context != load_session_context_map(context_path):
            raise ValueError("The rebuilt session context differs from the saved session_context_map.json.")
    elif str(architecture.get("session_encoding_type", "none")).lower() != "none":
        raise FileNotFoundError(f"A session-conditioned model needs {context_path}.")

    params = expand_local_multisubject_params(
        hf._load_params(source_run.params_path), n_new_subjects=len(appended_indices)
    )
    module = resolve_subject_embedding_module_key(params)
    embeddings = pd.read_csv(rescore_dir / "subject_embeddings.csv", dtype={"subject_id": str})
    if sorted(embeddings["subject_id"]) != sorted(heldout_subjects):
        raise ValueError("subject_embeddings.csv does not hold exactly the appended mice.")
    table = np.array(params[module][SUBJECT_TABLE_KEY], dtype=float)
    rows = [subject_to_index[subject] for subject in embeddings["subject_id"]]
    table[rows] = embeddings[[c for c in embeddings.columns if c.startswith("emb_")]].to_numpy()
    params[module][SUBJECT_TABLE_KEY] = table

    session_lambda = float(checkpoint["finetune_session_curriculum_lambda"])
    make_eval_network = hf._make_heldout_gru_network(
        architecture=architecture,
        model_config=source_run.model_config,
        metadata=bundle.metadata,
        session_lambda=session_lambda,
    )
    return TunedHeldoutModel(
        params=params,
        make_eval_network=make_eval_network,
        bundle=bundle,
        source_run=source_run,
        architecture=architecture,
        manifest=manifest,
        session_lambda=session_lambda,
    )


def extract_heldout_trial_states(
    model_dir: str | Path,
    rescore_dir: str | Path,
    *,
    roles: str | Path | None = None,
    extra_cols_to_retain: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-trial GRU states of the held-out mice, rebuilt from a re-score's saved outputs.

    The tuned model and its held-out data come from ``rebuild_tuned_heldout_model`` (see
    there for the inputs and the checks).

    Returns ``(trial_df, info)`` in the ``gru_trial_states`` layout (see its timing
    convention) for every trial the model steps through, plus ``use``: ``tuned``,
    ``scored`` or ``none`` (a session without a role: in the sequence, never tuned or
    scored; ``trial_predictions.csv.gz`` leaves these out).
    """
    from post_training_analysis import heldout_finetuning as hf
    from post_training_analysis import gru_trial_states as gts

    if extra_cols_to_retain is None:
        extra_cols_to_retain = gts.TASK_STATE_COLUMNS
    tuned = rebuild_tuned_heldout_model(
        model_dir, rescore_dir, roles=roles, extra_cols_to_retain=extra_cols_to_retain
    )
    bundle, source_run = tuned.bundle, tuned.source_run
    output_df, n_action_logits = hf._gru_output_dataframe(
        params=tuned.params, make_eval_network=tuned.make_eval_network, bundle=bundle
    )
    split = hf._trial_probability_table_from_output(output_df, n_action_logits, bundle=bundle)["split"]
    output_df["use"] = split.map({"train": "tuned", "eval": "scored", "none": "none"}).to_numpy()
    trial_df = gts.build_trial_states_table(
        output_df, metadata=bundle.metadata, extra_columns=[*extra_cols_to_retain, "use"]
    )
    scored = trial_df[trial_df["use"] == "scored"]
    info = {
        "model_dir": str(Path(model_dir).expanduser().resolve()),
        "rescore_dir": str(Path(rescore_dir).expanduser()),
        "pass": tuned.manifest["pass"],
        "checkpoint_label": tuned.manifest["checkpoint"]["label"],
        "params_path": source_run.params_path,
        "session_lambda": tuned.session_lambda,
        "n_actions": int(n_action_logits),
        "n_trials": int(len(trial_df)),
        "n_trials_by_use": {k: int(v) for k, v in trial_df["use"].value_counts().items()},
        "n_sessions": int(trial_df["ses_idx"].nunique()),
        "n_subjects": int(trial_df["subject_id"].nunique()),
        "hidden_size": int(len(gts.state_columns(trial_df))),
        "pooled_trial_likelihood_scored": gts.pooled_trial_likelihood(scored),
        # The readout is not tuned, so the source checkpoint's readout applies.
        "readout_max_abs_error": gts.readout_reconstruction_error(trial_df, source_run.params_path),
    }
    return trial_df, info


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", help="Finished W&B run whose gru-output artifact to score.")
    source.add_argument("--model-dir", help="Local run dir (inputs.yaml + outputs/).")
    parser.add_argument("--entity", default="AIND-disRNN", help="Entity of --run-id.")
    parser.add_argument("--project", default="mice_ignore_scaling", help="Project of --run-id.")
    parser.add_argument("--subjects", required=True, help="Held-out mice: file or comma list.")
    parser.add_argument("--roles", required=True, help="subject_id,session_id,role CSV/parquet.")
    parser.add_argument("--swap", action="store_true", help="Pass B: tune on score, score fit.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="best_eval (the source run's default), final, or step_<N>.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Default: the source run's.")
    parser.add_argument("--n-steps", type=int, default=None, help="Default: the source run's.")
    parser.add_argument("--lr", type=float, default=None, help="Default: the source run's.")
    parser.add_argument(
        "--session-lambda",
        choices=("checkpoint", "1"),
        default="checkpoint",
        help="session_curriculum_lambda for the fine-tune and scoring: the selected "
        "checkpoint's own (default) or 1 (the auto held-out fine-tune, studies 01/02).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-project", default=None, help="Log to a NEW run here.")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-name", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
    )
    from post_training_analysis import heldout_finetuning as hf
    from post_training_analysis.generative_analysis import resolve_model_run
    from utils.multisubject import extract_subject_embeddings_from_params, load_subject_index_map
    from utils.run_helpers import _code_versions

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pass_label = "B" if args.swap else "A"

    if args.run_id:
        from post_training_analysis.wandb_model_dir import hydrate_model_dir

        model_dir = hydrate_model_dir(
            args.run_id,
            project=args.project,
            entity=args.entity,
            # One directory per source run, so a reused --output-dir never mixes checkpoints.
            dest=output_dir / "source" / f"{args.entity}__{args.project}__{args.run_id}",
        )
    else:
        model_dir = Path(args.model_dir).expanduser().resolve()

    subjects = read_subject_list(args.subjects)
    roles_path = Path(args.roles).expanduser()
    roles = read_role_table(roles_path)

    config = rescore_finetune_config(model_dir, subjects, checkpoint=args.checkpoint)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.n_steps is not None:
        config["heldout_finetuning"]["n_steps"] = args.n_steps
    if args.lr is not None:
        config["heldout_finetuning"]["lr"] = args.lr
    config["heldout_finetuning"]["export_trial_predictions"] = True
    config["output"]["output_root"] = str(output_dir / "finetune")

    source_run = resolve_model_run(
        model_dir, split="train", checkpoint_policy=config["source_run"]["checkpoint_policy"]
    )
    if source_run.model_type != "gru":
        raise ValueError("heldout_rescore supports GRU source runs only.")
    # index.json may hold absolute paths from the training machine; one that happens to
    # exist here could be another run's file. Score only params inside this run's dir.
    if not Path(source_run.params_path).resolve().is_relative_to(Path(model_dir).resolve()):
        raise ValueError(
            f"Selected params {source_run.params_path} lie outside the source run dir "
            f"{model_dir}; refusing to score another run's checkpoint."
        )
    selected_lambda = checkpoint_lambda(
        model_dir, source_run.checkpoint_step, final=source_run.checkpoint_label == "final"
    )
    if args.session_lambda == "checkpoint":
        if selected_lambda is None:
            raise ValueError(
                f"--session-lambda checkpoint: no session_curriculum_lambda recorded for "
                f"checkpoint {source_run.checkpoint_label}; pass --session-lambda 1 explicitly."
            )
        session_lambda = selected_lambda
    else:
        session_lambda = 1.0
    config["heldout_finetuning"]["session_curriculum_lambda"] = session_lambda
    resolved = hf._resolve_runtime_config(config, source_run=source_run, output_root_override=None)
    bundle, reconciliation = build_rescore_bundle(
        source_run=source_run,
        heldout_selector=resolved["heldout_subjects"],
        fine_tune_cfg=resolved["heldout_finetuning"],
        roles=roles,
        swap=args.swap,
    )

    architecture = dict(source_run.run_config["model"].get("architecture") or {})
    source_data_cfg = dict(source_run.run_config.get("data") or {})
    checkpoint = {
        "policy": source_run.checkpoint_policy,
        "step": source_run.checkpoint_step,
        "label": source_run.checkpoint_label,
        "params_path": source_run.params_path,
        "params_sha256": _sha256_bytes(Path(source_run.params_path).read_bytes()),
        "session_curriculum_lambda": selected_lambda,
        "session_conditioning": str(architecture.get("session_encoding_type", "none")),
        # The lambda actually used in the fine-tune and the scoring forward pass.
        "session_lambda_mode": args.session_lambda,
        "finetune_session_curriculum_lambda": session_lambda,
    }
    manifest: dict[str, Any] = {
        "tool": "post_training_analysis.heldout_rescore",
        "wrapper_commit": _code_versions().get("wrapper_commit"),
        "source": {
            "run_id": args.run_id,
            "entity": args.entity if args.run_id else None,
            "project": args.project if args.run_id else None,
            "model_dir": str(model_dir),
            "snapshot": source_data_cfg.get("snapshot"),
            "ignore_policy": source_data_cfg.get("ignore_policy"),
        },
        "checkpoint": checkpoint,
        "pass": pass_label,
        "swap": bool(args.swap),
        "subjects": {
            "spec": args.subjects,
            "n": len(subjects),
            "sha256": _sha256_bytes("\n".join(sorted(subjects)).encode()),
        },
        "roles": {
            "path": str(roles_path),
            "sha256": _sha256_bytes(roles_path.read_bytes()),
        },
        "finetune": {
            "seed": int(resolved["seed"]),
            "n_steps": int(resolved["heldout_finetuning"]["n_steps"]),
            "lr": float(resolved["heldout_finetuning"]["lr"]),
            "batch_mode": resolved["heldout_finetuning"]["batch_mode"],
        },
        "reconciliation": reconciliation,
    }
    logger.info(
        "Pass %s: %d mice, checkpoint %s (lambda=%s, scored at lambda=%s)",
        pass_label,
        reconciliation["n_subjects_scored"],
        checkpoint["label"],
        checkpoint["session_curriculum_lambda"],
        session_lambda,
    )

    wandb_run = None
    if args.wandb_project:
        from utils.run_helpers import _init_wandb_with_fallback

        wandb_run = _init_wandb_with_fallback(
            {
                "entity": args.wandb_entity,
                "project": args.wandb_project,
                "group": args.wandb_group,
                "name": args.wandb_name or f"rescore-{args.run_id or Path(model_dir).name}-{pass_label}",
                "job_type": "heldout_rescore",
                "config": manifest,
                "dir": str(output_dir),
            }
        )
    try:
        result = hf.run_heldout_subject_finetuning_from_config(
            config,
            target_bundle=bundle,
            wandb_run=wandb_run,
            wandb_key_prefix="heldout" if wandb_run is not None else None,
            wandb_step_offset=0 if wandb_run is not None else None,
        )

        role_by_session = roles.set_index("session_id")["role"]
        trials = pd.read_csv(result["trial_predictions_path"], dtype={"subject_id": str})
        trials = trials.rename(columns={"animal_response": "response"})
        trials["session_id"] = trials.pop("source_ses_idx").astype(str)
        trials = trials.drop(columns=["ses_idx"])
        # Sessions without a role are in the model's sequence (for their session index)
        # but neither tuned nor scored: leave them out of every output table.
        trials = trials[trials["split"] != "none"].copy()
        trials["role"] = trials["session_id"].map(role_by_session)
        trials["pass"] = pass_label
        trials["use"] = trials.pop("split").map({"train": "tuned", "eval": "scored"})
        trials["source_run_id"] = args.run_id
        trials["checkpoint_step"] = checkpoint["step"]
        trials["checkpoint_lambda"] = checkpoint["session_curriculum_lambda"]
        trials["session_lambda"] = session_lambda
        # ll_observed is the log-probability over the model's classes: 3-way only for a
        # 3-way model. ll_lr (engaged trials, renormalised over left/right) comes as is.
        three_way = bool(trials["p_ignore"].notna().all())
        trials["ll_3way"] = trials.pop("ll_observed") if three_way else np.nan
        columns = [
            "subject_id", "session_id", "trial", "response", "p_left", "p_right", "p_ignore",
            "role", "pass", "use", "ll_lr", "ll_3way",
            "source_run_id", "checkpoint_step", "checkpoint_lambda", "session_lambda",
        ]
        trials = trials[columns]
        session_scores = summarize_scores(trials, ["subject_id", "session_id", "role", "pass", "use"])
        mouse_scores = summarize_scores(trials, ["subject_id", "pass", "use"])

        params = hf._load_params(result["params_path"])
        embeddings = extract_subject_embeddings_from_params(params)
        subject_to_index, _ = load_subject_index_map(result["subject_index_map_path"])
        scored_subjects = sorted(trials["subject_id"].unique())
        embedding_table = pd.DataFrame(
            [embeddings[subject_to_index[subject]] for subject in scored_subjects],
            columns=[f"emb_{i}" for i in range(embeddings.shape[1])],
        )
        embedding_table.insert(0, "pass", pass_label)
        embedding_table.insert(0, "subject_id", scored_subjects)

        outputs = {
            "trial_predictions": output_dir / "trial_predictions.csv.gz",
            "session_scores": output_dir / "session_scores.csv",
            "mouse_scores": output_dir / "mouse_scores.csv",
            "subject_embeddings": output_dir / "subject_embeddings.csv",
        }
        trials.to_csv(outputs["trial_predictions"], index=False)
        session_scores.to_csv(outputs["session_scores"], index=False)
        mouse_scores.to_csv(outputs["mouse_scores"], index=False)
        embedding_table.to_csv(outputs["subject_embeddings"], index=False)
        # The fine-tune's row order of the appended embeddings and its extended session
        # context: with the source checkpoint they rebuild the tuned model
        # (extract_heldout_trial_states). A model without session conditioning has no
        # session context map.
        finetune_outputs = Path(result["outputs_dir"])
        for key in MAP_FILES:
            if (finetune_outputs / MAP_FILES[key]).exists():
                outputs[key] = output_dir / MAP_FILES[key]
                shutil.copyfile(finetune_outputs / MAP_FILES[key], outputs[key])
            else:
                # A reused --output-dir must not keep an earlier run's map.
                (output_dir / MAP_FILES[key]).unlink(missing_ok=True)
        # The roles input too, byte for byte, so the artifacts alone rebuild the held-out data.
        outputs["roles"] = output_dir / roles_copy_name(roles_path)
        if roles_path.resolve() != outputs["roles"].resolve():
            shutil.copyfile(roles_path, outputs["roles"])
        manifest["finetune"]["output_dir"] = result["output_dir"]
        manifest["outputs"] = {key: str(path) for key, path in outputs.items()}
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str))

        if wandb_run is not None:
            import wandb

            wandb_run.log({"rescore/mouse_scores": wandb.Table(dataframe=mouse_scores)})
            artifact = wandb.Artifact(f"heldout-rescore-{wandb_run.id}", type="heldout-rescore")
            for path in [*outputs.values(), manifest_path]:
                artifact.add_file(str(path))
            wandb_run.log_artifact(artifact)
    finally:
        if wandb_run is not None:
            wandb_run.finish()
    logger.info("Held-out re-score done: %s", output_dir)
    return manifest


if __name__ == "__main__":
    main()
