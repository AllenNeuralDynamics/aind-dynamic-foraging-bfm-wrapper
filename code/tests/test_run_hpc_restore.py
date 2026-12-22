"""Extend-later restore (wrapper #144): run_hpc must seed a run from restore_from_run_id.

422bb4a dropped the only call of ``maybe_restore_checkpoint_from_wandb`` from ``run_hpc.main``, so
``restore_from_run_id`` was silently ignored and "extended" runs trained from step 0. The first test
fails if the call goes missing again or stops covering every run; the others pin what the helper
does: refuse a restore the trainer would never read, seed a loadable checkpoint, and skip only when
the run already has a loadable checkpoint of its own.
"""

from __future__ import annotations

import ast
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]

try:
    from omegaconf import OmegaConf

    from utils import run_helpers

    DEPS = True
    IMPORT_ERROR = None
except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
    DEPS = False
    IMPORT_ERROR = exc


def _write_state(step_dir: Path, step: int, loop_state: dict | None = None, drop: str | None = None) -> None:
    """A train_state.pkl as checkpoint_resume.save_train_state writes it (``drop`` removes a field)."""
    step_dir.mkdir(parents=True, exist_ok=True)
    payload = {"steps_completed": step, "params": {}, "opt_state": {}, "random_key": 0,
               "loop_state": loop_state or {}}
    payload.pop(drop, None)
    with (step_dir / "train_state.pkl").open("wb") as handle:
        pickle.dump(payload, handle)


class TestRunHpcCallsRestore(unittest.TestCase):
    def test_main_calls_the_restore_for_every_run_before_training(self):
        tree = ast.parse((CODE / "run_hpc.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        # A top-level statement of main, so it runs on every path (not inside the resumable branch).
        top = [s for s in main.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
               and isinstance(s.value.func, ast.Name) and s.value.func.id == "maybe_restore_checkpoint_from_wandb"]
        self.assertEqual(len(top), 1, "run_hpc.main must call maybe_restore_checkpoint_from_wandb once, at top level")
        restore = top[0].value
        self.assertEqual([a.id for a in restore.args], ["hydra_config", "run_output_base"])
        train = [n for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "run_training"]
        self.assertEqual(len(train), 1)
        self.assertLess(restore.lineno, train[0].lineno, "the restore must run before training")
        # Training reads the same output base the restore seeded.
        out = next(k.value for k in train[0].keywords if k.arg == "run_output_dir")
        self.assertEqual(ast.unparse(out), "str(run_output_base)")


@unittest.skipUnless(DEPS, f"run helper dependencies unavailable: {IMPORT_ERROR}")
class TestRestoreHelper(unittest.TestCase):
    def _cfg(self, base, output_dir=None, **training):
        return OmegaConf.create({
            "wandb": {"entity": "NeuralDynamics", "project": "proj"},
            "model": {"type": "gru", "output_dir": str(output_dir or Path(base) / "outputs"),
                      "training": {"restore_from_run_id": "src-run", "auto_resume": True,
                                   "checkpoint_every_n_steps": 10000, **training}},
        })

    def _api(self, download):
        artifact = mock.Mock()
        artifact.download.side_effect = download
        api = mock.Mock()
        api.artifact.return_value = artifact
        return api

    def _restore(self, cfg, base, api):
        with mock.patch.object(run_helpers.wandb, "Api", return_value=api), \
                mock.patch.object(run_helpers, "get_env", return_value=None):
            run_helpers.maybe_restore_checkpoint_from_wandb(cfg, base)

    def test_seeds_only_the_checkpoints_from_the_source_artifact(self):
        def download(root):
            _write_state(Path(root) / "checkpoints" / "step_90000", 90000)
            (Path(root) / "output_df.csv").write_text("source predictions")   # must not ride along
        with tempfile.TemporaryDirectory() as tmp:
            api = self._api(download)
            self._restore(self._cfg(tmp), tmp, api)
            api.artifact.assert_called_once_with("NeuralDynamics/proj/gru-output-src-run:latest", type="training-output")
            out = Path(tmp) / "outputs"
            self.assertTrue((out / "checkpoints" / "step_90000" / "train_state.pkl").is_file())
            self.assertFalse((out / "output_df.csv").exists())
            self.assertFalse((out / ".restore_staging").exists())
            self.assertFalse((out / ".restore_in_progress").exists())

    def test_refuses_when_the_run_would_never_resume(self):
        for training in ({"auto_resume": False}, {"checkpoint_every_n_steps": 0}):
            with self.subTest(**training), tempfile.TemporaryDirectory() as tmp:
                api = self._api(lambda root: None)
                with self.assertRaises(ValueError):
                    self._restore(self._cfg(tmp, **training), tmp, api)
                api.artifact.assert_not_called()

    def test_fails_when_the_download_has_no_loadable_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            api = self._api(lambda root: (Path(root) / "checkpoints" / "step_90000").mkdir(parents=True))
            with self.assertRaises(RuntimeError):
                self._restore(self._cfg(tmp), tmp, api)

    def test_a_partial_local_checkpoint_does_not_block_the_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "outputs" / "checkpoints" / "step_100000").mkdir(parents=True)   # no train_state.pkl
            api = self._api(lambda root: _write_state(Path(root) / "checkpoints" / "step_90000", 90000))
            self._restore(self._cfg(tmp), tmp, api)
            api.artifact.assert_called_once()

    def test_skips_when_a_loadable_local_checkpoint_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_state(Path(tmp) / "outputs" / "checkpoints" / "step_100000", 100000)
            api = self._api(lambda root: None)
            self._restore(self._cfg(tmp), tmp, api)
            api.artifact.assert_not_called()


    def test_refuses_when_the_trainer_reads_another_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            api = self._api(lambda root: None)
            with self.assertRaises(ValueError):
                self._restore(self._cfg(tmp, output_dir="/results/outputs"), tmp, api)
            api.artifact.assert_not_called()

    def test_an_interrupted_restore_is_redone_not_taken_for_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "outputs"
            _write_state(out / "checkpoints" / "step_50000", 50000)        # a readable but partial seed
            (out / ".restore_in_progress").write_text("x")
            api = self._api(lambda root: _write_state(Path(root) / "checkpoints" / "step_90000", 90000))
            self._restore(self._cfg(tmp), tmp, api)
            api.artifact.assert_called_once()
            self.assertFalse((out / ".restore_in_progress").exists())
            self.assertFalse((out / "checkpoints" / "step_50000").exists())

    def test_a_relaunch_without_the_restore_id_refuses_a_partial_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "outputs"
            _write_state(out / "checkpoints" / "step_50000", 50000)
            (out / ".restore_in_progress").write_text("x")
            cfg = self._cfg(tmp)
            cfg.model.training.restore_from_run_id = None
            with self.assertRaises(RuntimeError):
                self._restore(cfg, tmp, self._api(lambda root: None))

    def test_a_failed_redownload_keeps_the_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "outputs"
            _write_state(out / "checkpoints" / "step_50000", 50000)
            (out / ".restore_in_progress").write_text("x")
            api = self._api(lambda root: (Path(root) / "checkpoints" / "step_90000").mkdir(parents=True))  # no state
            with self.assertRaises(RuntimeError):
                self._restore(self._cfg(tmp), tmp, api)
            self.assertTrue((out / ".restore_in_progress").exists())

    def test_refuses_a_seed_that_early_stopped_while_early_stopping_is_on(self):
        stopped = {"early_stopping": {"best": 0.6, "stale": 2, "stopped": True}}
        with tempfile.TemporaryDirectory() as tmp:
            api = self._api(lambda root: _write_state(Path(root) / "checkpoints" / "step_90000", 90000, stopped))
            with self.assertRaises(ValueError):
                self._restore(self._cfg(tmp, early_stopping={"enabled": True}), tmp, api)
        with tempfile.TemporaryDirectory() as tmp:   # early stopping off: an extension trains on
            api = self._api(lambda root: _write_state(Path(root) / "checkpoints" / "step_90000", 90000, stopped))
            self._restore(self._cfg(tmp, early_stopping={"enabled": False}), tmp, api)

    def test_reader_skips_a_sidecar_missing_a_field(self):
        from model_trainers.checkpoint_resume import find_latest_resumable_state
        with tempfile.TemporaryDirectory() as tmp:
            _write_state(Path(tmp) / "step_80000", 80000)
            _write_state(Path(tmp) / "step_90000", 90000, drop="opt_state")
            self.assertEqual(find_latest_resumable_state(tmp).steps_completed, 80000)


if __name__ == "__main__":
    unittest.main()
