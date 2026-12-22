"""Extend-later restore (wrapper #144): run_hpc must seed a run from restore_from_run_id.

422bb4a dropped the only call of ``maybe_restore_checkpoint_from_wandb`` from ``run_hpc.main``, so
``restore_from_run_id`` was silently ignored and "extended" runs trained from step 0. The first test
fails if the call goes missing again; the others pin what the helper does with and without a local
checkpoint.
"""

from __future__ import annotations

import ast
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


class TestRunHpcCallsRestore(unittest.TestCase):
    def test_main_calls_the_restore_before_training(self):
        tree = ast.parse((CODE / "run_hpc.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = [n for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        restore = [c for c in calls if c.func.id == "maybe_restore_checkpoint_from_wandb"]
        train = [c for c in calls if c.func.id == "run_training"]
        self.assertEqual(len(restore), 1, "run_hpc.main must call maybe_restore_checkpoint_from_wandb once")
        self.assertEqual([a.id for a in restore[0].args], ["hydra_config", "run_output_base"])
        self.assertTrue(train and restore[0].lineno < train[0].lineno, "the restore must run before training")


@unittest.skipUnless(DEPS, f"run helper dependencies unavailable: {IMPORT_ERROR}")
class TestRestoreHelper(unittest.TestCase):
    def _cfg(self):
        return OmegaConf.create({
            "wandb": {"entity": "NeuralDynamics", "project": "proj"},
            "model": {"type": "gru", "training": {"restore_from_run_id": "src-run"}},
        })

    def test_seeds_checkpoints_from_the_source_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = mock.Mock()
            artifact.download.side_effect = lambda root: (Path(root) / "checkpoints" / "step_90000").mkdir(parents=True)
            api = mock.Mock()
            api.artifact.return_value = artifact
            with mock.patch.object(run_helpers.wandb, "Api", return_value=api), \
                    mock.patch.object(run_helpers, "get_env", return_value=None):
                run_helpers.maybe_restore_checkpoint_from_wandb(self._cfg(), tmp)
            api.artifact.assert_called_once_with("NeuralDynamics/proj/gru-output-src-run:latest", type="training-output")
            self.assertTrue((Path(tmp) / "outputs" / "checkpoints" / "step_90000").is_dir())

    def test_skips_when_a_local_checkpoint_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "outputs" / "checkpoints" / "step_100000").mkdir(parents=True)
            with mock.patch.object(run_helpers.wandb, "Api") as api, \
                    mock.patch.object(run_helpers, "get_env", return_value=None):
                run_helpers.maybe_restore_checkpoint_from_wandb(self._cfg(), tmp)
            api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
