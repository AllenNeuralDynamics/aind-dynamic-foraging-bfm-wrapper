"""Tests for ``data.choice_coding`` (wrapper#135): scalar vs one-hot previous choice.

Pure pandas/numpy plus the vendored dataset builder; no database or network.
"""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import pandas as pd

    import data_loaders.disrnn_dataset as dl
    from data_loaders.mice import (
        BASE_DISRNN_FEATURES,
        ONEHOT_CHOICE_FEATURES,
        MiceDatasetLoaderFromFile,
        apply_choice_coding,
        resolve_choice_coding,
    )

    DEPS = True
    IMPORT_ERR = None
except ModuleNotFoundError as exc:  # pragma: no cover
    DEPS = False
    IMPORT_ERR = exc

ONEHOT_LABELS = ["prev left", "prev right", "prev ignore", "prev reward"]


def _frame():
    """Two sessions with every choice (0 = left, 1 = right, 2 = ignore); s1 is shorter."""
    rows = []
    for ses, responses in (("s0", [0, 1, 2, 2, 1, 0]), ("s1", [2, 1, 0])):
        for i, response in enumerate(responses):
            rows.append({
                "ses_idx": ses, "trial": i, "animal_response": response,
                "earned_reward": response != 2 and i % 2 == 0,
            })
    return pd.DataFrame(rows)


def _build(df, features):
    return dl.create_disrnn_dataset(
        df, ignore_policy="include", features=features, batch_size=None, batch_mode="single"
    ).get_all()


@unittest.skipUnless(DEPS, f"deps unavailable: {IMPORT_ERR}")
class TestResolveChoiceCoding(unittest.TestCase):
    def test_none_means_scalar(self):
        self.assertEqual(resolve_choice_coding(None), "scalar")

    def test_unknown_value_raises(self):
        with self.assertRaises(ValueError):
            resolve_choice_coding("ordinal")


@unittest.skipUnless(DEPS, f"deps unavailable: {IMPORT_ERR}")
class TestApplyChoiceCoding(unittest.TestCase):
    def test_scalar_returns_inputs_unchanged(self):
        df, features = _frame(), {"animal_response": "prev choice"}
        for coding in (None, "scalar"):
            out_df, out_features = apply_choice_coding(
                df, features=features, choice_coding=coding, ignore_policy="include"
            )
            self.assertIs(out_df, df)
            self.assertIs(out_features, features)

    def test_onehot_refused_for_two_way(self):
        with self.assertRaisesRegex(ValueError, "ignore_policy='include'"):
            apply_choice_coding(
                _frame(), features=None, choice_coding="onehot", ignore_policy="exclude"
            )

    def test_onehot_needs_an_animal_response_input(self):
        with self.assertRaisesRegex(ValueError, "animal_response"):
            apply_choice_coding(
                _frame(), features={"rewarded": "prev reward"},
                choice_coding="onehot", ignore_policy="include",
            )

    def test_onehot_replaces_choice_in_place(self):
        # Default features, and a widened (timing) map: one-hot sits where the choice was.
        _, features = apply_choice_coding(
            _frame(), features=None, choice_coding="onehot", ignore_policy="include"
        )
        self.assertEqual(list(features.values()), ONEHOT_LABELS)
        timing = {**BASE_DISRNN_FEATURES, "log_reaction_time": "prev log RT"}
        _, features = apply_choice_coding(
            _frame(), features=timing, choice_coding="onehot", ignore_policy="include"
        )
        self.assertEqual(list(features.values()), ONEHOT_LABELS + ["prev log RT"])

    def test_onehot_accepts_an_already_coded_map(self):
        # A loader keeps the widened map; a second load or a held-out rebuild reuses it.
        _, first = apply_choice_coding(
            _frame(), features=None, choice_coding="onehot", ignore_policy="include"
        )
        out, second = apply_choice_coding(
            _frame(), features=first, choice_coding="onehot", ignore_policy="include"
        )
        self.assertEqual(second, first)
        self.assertIn("choice_ignore", out.columns)

    def test_onehot_columns_match_response(self):
        df = _frame()
        out, _ = apply_choice_coding(
            df, features=None, choice_coding="onehot", ignore_policy="include"
        )
        flags = out[list(ONEHOT_CHOICE_FEATURES)].to_numpy()
        self.assertTrue(np.all(flags.sum(axis=1) == 1))
        np.testing.assert_array_equal(flags.argmax(axis=1), df["animal_response"].to_numpy())
        self.assertNotIn("choice_left", df.columns)  # the caller's frame is not modified


@unittest.skipUnless(DEPS, f"deps unavailable: {IMPORT_ERR}")
class TestOnehotInputTensor(unittest.TestCase):
    def test_scalar_tensor_is_unchanged(self):
        df = _frame()
        baseline = _build(df, None)
        out_df, features = apply_choice_coding(
            df, features=None, choice_coding="scalar", ignore_policy="include"
        )
        coded = _build(out_df, features)
        np.testing.assert_array_equal(coded["xs"], baseline["xs"])
        np.testing.assert_array_equal(coded["ys"], baseline["ys"])

    def test_onehot_tensor(self):
        df = _frame()
        scalar = _build(df, dict(BASE_DISRNN_FEATURES))
        out_df, features = apply_choice_coding(
            df, features=None, choice_coding="onehot", ignore_policy="include"
        )
        onehot = _build(out_df, features)
        xs, sxs = onehot["xs"], scalar["xs"]
        self.assertEqual(xs.shape[-1], 4)
        np.testing.assert_array_equal(onehot["ys"], scalar["ys"])  # targets unchanged
        real = sxs[..., 0] >= 0  # rows with a previous trial
        np.testing.assert_array_equal(xs[real][:, :3].sum(axis=1), 1)
        np.testing.assert_array_equal(xs[real][:, :3].argmax(axis=1), sxs[real][:, 0])
        np.testing.assert_array_equal(xs[real][:, 3], sxs[real][:, 1])  # reward
        # First trial and padding: -1 on every channel, as in the scalar input.
        self.assertTrue(np.all(xs[~real] == -1))
        self.assertTrue(np.all(xs[0] == -1))
        self.assertTrue(np.all(xs[3:, 1] == -1))  # s1 has 3 trials


@unittest.skipUnless(DEPS, f"deps unavailable: {IMPORT_ERR}")
class TestLoaderAndHeldoutPaths(unittest.TestCase):
    def test_loader_reads_choice_coding_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trials.parquet"
            _frame().to_parquet(path)
            loader = MiceDatasetLoaderFromFile(
                file_path=path, ignore_policy="include", eval_every_n=2,
                batch_size=None, batch_mode="single", choice_coding="onehot",
            )
            bundle = loader.load()
            again = loader.load()  # the loader now holds the widened map
        self.assertEqual(list(again.train_set.x_names), ONEHOT_LABELS)
        self.assertEqual(list(bundle.train_set.x_names), ONEHOT_LABELS)
        self.assertEqual(bundle.train_set.get_all()["xs"].shape[-1], 4)
        self.assertEqual(bundle.metadata["choice_coding"], "onehot")

    def test_heldout_bundle_gets_the_same_coding(self):
        from post_training_analysis.heldout_finetuning import _apply_heldout_choice_coding

        cfg = {"ignore_policy": "include", "features": None, "choice_coding": "onehot"}
        df, out_cfg = _apply_heldout_choice_coding(_frame(), source_data_cfg=cfg)
        self.assertEqual(list(out_cfg["features"].values()), ONEHOT_LABELS)
        self.assertIn("choice_ignore", df.columns)
        scalar_cfg = {"ignore_policy": "include", "features": None}
        df, out_cfg = _apply_heldout_choice_coding(_frame(), source_data_cfg=scalar_cfg)
        self.assertIs(out_cfg, scalar_cfg)

    def test_heldout_eval_config_carries_choice_coding(self):
        from evaluation.heldout_eval_config import HeldoutEvalConfig

        cfg = HeldoutEvalConfig.from_data_cfg({"choice_coding": "onehot"})
        self.assertEqual(cfg.choice_coding, "onehot")
        self.assertEqual(HeldoutEvalConfig.from_data_cfg({}).choice_coding, "scalar")


@unittest.skipUnless(DEPS, f"deps unavailable: {IMPORT_ERR}")
class TestToolsRefuseAnUnknownCoding(unittest.TestCase):
    def test_rollout_refuses_an_unknown_coding(self):
        from post_training_analysis import generative_analysis as ga

        run = types.SimpleNamespace(run_config={"data": {"choice_coding": "ordinal"}})
        with mock.patch.object(ga, "_coerce_resolved_run", return_value=run), \
                mock.patch.object(ga, "_validate_multisubject_analysis_split"):
            with self.assertRaisesRegex(NotImplementedError, "choice_coding"):
                ga.simulate_model_sessions(run, animal_sessions=None)

    def test_rollout_refuses_timing_inputs(self):
        from post_training_analysis import generative_analysis as ga

        run = types.SimpleNamespace(run_config={"data": {"choice_coding": "onehot",
                                                         "timing_features": {"enabled": True}}})
        with mock.patch.object(ga, "_coerce_resolved_run", return_value=run), \
                mock.patch.object(ga, "_validate_multisubject_analysis_split"):
            with self.assertRaisesRegex(NotImplementedError, "timing_features"):
                ga.simulate_model_sessions(run, animal_sessions=None)

    def test_counterfactual_refuses_an_unknown_coding(self):
        from post_training_analysis import gru_counterfactual as gc

        bundle = types.SimpleNamespace(metadata={"choice_coding": "ordinal"})
        with mock.patch.object(gc.lc, "_resolve_likelihood_run"), \
                mock.patch.object(gc.lc, "_load_training_bundle_for_run",
                                  return_value=(None, bundle)), \
                mock.patch.object(gc.lc, "_build_training_split_payloads",
                                  return_value={"eval": {}}):
            with self.assertRaisesRegex(NotImplementedError, "choice_coding"):
                gc.load_gru_split("/nonexistent/run")


if __name__ == "__main__":
    unittest.main()
