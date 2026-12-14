"""The ``log_session_number`` session clock (wrapper #138).

Feature values, validation, the network's table lookup, the numpy replica, the loader's
bundle metadata, and the disRNN refusal. The held-out path is in test_heldout_finetuning.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import haiku as hk  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_loaders import mice as mice_loader  # noqa: E402
from model_trainers.disrnn_trainer import DisrnnTrainer  # noqa: E402
from models.gru_network import make_gru_network  # noqa: E402
from models.session_conditioning import (  # noqa: E402
    build_session_feat,
    pad_session_number_table,
    resolve_session_conditioning_config,
)
from utils.multisubject import compute_session_conditioned_context_dataframe  # noqa: E402

SESSION_MAX = (4, 2)
# k per session: subject 0 has two sessions on one day (3, 3); subject 1 has a large k.
SESSION_NUMBERS = ((1, 3, 3, 7), (2, 40))
ALL_SUBJECTS = np.array([0, 0, 0, 0, 1, 1])
ALL_SESSIONS = np.array([1, 2, 3, 4, 1, 2])


def _expected_feature(k) -> np.ndarray:
    return np.log1p(np.asarray(k, dtype=float)) / np.log(101.0)


def _resolve(encoding: str, table, **overrides):
    kwargs = dict(
        multisubject=True,
        session_encoding_type=encoding,
        session_integration_type="direct",
        session_fourier_k=4,
        session_delta_n_layers=2,
        session_delta_hidden_size=8,
        session_max_index_by_subject_index=SESSION_MAX,
        max_n_subjects=2,
        context="test",
        session_number_by_subject_index=table,
    )
    kwargs.update(overrides)
    return resolve_session_conditioning_config(**kwargs)


def _feature(encoding: str, subjects, sessions, table=SESSION_NUMBERS):
    session_feat, valid = build_session_feat(
        subject_idx=jnp.asarray(subjects, dtype=jnp.int32),
        session_idx=jnp.asarray(sessions, dtype=jnp.int32),
        session_max_index_by_subject=jnp.asarray(SESSION_MAX, dtype=jnp.int32),
        encoding_type=encoding,
        fourier_k=4,
        session_number_by_subject=jnp.asarray(pad_session_number_table(table)),
    )
    return np.asarray(session_feat), np.asarray(valid)


def _context_model(encoding: str, table):
    make_network = make_gru_network(
        hidden_size=4,
        output_size=2,
        multisubject=True,
        max_n_subjects=2,
        subject_embedding_size=3,
        subject_embedding_init="small_random",
        session_encoding_type=encoding,
        session_delta_n_layers=2,
        session_delta_hidden_size=8,
        session_max_index_by_subject_index=SESSION_MAX,
        session_number_by_subject_index=table,
    )

    def forward(subjects, sessions):
        return make_network().compute_subject_context(subject_ids=subjects, session_ids=sessions)

    return hk.transform(forward)


def _perturbed_params(model):
    params = model.init(jax.random.PRNGKey(0), jnp.asarray(ALL_SUBJECTS), jnp.asarray(ALL_SESSIONS))
    # session_delta_out starts at zero, so at init the clock has no effect: perturb everything.
    return jax.tree_util.tree_map(
        lambda p: p + 0.5 * jax.random.normal(jax.random.PRNGKey(1), p.shape), params
    )


class TestSessionNumberFeature(unittest.TestCase):
    def test_feature_is_log1p_k_over_log_101(self):
        session_feat, valid = _feature("log_session_number", ALL_SUBJECTS, ALL_SESSIONS)
        np.testing.assert_allclose(
            session_feat[:, 0], _expected_feature([1, 3, 3, 7, 2, 40]), rtol=1e-6
        )
        self.assertEqual(session_feat[1, 0], session_feat[2, 0])  # same day, same k
        self.assertTrue(valid.all())

    def test_padding_and_invalid_sessions_are_masked(self):
        # padded row, session 0, session -1, and a padded table cell (k = 0)
        session_feat, valid = _feature("log_session_number", [-1, 0, 0, 1], [-1, 0, -1, 3])
        self.assertTrue(np.all(np.isfinite(session_feat)))
        np.testing.assert_array_equal(session_feat[:, 0], 0.0)
        self.assertFalse(valid.any())

    def test_scalar_feature_is_still_the_phase(self):
        session_feat, valid = _feature("scalar", ALL_SUBJECTS, ALL_SESSIONS)
        np.testing.assert_allclose(
            session_feat[:, 0], [0.25, 0.5, 0.75, 1.0, 0.5, 1.0], rtol=1e-6
        )
        self.assertTrue(valid.all())


class TestSessionNumberResolution(unittest.TestCase):
    def test_log_session_number_returns_the_table(self):
        cfg = _resolve("log_session_number", [list(row) for row in SESSION_NUMBERS])
        self.assertEqual(cfg["session_encoding_type"], "log_session_number")
        self.assertEqual(cfg["session_number_by_subject_index"], SESSION_NUMBERS)

    def test_log_session_number_requires_the_table(self):
        with self.assertRaisesRegex(ValueError, "requires session_number_by_subject_index"):
            _resolve("log_session_number", None)

    def test_log_session_number_rejects_k_below_one(self):
        with self.assertRaisesRegex(ValueError, ">= 1"):
            _resolve("log_session_number", ((0, 3, 3, 7), (2, 40)))

    def test_log_session_number_rejects_rows_that_do_not_match_the_sessions(self):
        with self.assertRaisesRegex(ValueError, "one session number per session"):
            _resolve("log_session_number", ((1, 3, 3), (2, 40)))
        with self.assertRaisesRegex(ValueError, "must have length 2"):
            _resolve("log_session_number", ((1, 3, 3, 7),))

    def test_other_encodings_ignore_the_table(self):
        bad_table = ((0,), ())  # would fail log_session_number validation
        for encoding in ("none", "scalar", "fourier"):
            with self.subTest(encoding=encoding):
                with_table = _resolve(encoding, bad_table)
                without_table = _resolve(encoding, None)
                self.assertEqual(with_table, without_table)
                self.assertEqual(with_table["session_number_by_subject_index"], ())


class TestSessionNumberNetwork(unittest.TestCase):
    def test_network_matches_the_numpy_replica(self):
        model = _context_model("log_session_number", SESSION_NUMBERS)
        params = _perturbed_params(model)
        network_context = np.asarray(
            model.apply(params, None, jnp.asarray(ALL_SUBJECTS), jnp.asarray(ALL_SESSIONS))
        )
        session_context = {
            "indexing": "1_based",
            "per_subject": [
                {
                    "subject_id": f"m{subject}",
                    "subject_index": subject,
                    "ordered_session_ids": [f"m{subject}__s{i}" for i in range(1, n + 1)],
                }
                for subject, n in enumerate(SESSION_MAX)
            ],
        }
        replica = compute_session_conditioned_context_dataframe(
            jax.tree_util.tree_map(np.asarray, params),
            session_context=session_context,
            session_encoding_type="log_session_number",
            session_integration_type="direct",
            session_fourier_k=4,
            session_delta_n_layers=2,
            session_delta_hidden_size=8,
            session_max_index_by_subject_index=SESSION_MAX,
            selected_subject_indices=[0, 1],
            session_number_by_subject_index=SESSION_NUMBERS,
        )
        replica_context = replica[["embedding_1", "embedding_2", "embedding_3"]].to_numpy()
        np.testing.assert_allclose(replica_context, network_context, rtol=1e-5, atol=1e-6)

    def test_network_reads_k_from_the_table(self):
        params = _perturbed_params(_context_model("log_session_number", SESSION_NUMBERS))
        subjects, sessions = jnp.asarray(ALL_SUBJECTS), jnp.asarray(ALL_SESSIONS)
        context = np.asarray(
            _context_model("log_session_number", SESSION_NUMBERS).apply(
                params, None, subjects, sessions
            )
        )
        np.testing.assert_allclose(context[1], context[2])  # same day, same k
        self.assertFalse(np.allclose(context[0], context[1]))

        changed = ((1, 3, 3, 50), (2, 40))  # only subject 0's 4th session moves
        changed_context = np.asarray(
            _context_model("log_session_number", changed).apply(params, None, subjects, sessions)
        )
        moved = np.zeros(len(ALL_SUBJECTS), dtype=bool)
        moved[3] = True
        np.testing.assert_allclose(changed_context[~moved], context[~moved])
        self.assertFalse(np.allclose(changed_context[3], context[3]))

    def test_scalar_network_is_unchanged_by_the_table(self):
        with_table = _context_model("scalar", SESSION_NUMBERS)
        without_table = _context_model("scalar", None)
        subjects, sessions = jnp.asarray(ALL_SUBJECTS), jnp.asarray(ALL_SESSIONS)
        params_with = with_table.init(jax.random.PRNGKey(0), subjects, sessions)
        params_without = without_table.init(jax.random.PRNGKey(0), subjects, sessions)
        self.assertEqual(
            jax.tree_util.tree_structure(params_with),
            jax.tree_util.tree_structure(params_without),
        )
        for a, b in zip(jax.tree_util.tree_leaves(params_with), jax.tree_util.tree_leaves(params_without)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        params = _perturbed_params(without_table)
        np.testing.assert_array_equal(
            np.asarray(with_table.apply(params, None, subjects, sessions)),
            np.asarray(without_table.apply(params, None, subjects, sessions)),
        )

    def test_log_session_number_has_the_same_params_as_scalar(self):
        subjects, sessions = jnp.asarray(ALL_SUBJECTS), jnp.asarray(ALL_SESSIONS)
        log_params = _context_model("log_session_number", SESSION_NUMBERS).init(
            jax.random.PRNGKey(0), subjects, sessions
        )
        scalar_params = _context_model("scalar", None).init(jax.random.PRNGKey(0), subjects, sessions)
        self.assertEqual(
            jax.tree_util.tree_map(np.shape, log_params),
            jax.tree_util.tree_map(np.shape, scalar_params),
        )


def _trial_frame(session_numbers: dict[str, list[int]] | None) -> pd.DataFrame:
    rows = []
    for subject_id in ("m1", "m2"):
        for session in range(4):
            for trial in range(5):
                row = {
                    "subject_id": subject_id,
                    "ses_idx": f"{subject_id}_2024-01-0{session + 1}_1",
                    "trial": trial,
                    "animal_response": trial % 2,
                    "earned_reward": (trial + session) % 2,
                }
                if session_numbers is not None:
                    row[mice_loader.SESSION_NUMBER_COL] = session_numbers[subject_id][session]
                rows.append(row)
    return pd.DataFrame(rows)


def _bundle(df: pd.DataFrame):
    return mice_loader._build_multisubject_bundle(
        df=df,
        resolved_subject_ids=["m1", "m2"],
        ignore_policy="exclude",
        features=None,
        eval_every_n=2,
        batch_size=None,
        batch_mode="single",
        metadata={},
    )


class TestSessionNumberBundle(unittest.TestCase):
    def test_bundle_carries_k_in_session_context_and_metadata(self):
        k = {"m1": [3, 3, 4, 9], "m2": [1, 2, 5, 6]}
        bundle = _bundle(_trial_frame(k))
        rows = {row["subject_id"]: row for row in bundle.metadata["session_context"]["per_subject"]}
        self.assertEqual(rows["m1"]["ordered_session_numbers"], k["m1"])
        self.assertEqual(rows["m2"]["ordered_session_numbers"], k["m2"])
        index = bundle.metadata["subject_id_to_index"]
        table = bundle.metadata["session_number_by_subject_index"]
        self.assertEqual(table[index["m1"]], k["m1"])
        self.assertEqual(table[index["m2"]], k["m2"])
        self.assertNotIn(mice_loader.SESSION_NUMBER_COL, bundle.raw.columns)
        cfg = _resolve(
            "log_session_number",
            table,
            session_max_index_by_subject_index=bundle.metadata["session_max_index_by_subject_index"],
        )
        self.assertEqual(cfg["session_number_by_subject_index"][index["m1"]], (3, 3, 4, 9))

    def test_bundle_without_k_has_no_table(self):
        bundle = _bundle(_trial_frame(None))
        self.assertNotIn("session_number_by_subject_index", bundle.metadata)
        for row in bundle.metadata["session_context"]["per_subject"]:
            self.assertNotIn("ordered_session_numbers", row)
        with self.assertRaisesRegex(ValueError, "requires session_number_by_subject_index"):
            _resolve(
                "log_session_number",
                bundle.metadata.get("session_number_by_subject_index"),
                session_max_index_by_subject_index=bundle.metadata[
                    "session_max_index_by_subject_index"
                ],
            )

    def test_snapshot_loader_requests_k_only_for_multisubject(self):
        k = {"m1": [3, 3, 4, 9], "m2": [1, 2, 5, 6]}
        requested = {}

        def _fake_load(*, cols_to_retain=None, **_kwargs):
            requested["cols"] = cols_to_retain
            df = _trial_frame(k)
            if mice_loader.SESSION_NUMBER_COL not in (cols_to_retain or []):
                df = df.drop(columns=mice_loader.SESSION_NUMBER_COL)
            return df, ["m1", "m2"]

        for multisubject in (False, True):
            with self.subTest(multisubject=multisubject), mock.patch(
                "utils.load_mice_database.load_mice_from_database", side_effect=_fake_load
            ):
                bundle = mice_loader.MiceSnapshotDatasetLoader(
                    subject_ids=["m1", "m2"],
                    multisubject=multisubject,
                    batch_mode="single",
                ).load()
                self.assertEqual(
                    mice_loader.SESSION_NUMBER_COL in requested["cols"], multisubject
                )
                self.assertNotIn(mice_loader.SESSION_NUMBER_COL, bundle.raw.columns)
                self.assertEqual(
                    "session_number_by_subject_index" in bundle.metadata, multisubject
                )


class TestSessionNumberDisrnn(unittest.TestCase):
    def test_disrnn_refuses_log_session_number(self):
        with tempfile.TemporaryDirectory() as output_dir:
            with self.assertRaisesRegex(ValueError, "not supported for disRNN"):
                DisrnnTrainer(
                    architecture={"session_encoding_type": "log_session_number"},
                    penalties={},
                    training={},
                    output_dir=output_dir,
                )


if __name__ == "__main__":
    unittest.main()
