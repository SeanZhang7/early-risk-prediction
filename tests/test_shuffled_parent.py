"""Synthetic integration checks for shuffled_parent. The sequence trainer is always replaced."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))

import cv_all
import cv_splits
import experiment as ex
import features_history as fh
import parent_features as pf
import post_features as post
import shuffled_parent as sp
from feature_cols import FEATURE_COLS_V3, LSM_BASE_FEATURES, OWN_LIWC_COLS, PHQ_COLS
from paths import Paths, SPLITS


def make_inputs(P):
    """Deliberately overlap row IDs between splits and scramble the LIWC and feature caches."""
    P.make_dirs()
    for split, start in zip(SPLITS, (0, 20)):
        rows = []
        for u in range(start, start + 20):
            for t in range(5):
                known = t in (1, 3, 4)
                rows.append(dict(user_id=f"fixture_{u:02}", Depression=u % 2, type="comment" if t else "submission",
                                 created_utc=f"2020-03-0{t + 1}", comment_id=f"c{u}_{t}" if t else None,
                                 submission_id=f"s{u}", parent_id=f"p{u}_{t}" if known else None,
                                 parent=f"mock parent {u} {t}" if known else None))
        d = pd.DataFrame(rows)
        d["row_id"] = np.arange(len(d))
        d["re_fold"] = -1
        d.to_csv(P.split_csv(split), index=False)
        d["has_parent"] = post.has_parent(d)
        liwc = []
        for i, side in enumerate(("body", "parent")):
            counts = d[["row_id", "user_id"]].copy()
            counts["num_tokens"] = d.row_id % 3 + 10
            for c in post._ALL_LIWC:
                counts[c] = (d.row_id * (1 + i) + start) % 7
            liwc.append(counts)
            counts.sample(frac=1, random_state=2 + i).to_pickle(P.liwc(split, side))
        for c in PHQ_COLS + OWN_LIWC_COLS + ["log_tokens", "sim", "re", "loss_dep0", "loss_dep1"]:
            d[c] = d.row_id / len(d)
        for calculate in (post.compute_lsm, post.compute_lsmx):
            d = d.merge(calculate(*liwc), on="row_id")
        original = fh.build_features(d)[post.ID_COLS + FEATURE_COLS_V3]
        original.sample(frac=1, random_state=4).to_pickle(P.features(split))


def fake_fit(frame, cols, tr, te, seed, device, cfg):
    """Supply deterministic fake held-out predictions, exercising only the orchestration."""
    assert set(tr).isdisjoint(te) and device == "cpu"
    assert set(cols).isdisjoint({"sim", "re", "parent", "Depression"})
    labels = frame.groupby("user_id").Depression.first().loc[te].to_numpy()
    return dict(users=te, labels=labels, probs=[np.full(5, .35 + y * .4) for y in labels], th=.6, k=3)


class ParentPipelineTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.P = Paths(root.name)

    def test_identity_and_recomputed_histories(self):
        make_inputs(self.P)
        inputs = pf.load_inputs(self.P, pf.CONFIGS)
        baseline = pf.check_identity(inputs)
        rows = inputs.posts
        labels = rows.groupby("user_id").Depression.first()
        tr, te = cv_splits.outer_splits(labels, 1)[0]
        seed = cv_all.outer_seed(0, 0)
        cfg = ex.Config()
        pools = pf.partitions(rows, labels, tr, te, seed, cfg)
        self.assertEqual(set(pools[rows.user_id.isin(te)]), {cfg.n_folds})
        for j, (fit, held) in enumerate(cv_all.inner_splits(labels.loc[tr].to_numpy(), seed, cfg)):
            self.assertEqual(set(rows.loc[pools == j, "user_id"]), set(tr[held]))
            self.assertNotIn(j, pools[rows.user_id.isin(tr[fit])])
        donors, _ = sp.parent_permutation(rows, inputs.parent.num_tokens, pools, mode="random", seed=3)
        changed = pf.rebuild(inputs, donors)
        np.testing.assert_array_equal(pools[donors], pools)
        for col in ["user_id", "Depression", "has_parent", "post_index", "is_comment", "phq_score", "liwc_SAD"]:
            pd.testing.assert_series_equal(changed[col], baseline[col])
        for c in ["LSM_mean", "lsmr_LSM_mean", "dlsm_LSM_mean"]:
            self.assertTrue((changed[c] != baseline[c]).any())
            self.assertTrue((changed.loc[~rows.has_parent, c] == 0).all())
            for _, g in changed.groupby("user_id"):
                valid = g.loc[g.has_parent == 1, c]
                expected = valid.expanding().mean().reindex(g.index).ffill().fillna(0)
                np.testing.assert_allclose(g[c + "_cummean"], expected)
        a, b = inputs.body.iloc[1], inputs.parent.iloc[donors[1]]
        score = 1 - abs(a.I - b.I) / (a.I + b.I + 1e-6)
        self.assertAlmostEqual(changed.first_person_singular.iloc[1], score)
        self.assertAlmostEqual(changed.LSM_mean_delta.iloc[3], changed.LSM_mean.iloc[3] - changed.LSM_mean.iloc[1])
        inputs.original.loc[1, LSM_BASE_FEATURES[0]] = -1
        with self.assertRaisesRegex(ValueError, "identity"):
            pf.check_identity(inputs)

    def test_mixed_cache_rejected(self):
        make_inputs(self.P)
        path = self.P.liwc("train", "parent")
        bad = pd.read_pickle(path)
        bad.loc[bad.index[0], "user_id"] = "misaligned"
        bad.to_pickle(path)
        with self.assertRaisesRegex(ValueError, "alignment"):
            pf.load_inputs(self.P, ["only_LSM"])

    def test_audit_without_model_or_result_writes(self):
        make_inputs(self.P)
        args = sp.parse_args(["audit", "--shard", "0", "15", "--configs", "only_LSMX_no_par"])
        with patch.object(cv_all, "run_outer", side_effect=AssertionError), redirect_stdout(io.StringIO()) as output:
            sp.prepare_folds(self.P, args)
        rows = [json.loads(s) for s in output.getvalue().splitlines()]
        self.assertEqual([row["mode"] for row in rows], list(sp.MODES))
        self.assertFalse((self.P.models_dir / "shuffled_parent").exists())
        self.assertFalse((self.P.work / "shuffled_parent").exists())

    def test_topic_labels_cluster_only_usable_parent_texts_in_each_pool(self):
        texts = [f"music guitar track{i}" for i in range(44)] + ["the and", "music guitar track0", None]
        rows = pd.DataFrame({"parent": texts + texts, "has_parent": [True] * 46 + [False] + [True] * 46 + [False]})
        with patch.object(pf, "MiniBatchKMeans") as clustering:
            clustering.return_value.fit_predict.side_effect = lambda X: np.arange(X.shape[0]) % 2
            topics = pf.topic_groups(rows, np.repeat([0, 1], len(texts)), seed=0)
        self.assertEqual(clustering.call_count, 2)
        self.assertEqual(topics[0], topics[45])
        self.assertEqual(topics[44], 0)
        self.assertEqual(topics[46], -1)
        np.testing.assert_array_equal(topics[:47], topics[47:])

    def test_dry_run_and_invalid_configs(self):
        with patch.object(sp, "prepare_folds", side_effect=AssertionError), patch.object(
                sp, "summarize", side_effect=AssertionError):
            with redirect_stdout(io.StringIO()) as preview:
                sp.main([])
                sp.main(["train", "--dry-run"])
                sp.main(["audit", "--dry-run"])
                sp.main(["summarize", "--dry-run"])
        self.assertIn("600 sequence fits", preview.getvalue())
        self.assertIn("without fitting sequence models", preview.getvalue())
        for name in ["only_SIM", "lean2", "all_v3"]:
            with self.assertRaises(ValueError):
                pf.model_columns([name])

    def test_undefined_delay_comparison_stays_undefined_after_holm(self):
        p = sp.cs.holm([0.01, np.nan, 0.1])
        np.testing.assert_allclose(p, [0.03, np.nan, 0.2])

    def test_sharded_mocked_fits_and_paired_summary(self):
        make_inputs(self.P)
        options = ["--configs", "only_LSM", "--repeats", "1", "--device", "cpu", "--boot", "5"]
        args = sp.parse_args(["summarize", *options])
        with patch.object(cv_all, "run_outer", side_effect=fake_fit) as fit, redirect_stdout(io.StringIO()):
            shard = sp.parse_args(["train", *options, "--shard", "0", "2"])
            sp.prepare_folds(self.P, shard)
            self.assertEqual(fit.call_count, 3 * len(sp.MODES))
            with self.assertRaises(FileNotFoundError):
                sp.summarize(self.P, args)
            self.assertFalse((self.P.work / "shuffled_parent").exists())
            sp.prepare_folds(self.P, sp.parse_args(["train", *options]))
            self.assertEqual(fit.call_count, 5 * len(sp.MODES))  # completed folds reused
            for t in range(0, fit.call_count, len(sp.MODES)):
                calls = fit.call_args_list[t:t + len(sp.MODES)]
                self.assertEqual(len({c.args[4] for c in calls}), 1)
                for c in calls:
                    np.testing.assert_array_equal(c.args[3], calls[0].args[3])
            sp.summarize(self.P, args)
        target = self.P.work / "shuffled_parent" / "seed_2026"
        self.assertFalse((self.P.models_dir / "cv_all").exists())
        self.assertEqual(json.loads((target / "metadata.json").read_text())["n_users"], 40)
        for path in target.iterdir():
            self.assertNotIn("fixture_", path.read_text())
            self.assertNotIn("mock parent", path.read_text())
        pairs = pd.read_csv(target / "pairs.csv")
        self.assertEqual(len(pairs), len(sp.MODES) - 1)
        self.assertTrue((pairs.A == "only_LSM/real").all())
        self.assertTrue((pairs.d_pr == 0).all() and (pairs.p_pr_holm == 1).all())
        diag = pd.read_csv(target / "diagnostics.csv")
        self.assertTrue((diag.loc[diag["mode"] != "real", "n_same_parent_id"] == 0).all())


if __name__ == "__main__":
    unittest.main()
