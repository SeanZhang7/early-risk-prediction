"""Synthetic checks for the isolated PHQ + LSM report."""
import hashlib
import io
import json
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))

import cv_splits
import lsm_cv_summary as lsm
from paths import Paths


BASE = "only_PHQ"
COUNT = "lean_PHQ_plus_LSM"
RATE = "lean_PHQ_plus_LSMX_no_par"


def write_inputs(P):
    """Two posts per user. Vary how many controls outrank all positives."""
    P.work.mkdir(parents=True)
    labels = pd.Series([1] * 10 + [0] * 10, index=[f"toy_{i:02d}" for i in range(20)])
    for split, group in (("train", labels[::2]), ("test", labels[1::2])):
        rows = group.repeat(2).rename_axis("user_id").reset_index(name="Depression")
        rows.to_csv(P.split_csv(split), index=False)
    for i, (_, held) in enumerate(cv_splits.outer_splits(labels, 3)):
        r, k = divmod(i, 5)
        for name, errors in ((BASE, 6), (COUNT, 4 - 2 * r), (RATE, 8)):
            ids = held[::-1] if name == COUNT else held
            y = labels.loc[ids].to_numpy(copy=True)
            peaks = np.where(y, .85, np.where(labels.index.get_indexer(ids) < 10 + errors, .95, .05))
            result = dict(users=ids, labels=y, probs=np.column_stack([peaks, peaks]),
                          th=.5, k=1 if name == COUNT else 2)
            path = cv_splits.result_path(P, name, r, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(result))


class LsmCVSummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.P = Paths(tmp.name)
        self.out = self.P.work / "lsm_cv_ablation"
        self.original = self.P.models_dir / "cv_all"

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            lsm.main(list(args), P=self.P)
        return output.getvalue()

    def test_default_plan_without_inputs_or_writes(self):
        plan = json.loads(self.invoke("--dry-run"))
        self.assertEqual((plan["repeats"], plan["folds"], plan["boot"]), (3, 5, 2000))
        self.assertEqual(plan["output_dir"], str(self.out))
        self.assertEqual(plan["feature_counts"], {BASE: 28, COUNT: 36, RATE: 68})
        self.assertFalse(list(self.P.root.iterdir()))

    def test_two_paired_comparisons_are_isolated(self):
        write_inputs(self.P)
        for name in ("pairs.csv", "summary.csv", "meta.json"):
            (self.original / name).write_text("existing result")
        before = {f: f.read_bytes() for f in self.original.rglob("*") if f.is_file()}
        self.out.mkdir()
        (self.out / "summary.csv").symlink_to(self.original / "summary.csv")
        self.invoke("--boot", "20")
        self.assertEqual(before, {f: f.read_bytes() for f in self.original.rglob("*") if f.is_file()})
        self.assertEqual({f.name for f in self.out.iterdir()}, {"summary.csv", "pairs.csv", "metadata.json"})
        meta = json.loads((self.out / "metadata.json").read_text())
        self.assertEqual((meta["n_users"], meta["n_positive"], meta["boot"]), (20, 10, 20))
        digests = {str(f.relative_to(self.P.root)): hashlib.sha256(raw).hexdigest()
                   for f, raw in before.items() if f.suffix == ".pkl"}
        self.assertEqual(len(digests), 45)
        self.assertEqual(meta["prediction_sha256"], digests)
        summary = pd.read_csv(self.out / "summary.csv").set_index("config")
        pairs = pd.read_csv(self.out / "pairs.csv")
        self.assertCountEqual(summary.index, [BASE, COUNT, RATE])
        self.assertEqual(list(zip(pairs.A, pairs.B)), [(COUNT, BASE), (RATE, BASE)])
        self.assertTrue(summary.repeats.eq(3).all() and pairs.repeats.eq(3).all())
        self.assertEqual(meta["family"], 5)
        self.assertTrue(pairs.family.eq(meta["family"]).all())
        np.testing.assert_allclose(summary.loc[[BASE, COUNT, RATE], "roc"], [.4, .8, .2])
        np.testing.assert_allclose(pairs.d_roc, [.4, -.2])
        np.testing.assert_allclose(pairs.d_median_delay, [-1, 0])
        for metric in meta["metrics"]:
            expected = summary.loc[pairs.A, metric].to_numpy() - summary.loc[BASE, metric]
            np.testing.assert_allclose(pairs[f"d_{metric}"], expected, atol=1e-7)
            p = pairs[f"p_{metric}"].sort_values()
            holm = (p * [2, 1]).cummax().clip(upper=1)
            np.testing.assert_allclose(pairs.loc[p.index, f"p_{metric}_holm"], holm, atol=1e-7)

    def test_reject_redirect_to_original_directory(self):
        self.P.work.mkdir(parents=True)
        self.original.mkdir(parents=True)
        self.out.symlink_to(self.original, target_is_directory=True)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.invoke("--boot", "2")
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(list(self.original.iterdir()))

    def test_missing_baseline_fold_stops_report(self):
        write_inputs(self.P)
        cv_splits.result_path(self.P, BASE, 2, 4).unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke("--boot", "2")
        self.assertFalse(self.out.exists())

    def test_misaligned_held_out_sequences_stop_report(self):
        write_inputs(self.P)
        path = cv_splits.result_path(self.P, RATE, 2, 4)
        result = pickle.loads(path.read_bytes())
        result["probs"] = result["probs"][:, :1]
        path.write_bytes(pickle.dumps(result))
        with self.assertRaisesRegex(ValueError, f"{RATE} r2_k4.pkl.*length"):
            self.invoke("--boot", "2")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
