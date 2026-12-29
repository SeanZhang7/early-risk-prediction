"""Synthetic checks for the five additional paired comparisons. Run with unittest or directly."""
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

import additional_significance as extra
import cv_splits
from paths import Paths

EXPECTED = [
    ("lean_without_RE", "only_PHQ"),
    ("lean_PHQ_plus_LIWC", "only_PHQ"),
    ("lean_without_RE", "lean_PHQ_plus_LIWC"),
    ("ft_logit", "only_PHQ"),
    ("ft_logit", "lean_without_RE"),
]


def write_inputs(P, missing=False, wrong_label=False):
    """Two posts per user. Some controls outrank all positives, varying by model and repeat."""
    P.work.mkdir(parents=True)
    labels = pd.Series([1] * 10 + [0] * 10, index=[f"toy_{i:02d}" for i in range(20)])
    for split, group in (("train", labels[::2]), ("test", labels[1::2])):
        rows = group.repeat(2).rename_axis("user_id").reset_index(name="Depression")
        rows.to_csv(P.split_csv(split), index=False)
    for i, (_, held) in enumerate(cv_splits.outer_splits(labels, 2)):
        r, k = divmod(i, cv_splits.N_SPLITS)
        errors = {"only_PHQ": 10, "lean_PHQ_plus_LIWC": 5, "lean_without_RE": 2 + 2 * r, "ft_logit": 0}
        for name, n_errors in errors.items():
            target = name == "ft_logit" and r == 1 and k == 3
            if target and missing:
                continue
            ids = held[::-1] if name == "ft_logit" else held
            y = labels.loc[ids].to_numpy(copy=True)
            peaks = np.where(y, .85, np.where(labels.index.get_indexer(ids) < 10 + n_errors, .95, .05))
            if target and wrong_label:
                y[0] = 1 - y[0]
            result = dict(users=ids, labels=y, probs=np.column_stack([peaks, peaks]),
                          th=.5, k=1 if name == "ft_logit" else 2)
            path = cv_splits.result_path(P, name, r, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(result))


class AdditionalSignificanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.P = Paths(tmp.name)
        self.out = self.P.work / "additional_significance"

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()):
            extra.main(["--repeats", "2", "--boot", "20", *args], P=self.P)

    def test_dry_run_needs_no_inputs_or_writes(self):
        self.invoke("--dry-run")
        self.assertFalse(list(self.P.root.iterdir()))

    def test_reject_output_inside_original_results(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.invoke("--output-dir", str(self.P.models_dir / "cv_all"))
        self.assertEqual(error.exception.code, 2)

    def test_direction_holm_and_isolated_outputs(self):
        write_inputs(self.P)
        base = self.P.models_dir / "cv_all"
        for name in ("pairs.csv", "summary.csv", "meta.json"):
            (base / name).write_text("existing result")
        before = {f: f.read_bytes() for f in base.rglob("*") if f.is_file()}
        self.invoke()
        self.assertEqual(before, {f: f.read_bytes() for f in base.rglob("*") if f.is_file()})
        meta = json.loads((self.out / "metadata.json").read_text())
        self.assertEqual((meta["n_users"], meta["n_positive"], meta["boot"]), (20, 10, 20))
        self.assertEqual(len(meta["prediction_sha256"]), 4 * 2 * cv_splits.N_SPLITS)
        summary = pd.read_csv(self.out / "summary.csv").set_index("config")
        pairs = pd.read_csv(self.out / "pairs.csv")
        self.assertEqual(list(extra.PAIRS), EXPECTED)
        self.assertCountEqual(zip(pairs.A, pairs.B), EXPECTED)
        self.assertCountEqual(summary.index, {c for pair in EXPECTED for c in pair})
        self.assertTrue((pairs.family == meta["family"]).all())
        self.assertTrue((pairs.repeats == 2).all())
        # 2 and 4 out of 10 controls outrank all positives in the two repeats.
        self.assertAlmostEqual(summary.loc["lean_without_RE", "roc"], .7)
        direct = pairs.set_index(["A", "B"]).loc["ft_logit", "only_PHQ"]
        self.assertAlmostEqual(direct.d_roc, 1)
        self.assertAlmostEqual(direct.d_f1, 1 / 3)
        self.assertAlmostEqual(direct.d_median_delay, -1)
        for metric in ("roc", "pr", "f1", "median_delay"):
            expected = summary.loc[pairs.A, metric].to_numpy() - summary.loc[pairs.B, metric].to_numpy()
            np.testing.assert_allclose(pairs[f"d_{metric}"], expected, atol=1e-7)
            p = pairs[f"p_{metric}"].sort_values()
            holm = (p * np.arange(5, 0, -1)).cummax().clip(upper=1)
            np.testing.assert_allclose(pairs.loc[p.index, f"p_{metric}_holm"], holm, atol=1e-7)

    def test_missing_fold_stops_without_partial_report(self):
        write_inputs(self.P, missing=True)
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.invoke()
        self.assertFalse((self.out / "pairs.csv").exists())

    def test_wrong_label_stops_without_partial_report(self):
        write_inputs(self.P, wrong_label=True)
        custom = self.P.root / "custom"
        with self.assertRaises(ValueError):
            self.invoke("--output-dir", str(custom))
        self.assertFalse((custom / "pairs.csv").exists())


if __name__ == "__main__":
    unittest.main()
