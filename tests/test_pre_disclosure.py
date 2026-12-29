"""Synthetic checks for script/pre_disclosure.py. No project data, encoders or fitted models needed."""
import io
import json
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))

import cv_splits
import pre_disclosure as pre
from paths import Paths


def synthetic_inputs(P):
    """Each label has one match in post 1, one unmatched user and three matches in post 3."""
    P.work.mkdir(parents=True)
    labels = pd.Series({f"fixture_{y}_{j}": y for y in (0, 1) for j in range(5)})
    lengths = pd.Series(4, index=labels.index)
    lengths["fixture_0_1"] = 3
    for split, group in zip(("train", "test"), (labels.index[::2], labels.index[1::2])):
        rows = []
        for user in group:
            j = int(user[-1])
            for t in range(1, lengths[user] + 1):
                body = "synthetic"
                if (j == 0 and t == 1) or (j >= 2 and t >= 3):
                    body = "MY DEPRESSION"
                elif j == 1 and t == 2:
                    body = "I have MDD"
                # Ties between posts 2 and 3 must be resolved by comment_id.
                rows.append(dict(user_id=user, Depression=labels[user], type="comment", body=body,
                                 submission_id=user, comment_id=str(t), created_utc=f"2020-01-0{2 if t == 3 else t}",
                                 parent="my depression"))
        pd.DataFrame(rows[::-1]).to_csv(P.split_csv(split), index=False)
    for i, (_, held) in enumerate(cv_splits.outer_splits(labels, 3)):
        r, k = divmod(i, cv_splits.N_SPLITS)
        probs = []
        for user in held[::-1]:
            j = int(user[-1])
            if j == 4:
                scores = [0.9, 0.1, 0.1, 0.1]
            elif j == 3 or (j == 2 and r == 2):
                scores = [0.1, 0.9, 0.9, 0.1]
            else:
                scores = [0.5, 0.5, 0.1, 0.1]
            probs.append(np.array(scores[:lengths[user]]))
        result = dict(users=held[::-1], labels=labels[held[::-1]].to_numpy(), probs=probs, th=0.5, k=2)
        path = cv_splits.result_path(P, "only_PHQ", r, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(result))


class PreDisclosureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.P = Paths(folder.name)

    def test_dry_run_without_inputs_or_writes(self):
        with redirect_stdout(io.StringIO()) as output:
            pre.main(["--dry-run"], self.P)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["patterns"], ["original", "expanded"])
        self.assertEqual(plan["horizons"], [1, 5, 10, 20, 50, 100])
        self.assertFalse(list(self.P.root.iterdir()))

    def test_aggregate_report(self):
        synthetic_inputs(self.P)
        args = ["--configs", "only_PHQ", "--horizons", "1", "2", "3", "4", "5", "--boot", "20"]
        with redirect_stdout(io.StringIO()):
            pre.main(args, self.P)
        out = self.P.work / "pre_disclosure"
        files = json.loads((out / "metadata.json").read_text())["outputs"]
        self.assertEqual(set(files), {p.name for p in out.iterdir()})
        for file in files:
            text = (out / file).read_text().lower()
            for literal in ("fixture_", "synthetic", "my depression", "user_id"):
                self.assertNotIn(literal, text)
        summary = pd.read_csv(out / "summary.csv").set_index(["pattern", "config", "view"])
        full = summary.loc["original", "only_PHQ", "full"]
        strict = summary.loc["original", "only_PHQ", "pre_match"]
        delta = summary.loc["original", "only_PHQ", "pre_minus_full"]
        self.assertEqual(full.tp, 4)
        self.assertAlmostEqual(strict.tp, 5 / 3)
        self.assertAlmostEqual(strict.recall, 1 / 3)
        self.assertAlmostEqual(strict.fpr, 1 / 3)
        self.assertEqual(strict.median_delay, 2)
        self.assertAlmostEqual(delta.tp, -7 / 3)
        self.assertLessEqual(delta.recall_hi, 0)
        self.assertEqual(summary.loc["original", "first_match_rule", "full"].median_delay, 3)
        self.assertEqual(summary.loc["expanded", "first_match_rule", "full"].tp, 5)
        self.assertAlmostEqual(summary.loc["expanded", "only_PHQ", "pre_match"].tp, 2 / 3)

        timing = pd.read_csv(out / "timing.csv").set_index(["pattern", "label"])
        for label in (0, 1):
            row = timing.loc["original", label]
            self.assertEqual((row.n_matched, row.n_first_post, row.n_unmatched), (4, 1, 1))
            self.assertAlmostEqual(row.mean_before, 2 / 3)
            self.assertAlmostEqual(row.mean_on, 4 / 3)
            self.assertEqual(row.mean_after, 1)
            self.assertEqual(row.mean_no_alarm, 1)
            self.assertEqual(row.majority_before, 1)
            self.assertEqual(row.majority_before_rate, 0.25)
            self.assertGreaterEqual(row.majority_before_rate_lo, 0)
            self.assertLessEqual(row.before_rate_hi, 1)
            self.assertEqual(row.median_lead_posts, 1)
        ranks = pd.read_csv(out / "horizons.csv").query("pattern == 'original'")
        self.assertEqual(ranks[ranks.view.isin(["full_peak", "pre_match_peak"])].n_positive.tolist(), [4, 4])
        horizons = ranks.query("view == 'at_n'").set_index("n")
        self.assertEqual(horizons.n_positive.tolist(), [4, 4, 1, 1, 0])
        self.assertEqual(horizons.n_control.tolist(), [4, 4, 1, 0, 0])
        self.assertAlmostEqual(horizons.loc[2].recall, 5 / 12)
        self.assertTrue(np.isnan(horizons.loc[4].roc))
        self.assertTrue(np.isnan(horizons.loc[5].recall))

    def test_pre_match_ranking_excludes_matching_and_later_scores(self):
        y = np.array([1, 0])
        probs = np.empty((1, 2), dtype=object)
        probs[0, 0], probs[0, 1] = np.array([.2, .99]), np.array([.5, .1])
        rows = list(pre.horizon_rows({}, probs, np.array([[2, 0]]), np.array([1, 2]), y, [1]))
        self.assertEqual([r["roc"] for r in rows], [1, 0, 0])
        self.assertEqual([r["recall"] for r in rows], [1, 0, 0])

    def test_first_post_only_and_unmatched_classes(self):
        y = np.array([1, 0])
        first = np.array([1, 0])
        repeats = np.array([[1, 1], [1, 0], [0, 0]])
        rows = list(pre.timing_rows({}, repeats, first, y, np.arange(2)[None, :]))
        self.assertEqual(rows[0]["majority_before_rate"], 0)
        self.assertAlmostEqual(rows[0]["mean_on"], 2 / 3)
        self.assertTrue(np.isnan(rows[1]["majority_before_rate"]))
        self.assertAlmostEqual(rows[1]["mean_unmatched_alarms"], 1 / 3)

    def test_missing_fold_stops_before_reporting(self):
        synthetic_inputs(self.P)
        with self.assertRaises(FileNotFoundError):
            pre.main(["--configs", "ft_logit", "--boot", "0"], self.P)
        self.assertFalse((self.P.work / "pre_disclosure").exists())

    def test_misaligned_result_is_rejected(self):
        ids = ["a", "b"]
        y = pd.Series([1, 0], index=ids)
        lengths = pd.Series([2, 1], index=ids)
        result = dict(users=ids, labels=[1, 0], probs=[[0.2, 0.3], [0.4]], th=0.5, k=1)
        for change in [dict(users=["a", "a"]), dict(users=["a", "z"]), dict(labels=[0, 1]),
                       dict(probs=[[.5], [.5]]), dict(probs=[[.1, np.nan], [.4]]), dict(k=0), dict(th=1.1)]:
            with self.assertRaises(ValueError):
                cv_splits.validate_result(result | change, ids, y, lengths)


if __name__ == "__main__":
    unittest.main()
