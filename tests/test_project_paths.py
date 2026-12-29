"""Exercise project paths from outside the checkout without study data, LIWC or model fitting."""
import io
import json
import os
import runpy
import subprocess
import sys
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "script"
sys.path.insert(0, str(SCRIPT))

import experiment as ex
import paths
import post_features as pf
import seq_model as sm


class ProjectPathsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(chdir(self.tmp))
        self.enterContext(patch.dict(os.environ, ERISK_THREADS_DIR="", ERISK_LABELS_FILE="", NLTK_DATA=""))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))

    def test_default_inputs_and_outputs(self):
        p = paths.Paths()
        self.assertEqual(p.root, ROOT)
        self.assertEqual(p.script_dir, SCRIPT)
        self.assertEqual(p.threads_dir, ROOT / "Data/all_combined")
        self.assertEqual(p.labels_file, ROOT / "Data/shuffled_ground_truth_labels.txt")
        self.assertEqual(p.user_split_file, ROOT / "splits/user_split.csv")
        self.assertEqual(p.split_csv("train"), ROOT / "Results/v2/train.csv")
        self.assertEqual(p.features("test"), ROOT / "Features/v2/test_features.pkl")
        self.assertEqual(p.models_dir, ROOT / "models/v2")

    def test_explicit_root_version_and_overrides(self):
        os.environ.update(ERISK_THREADS_DIR="raw", ERISK_LABELS_FILE=str(self.tmp / "labels"), NLTK_DATA="tokens")
        p = paths.Paths(root="example", version="trial")
        self.assertEqual(p.threads_dir, self.tmp / "example/raw")
        self.assertEqual(p.labels_file, self.tmp / "labels")
        self.assertEqual(p.nltk_data, self.tmp / "example/tokens")
        self.assertEqual(p.work, self.tmp / "example/Results/trial")
        self.assertEqual(paths.Paths().threads_dir, ROOT / "raw")

    def test_feature_subprocesses(self):
        p = paths.Paths(self.tmp / "example")
        with patch.object(pf.subprocess, "run", side_effect=lambda *a, **kw: p.liwc("test", "body").touch()) as run:
            pf.run_liwc(p, "test", "body")
        args, kw = run.call_args
        self.assertEqual(args[0][:2], [sys.executable, str(p.root / "script/liwc_script.py")])
        self.assertEqual(kw["cwd"], p.root)
        self.assertEqual(kw["env"]["NLTK_DATA"], str(p.root / "nltk_data"))
        self.assertIn(str(p.split_csv("test")), args[0])
        with patch.object(pf.subprocess, "run") as run:
            pf.run_phq9(p, "train", device="cpu")
        args, kw = run.call_args
        self.assertEqual(kw["cwd"] / args[0][1], p.root / "extremism/item-scoring/item_scoring.py")
        self.assertIn(str(p.part("train", "phq9")), args[0])

    def test_report_and_paper_destinations(self):
        for name, expected in (
            ("docs/export_pdf.py", {"SRC": ROOT / "docs/SYSTEM_REPORT_EN.md", "OUT": ROOT / "docs/SYSTEM_REPORT_EN.pdf"}),
            ("docs/make_figures.py", {"OUT": ROOT / "docs/figures"}),
            ("paper/make_figures.py", {"PAPER": ROOT / "paper", "FIG": ROOT / "docs/figures"}),
            ("paper/make_tables.py", {"PAPER": ROOT / "paper", "CV": ROOT / "models/v2/cv_all"}),
        ):
            with self.subTest(name=name):
                namespace = runpy.run_path(str(SCRIPT / name))
                for key, path in expected.items():
                    self.assertEqual(namespace[key], path)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_cli_previews_without_pythonpath(self):
        def preview(script, action):
            return subprocess.check_output(
                [sys.executable, "-B", str(SCRIPT / script), action],
                env={**os.environ, "PYTHONPATH": ""}, text=True,
            )

        plan = json.loads(preview("pre_disclosure.py", "--dry-run"))
        self.assertEqual(Path(plan["output_dir"]), ROOT / "Results/v2/pre_disclosure")
        self.assertIn("Preview only", preview("shuffled_parent.py", "plan"))
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_training_notebook_optional_inputs(self):
        """Run only the loading and configuration cells against tiny local caches."""
        nb = json.loads((ROOT / "Develop/Train_and_evaluate.ipynb").read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        p = paths.Paths(self.tmp)
        p.make_dirs()
        frame = pd.DataFrame({"user_id": ["toy"], "Depression": [0], "row_id": [0]})
        self.enterContext(chdir(ROOT / "Develop"))
        self.enterContext(patch.object(paths, "Paths", return_value=p))
        self.enterContext(patch.object(ex, "load_features", return_value=(frame, frame)))
        self.enterContext(patch.object(sm, "pick_device", return_value="cpu"))
        self.enterContext(redirect_stdout(io.StringIO()))
        np.save(p.embeddings("train"), np.zeros((1, 2)))
        for frozen, adapter in [(False, False), (True, False), (True, True)]:
            if frozen:
                np.save(p.embeddings("test"), np.zeros((1, 2)))
            if adapter:
                for split in paths.SPLITS:
                    frame.assign(ft_logit=1.0).to_pickle(p.part(split, "ft_mental"))
            scope = {}
            exec(code[0], scope)
            exec(code[1], scope)
            self.assertEqual(scope["script_dir"], SCRIPT)
            self.assertEqual("mental_emb" in scope["RUN"], frozen)
            self.assertEqual("ft_logit" in scope["RUN"], adapter)
            for split in paths.SPLITS:
                self.assertEqual("mental_0" in scope[split + "_df"], frozen)
                self.assertEqual("ft_logit" in scope[split + "_df"], adapter)


if __name__ == "__main__":
    unittest.main()
