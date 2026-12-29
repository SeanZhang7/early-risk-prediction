"""Exploratory comparisons for RQ3 using saved full-history held-out predictions.

    python -B -u script/additional_significance.py

The paper's original three families and their output files stay separate.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import pandas as pd

import cv_significance as cs
import cv_splits
import data_prep as dp
from paths import Paths, SPLITS


PAIRS = [
    ("lean_without_RE", "only_PHQ"),
    ("lean_PHQ_plus_LIWC", "only_PHQ"),
    ("lean_without_RE", "lean_PHQ_plus_LIWC"),
    ("ft_logit", "only_PHQ"),
    ("ft_logit", "lean_without_RE"),
]
CONFIGS = list(dict.fromkeys(c for pair in PAIRS for c in pair))


def cohort(P):
    """Recover the common user order and sequence lengths without reading text columns."""
    frames = [dp.read_table(P.split_csv(s), usecols=["user_id", "Depression"]) for s in SPLITS]
    if frames[0].user_id.isin(frames[1].user_id).any():
        raise ValueError("Users occur in both splits")
    rows = pd.concat(frames, ignore_index=True)
    if rows.user_id.isna().any() or not rows.Depression.isin([0, 1]).all():
        raise ValueError("Invalid user or label in the cleaned tables")
    grouped = rows.groupby("user_id", sort=True).Depression
    y = grouped.first().astype(int)
    if (grouped.nunique() != 1).any() or y.nunique() != 2 or y.value_counts().min() < cv_splits.N_SPLITS:
        raise ValueError("Need consistent labels and both classes in every fold")
    return y, grouped.size()


def load_predictions(P, repeats):
    y, lengths = cohort(P)
    folds = cv_splits.outer_splits(y, repeats)
    data, digests = {}, {}
    for name in CONFIGS:
        data[name] = {}
        for r in range(repeats):
            checked = []
            for k in range(cv_splits.N_SPLITS):
                path = cv_splits.result_path(P, name, r, k)
                raw = path.read_bytes()
                digests[str(path.relative_to(P.root))] = hashlib.sha256(raw).hexdigest()
                res = pickle.loads(raw)
                held = folds[r * cv_splits.N_SPLITS + k][1]
                try:
                    cv_splits.validate_result(res, held, y, lengths)
                except ValueError as exc:
                    raise ValueError(f"{name} {path.name}: {exc}") from exc
                checked.append((k, res))
            data[name][r] = cs.prediction_table(checked)
    return data, digests


def main(argv=None, P=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without accessing study data")
    args = parser.parse_args(argv)
    if min(args.repeats, args.boot) < 1:
        parser.error("repeats and boot must be positive")
    P = P or Paths()
    out = args.output_dir or P.work / "additional_significance"
    if out.resolve().is_relative_to((P.models_dir / "cv_all").resolve()):
        parser.error("Choose an output directory outside the original CV results")
    plan = dict(
        analysis="Exploratory RQ3 comparisons on full histories", family=4, pairs=PAIRS, configs=CONFIGS,
        difference="A minus B", metrics=cs.METRICS, repeats=args.repeats, folds=cv_splits.N_SPLITS,
        cv_seed=cv_splits.SEED, boot=args.boot, bootstrap_seed=0,
        bootstrap="Paired label-stratified user draws shared across models and repeats. Pointwise 95% percentile CIs.",
        correction="Holm across the five new comparisons separately for each metric. Original families unchanged.",
        secondary="Nadeau-Bengio on fold scores, DeLong and exact McNemar per repeat. No multiplicity adjustment.",
    )
    if args.dry_run:
        print(json.dumps(dict(plan, output_dir=str(out)), indent=2))
        return

    data, digests = load_predictions(P, args.repeats)
    print(f"Validated {len(digests)} held-out files for {len(CONFIGS)} configurations.", flush=True)
    summary, pairs, n_pos, n_users = cs.analyse_predictions(data, (PAIRS,), n_boot=args.boot)
    if list(zip(pairs.A, pairs.B)) != PAIRS or not pairs.repeats.eq(args.repeats).all():
        raise ValueError("Incomplete comparisons")
    pairs["family"] = plan["family"]
    metadata = dict(plan, n_users=n_users, n_positive=n_pos, n_control=n_users - n_pos, prediction_sha256=digests)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(pairs[["A", "B", "d_pr", "d_pr_lo", "d_pr_hi", "p_pr", "p_pr_holm", "nb_p_pr"]].to_string(index=False))
    print("Saved aggregate results in", out)


if __name__ == "__main__":
    main()
