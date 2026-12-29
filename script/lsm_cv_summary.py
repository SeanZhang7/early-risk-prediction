"""Compare two PHQ + LSM ablations with the saved PHQ baseline on full histories.

    python -B -u script/lsm_cv_summary.py --boot 2000

Requires all three repeats of five held-out folds for each configuration.
The two exploratory comparisons share a separate Holm family per metric.
"""
import argparse
import hashlib
import json
import pickle
import tempfile
from pathlib import Path

import cv_significance as cs
import cv_splits
from additional_significance import cohort
from feature_cols import EXPERIMENTS_V2
from paths import Paths


REPEATS = 3
BASELINE = "only_PHQ"
TARGETS = ["lean_PHQ_plus_LSM", "lean_PHQ_plus_LSMX_no_par"]
CONFIGS = [BASELINE, *TARGETS]
PAIRS = [(name, BASELINE) for name in TARGETS]


def load_predictions(P):
    """Validate every fold against the same split, label and post count before pooling."""
    y, lengths = cohort(P)
    folds = cv_splits.outer_splits(y, REPEATS)
    data, digests = {}, {}
    for name in CONFIGS:
        data[name] = {}
        for r in range(REPEATS):
            checked = []
            for k in range(cv_splits.N_SPLITS):
                path = cv_splits.result_path(P, name, r, k)
                raw = path.read_bytes()
                digests[str(path.relative_to(P.root))] = hashlib.sha256(raw).hexdigest()
                result = pickle.loads(raw)
                held = folds[r * cv_splits.N_SPLITS + k][1]
                try:
                    cv_splits.validate_result(result, held, y, lengths)
                except ValueError as exc:
                    raise ValueError(f"{name} {path.name}: {exc}") from exc
                checked.append((k, result))
            data[name][r] = cs.prediction_table(checked)
    return data, digests


def main(argv=None, P=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without reading predictions or data")
    args = parser.parse_args(argv)
    if args.boot < 1:
        parser.error("boot must be positive")
    P = P or Paths()
    out = P.work / "lsm_cv_ablation"
    if out.resolve().is_relative_to((P.models_dir / "cv_all").resolve()):
        parser.error("The LSM report directory must be separate from the original CV results")
    plan = dict(
        analysis="Exploratory PHQ + LSM comparisons on full histories", family=5, pairs=PAIRS, configs=CONFIGS,
        feature_counts={name: len(EXPERIMENTS_V2[name]) for name in CONFIGS},
        difference="A minus B", metrics=cs.METRICS, repeats=REPEATS, folds=cv_splits.N_SPLITS,
        cv_seed=cv_splits.SEED, boot=args.boot, bootstrap_seed=0,
        bootstrap="Paired label-stratified user draws shared across models and repeats. Pointwise 95% percentile CIs.",
        correction="Holm across the two LSM comparisons separately for each metric. Earlier families unchanged.",
        secondary="Nadeau-Bengio on fold ROC and AP, DeLong and exact McNemar per repeat. Unadjusted.",
    )
    if args.dry_run:
        print(json.dumps(dict(plan, output_dir=str(out)), indent=2))
        return

    data, digests = load_predictions(P)
    print(f"Validated {len(digests)} held-out files for {len(CONFIGS)} configurations.", flush=True)
    summary, pairs, n_pos, n_users = cs.analyse_predictions(data, (PAIRS,), n_boot=args.boot)
    if (list(summary.config) != CONFIGS or not summary.repeats.eq(REPEATS).all()
            or len(pairs) != len(PAIRS) or list(zip(pairs.A, pairs.B)) != PAIRS or not pairs.repeats.eq(REPEATS).all()):
        raise ValueError("Incomplete PHQ + LSM results")
    pairs["family"] = plan["family"]
    metadata = dict(plan, n_users=n_users, n_positive=n_pos, n_control=n_users - n_pos, prediction_sha256=digests)

    # Stage the whole report first. Replacing files avoids following links to the original CV summaries.
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        summary.to_csv(stage / "summary.csv", index=False)
        pairs.to_csv(stage / "pairs.csv", index=False)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for name in ("summary.csv", "pairs.csv", "metadata.json"):
            (stage / name).replace(out / name)
    print(pairs[["A", "B", "d_pr", "d_pr_lo", "d_pr_hi", "p_pr", "p_pr_holm", "nb_p_pr"]].to_string(index=False))
    print("Saved aggregate results in", out)


if __name__ == "__main__":
    main()
