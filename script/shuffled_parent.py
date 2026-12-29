"""Negative controls for comment–parent matching. The default action only prints the plan.

Use audit to check features and pairings, train to refit each condition in
separate caches, then summarize for paired differences (real minus shuffled).
See docs/FOLLOW_UP_EXPERIMENTS.md.
"""
import argparse
from dataclasses import asdict
import json
import os
import pickle
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

import cv_all
import cv_significance as cs
import cv_splits
import data_prep as dp
import experiment as ex
import parent_features as features
import seq_model as sm
from feature_cols import EXPERIMENTS_V2
from parent_shuffle import MODES, parent_permutation
from paths import Paths, SPLITS

DEFAULT_CONFIGS = ["only_LSM", "only_LSMX_no_par"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "audit", "train", "summarize"], nargs="?", default="plan")
    ap.add_argument("--dry-run", action="store_true", help="show the plan without reading data or running any fits")
    ap.add_argument("--configs", nargs="+", choices=features.CONFIGS, default=DEFAULT_CONFIGS)
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--seed", type=int, default=2026, help="parent permutation seed, separate from model and split seeds")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", help="training device, e.g. cuda:0")
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"),
                    help="audit or train outer folds with index modulo N equal to I")
    ap.add_argument("--force", action="store_true", help="refit existing shuffled_parent fold files")
    ap.add_argument("--boot", type=int, default=2000, help="user bootstrap draws for summarize")
    args = ap.parse_args(argv)
    i, n = args.shard
    if not 0 <= i < n or i >= args.repeats * cv_splits.N_SPLITS:
        ap.error("shard must select at least one fold and satisfy 0 <= I < N")
    if args.seed < 0 or args.repeats < 1 or args.boot < 1:
        ap.error("use a nonnegative seed and positive repeats and boot")
    if any(len(set(v)) != len(v) for v in (args.modes, args.configs)):
        ap.error("modes and configs must be unique")
    if args.action == "summarize":
        if args.shard != [0, 1] or args.force:
            ap.error("summarize needs complete runs and does not accept --shard or --force")
        if "real" not in args.modes or len(args.modes) < 2:
            ap.error("summarize requires real and at least one shuffled mode")
    return args


def selected_folds(args):
    i, n = args.shard
    return range(i, args.repeats * cv_splits.N_SPLITS, n)


def result_path(P, seed, config, mode, r, k):
    return P.models_dir / "shuffled_parent" / f"seed_{seed}" / config / mode / f"r{r}_k{k}.pkl"


def _metadata(config, mode, seed, r, k):
    # Keep training RNG fixed between conditions and across shuffle seeds.
    return {"version": 1, "config": config, "columns": EXPERIMENTS_V2[config], "mode": mode,
            "repeat": r, "fold": k, "split_seed": cv_splits.SEED, "model_seed": cv_all.outer_seed(r, k),
            "shuffle_seed": seed, "training": asdict(ex.Config())}


def _read(path, metadata, held, labels, lengths):
    with path.open("rb") as f:
        result = pickle.load(f)
    if result.get("experiment") != metadata or "diagnostics" not in result:
        raise ValueError(f"{path}: incompatible experiment metadata")
    cv_splits.validate_result(result, held, labels, lengths)
    return result


def _save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        pickle.dump(result, f)
    os.replace(f.name, path)


def _cohort(rows):
    if rows.user_id.isna().any() or not rows.Depression.isin([0, 1]).all():
        raise ValueError("invalid user IDs or labels")
    g = rows.groupby("user_id", sort=True)
    labels = g.Depression.first().astype(int)
    if (g.Depression.nunique() != 1).any() or labels.nunique() != 2 or labels.value_counts().min() < cv_splits.N_SPLITS:
        raise ValueError("expected consistent user labels and both classes in each outer fold")
    return labels, g.size()


def prepare_folds(P, args):
    """Prepare each condition once per fold. In audit mode, stop before any sequence fitting or writes."""
    if args.action not in ("train", "audit") or args.dry_run:
        raise ValueError("expected an explicit train or audit request")
    cfg = ex.Config()
    audit = args.action == "audit"
    device = None if audit else args.device or sm.pick_device()
    inputs = features.load_inputs(P, args.configs)
    real = features.check_identity(inputs)
    labels, lengths = _cohort(inputs.posts)
    splits = cv_splits.outer_splits(labels, args.repeats)
    for t in selected_folds(args):
        tr, te = splits[t]
        r, k = divmod(t, cv_splits.N_SPLITS)
        model_seed = cv_all.outer_seed(r, k)
        partition = features.partitions(inputs.posts, labels, tr, te, model_seed, cfg)
        for mode in args.modes:
            missing = []
            for name in args.configs:
                path = result_path(P, args.seed, name, mode, r, k)
                metadata = _metadata(name, mode, args.seed, r, k)
                if not audit and path.is_file() and not args.force:
                    _read(path, metadata, te, labels, lengths)
                else:
                    missing.append((path, metadata))
            if not missing:
                continue
            seed = int(np.random.SeedSequence([args.seed, r, k]).generate_state(1)[0])
            slots = inputs.posts.drop(columns="Depression")
            if mode == "topic":
                slots["topic"] = features.topic_groups(slots, partition, seed)
            donors, diagnostics = parent_permutation(slots, inputs.parent.num_tokens.to_numpy(),
                                                      partition, mode=mode, seed=seed)
            if np.any(partition[donors] != partition):
                raise ValueError("parent shuffle crossed a donor pool")
            frame = real if mode == "real" else features.rebuild(inputs, donors)
            if audit:
                print(json.dumps(dict(diagnostics, mode=mode, repeat=r, fold=k)), flush=True)
                del frame
                continue
            for path, metadata in missing:
                name = metadata["config"]
                print(f"r{r} k{k} {mode} {name}", flush=True)
                result = cv_all.run_outer(frame, metadata["columns"], tr, te, model_seed, device, cfg)
                cv_splits.validate_result(result, te, labels, lengths)
                result.update(experiment=metadata, diagnostics=diagnostics)
                _save(path, result)
            del frame


def summarize(P, args):
    # No LIWC, text, or model weights are needed to validate saved predictions.
    rows = [dp.read_table(P.split_csv(s), usecols=["user_id", "Depression"]) for s in SPLITS]
    if rows[0].user_id.isin(rows[1].user_id).any():
        raise ValueError("split tables share a user")
    labels, lengths = _cohort(pd.concat(rows, ignore_index=True))
    splits = cv_splits.outer_splits(labels, args.repeats)
    data, diagnostics, pairs = {}, [], []
    for name in args.configs:
        for mode in args.modes:
            key = f"{name}/{mode}"
            data[key] = {}
            if mode != "real":
                pairs.append((f"{name}/real", key))
            for r in range(args.repeats):
                folds = []
                for k in range(cv_splits.N_SPLITS):
                    _, held = splits[r * cv_splits.N_SPLITS + k]
                    path = result_path(P, args.seed, name, mode, r, k)
                    meta = _metadata(name, mode, args.seed, r, k)
                    result = _read(path, meta, held, labels, lengths)
                    folds.append((k, result))
                    diagnostics.append({"config": name, "mode": mode, "repeat": r, "fold": k,
                                        "th": result["th"], "k": result["k"], **result["diagnostics"]})
                data[key][r] = cs.prediction_table(folds)
    summary, comparisons, n_pos, n_users = cs.analyse_predictions(data, [pairs], args.boot)
    out = P.work / "shuffled_parent" / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    comparisons.to_csv(out / "pairs.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "diagnostics.csv", index=False)
    meta = {"n_users": n_users, "n_positive": n_pos, "repeats": args.repeats, "folds": cv_splits.N_SPLITS,
            "configs": args.configs, "modes": args.modes, "shuffle_seed": args.seed, "boot": args.boot,
            "bootstrap_seed": 0, "comparison": "real minus shuffled, one Holm family per metric"}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Aggregate results saved in", out)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run or args.action == "plan":
        jobs = len(selected_folds(args)) * len(args.modes) * len(args.configs)
        print(f"Preview only. Outer folds selected = {len(selected_folds(args))}, modes {args.modes}, "
              f"configs {args.configs}, shuffle seed {args.seed}.")
        if args.action == "audit":
            print("Audit checks inputs and pairing diagnostics without fitting sequence models or writing files.")
        elif args.action == "summarize":
            print(f"Summarize requires {jobs} completed fold files and uses {args.boot} paired user bootstrap draws.")
        else:
            print(f"Training from scratch would produce {jobs} fold files from {jobs * ex.Config().n_folds} sequence fits.")
            print("Use 'audit' to inspect pairings, 'train' to fit, and 'summarize' after all folds finish.")
        return
    if args.action in ("train", "audit"):
        prepare_folds(Paths(), args)
    else:
        summarize(Paths(), args)


if __name__ == "__main__":
    main()
