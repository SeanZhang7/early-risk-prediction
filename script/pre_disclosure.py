"""Evaluate existing causal held-out predictions strictly before the first matching post.

The cutoff is a text proxy in the user's own posts. It does not date diagnosis,
onset or even the first actual disclosure. Both classes use the same rule.
Models and alarm thresholds stay fixed, including their original training data.
Use --dry-run to print the plan without accessing data or saved predictions.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import cv_splits
import data_prep as dp
import seq_eval as se
from cv_significance import bootstrap_draws
from disclosure_patterns import DISCLOSURE, SELF_REPORT
from feature_cols import EXPERIMENTS_V2, FEATURE_GROUPS_V2
from features_history import sort_posts
from paths import Paths, SPLITS

PATTERNS = {"original": SELF_REPORT, "expanded": DISCLOSURE}
DEFAULT_CONFIGS = ["context_only", "only_PHQ", "only_OWN_LIWC", "only_LSM", "only_LSMX_no_par", "only_BEHAVIOR",
                   "only_SIM", "lean_PHQ_plus_LIWC", "lean_without_RE", "lean2_without_RE", "mental_emb",
                   "ft_logit", "tfidf_lr"]
DEFAULT_HORIZONS = [1, 5, 10, 20, 50, 100]
METRICS = ["tp", "fp", "fn", "precision", "recall", "fpr", "f1", "f_latency", "median_delay"]


def load_cutoffs(P, patterns):
    """Match only body text. Each first-match position is one-based, zero if absent."""
    cols = ["user_id", "type", "created_utc", "submission_id", "comment_id", "Depression", "body"]
    parts = []
    for split in SPLITS:
        df = dp.read_table(P.split_csv(split), usecols=cols)
        df["created_utc"] = pd.to_datetime(df["created_utc"], utc=True, errors="coerce", format="mixed")
        if df[["user_id", "body", "created_utc"]].isna().any().any() or not df.Depression.isin([0, 1]).all():
            raise ValueError(f"{split}: invalid or missing cleaned data")
        df = sort_posts(df)
        g = df.groupby("user_id")
        if (g.Depression.nunique() != 1).any():
            raise ValueError(f"{split}: inconsistent labels within a user")
        part = pd.DataFrame({"label": g.Depression.first().astype(int), "n_posts": g.size()})
        position = g.cumcount() + 1
        for name in patterns:
            match = df.body.astype(str).str.contains(PATTERNS[name], case=False, regex=True)
            part[name] = position.where(match).groupby(df.user_id).min().fillna(0).astype(int)
        parts.append(part)
    users = pd.concat(parts).sort_index()
    if not users.index.is_unique or users.label.nunique() != 2:
        raise ValueError("expected disjoint split users and both classes")
    return users


def load_predictions(P, name, users, splits):
    """Align every saved test fold to the sorted user table, retaining its original (th, k)."""
    repeats = len(splits) // cv_splits.N_SPLITS
    delay = np.zeros((repeats, len(users)), dtype=int)
    probs = np.empty(delay.shape, dtype=object)
    for i, (_, held) in enumerate(splits):
        r, fold = divmod(i, cv_splits.N_SPLITS)
        path = cv_splits.result_path(P, name, r, fold)
        with path.open("rb") as stream:
            result = pickle.load(stream)
        try:
            cv_splits.validate_result(result, held, users.label, users.n_posts)
        except ValueError as exc:
            raise ValueError(f"{path.name} ({name}): {exc}") from exc
        idx = users.index.get_indexer(result["users"])
        delay[r, idx] = se.delays(result["probs"], result["th"], [result["k"]])[:, 0]
        for j, p in zip(idx, result["probs"]):
            probs[r, j] = np.asarray(p)
    return delay, probs


def alarm_samples(delays, y, indices):
    """Row 0 is the point estimate. Repeat means are formed inside each paired bootstrap draw."""
    n_controls = (y == 0).sum()  # bootstrap draws are stratified
    samples = np.zeros((len(indices), len(METRICS)))
    for d in delays:
        for b, idx in enumerate(indices):
            stats = se.metrics_from_delays(d[idx], y[idx])
            stats["fpr"] = stats["fp"] / n_controls
            samples[b] += [stats[m] for m in METRICS]
    return samples / len(delays)


def summary_row(key, view, samples, y):
    row = dict(key, view=view, n_positive=int(y.sum()), n_control=int((y == 0).sum()))
    for m, col in zip(METRICS, samples.T):
        row[m] = col[0]
        if m not in ("tp", "fp", "fn") and len(col) > 1:
            # A median delay can be undefined if there are no true positives.
            finite = col[1:][np.isfinite(col[1:])]
            if finite.size and np.isfinite(col[0]):
                row[m + "_lo"], row[m + "_hi"] = np.percentile(finite, [2.5, 97.5])
    return row


def timing_rows(key, delays, first, y, indices):
    """Pair a user's first alarm with that same user's first match, including misses."""
    for label in (1, 0):
        matched = (y == label) & (first > 0)
        unmatched = (y == label) & ~matched
        pos = first[matched]
        d = delays[:, matched]
        before = (d > 0) & (d < pos)
        majority = before.sum(axis=0) > len(delays) / 2
        lead = (pos - d)[before]
        row = dict(key, label=label, n_matched=len(pos), n_first_post=int((pos == 1).sum()),
                   n_unmatched=int(unmatched.sum()), mean_unmatched_alarms=(delays[:, unmatched] > 0).sum(1).mean(),
                   mean_before=before.sum(1).mean(), mean_on=(d == pos).sum(1).mean(),
                   mean_after=(d > pos).sum(1).mean(), mean_no_alarm=(d == 0).sum(1).mean(),
                   before_rate=before.mean() if pos.size else np.nan, majority_before=int(majority.sum()),
                   majority_before_rate=majority.mean() if pos.size else np.nan,
                   median_lead_posts=np.median(lead) if lead.size else np.nan)
        if pos.size and len(indices) > 1:
            draws = indices[1:]
            denominators = matched[draws].sum(1)
            valid = denominators > 0
            for metric, values in [("before_rate", before.mean(0)), ("majority_before_rate", majority)]:
                scores = np.zeros(len(y))
                scores[matched] = values
                rates = scores[draws].sum(1)[valid] / denominators[valid]
                if rates.size:
                    row[metric + "_lo"], row[metric + "_hi"] = np.percentile(rates, [2.5, 97.5])
        yield row


def horizon_rows(key, probs, delays, limit, y, horizons):
    """Use the same subjects for both peaks. At n, require n strictly pre-match posts."""
    for view, n in [("full_peak", None), ("pre_match_peak", None)] + [("at_n", n) for n in horizons]:
        eligible = limit >= (n or 1)
        labels = y[eligible]
        pos, neg = labels == 1, labels == 0
        alarms = delays[:, eligible] > 0
        if view == "pre_match_peak":
            alarms &= delays[:, eligible] <= limit[eligible]
        elif n is not None:
            alarms &= delays[:, eligible] <= n
        row = dict(key, view=view, n=n, n_positive=int(pos.sum()), n_control=int(neg.sum()),
                   positive_coverage=eligible[y == 1].mean(), control_coverage=eligible[y == 0].mean(),
                   recall=alarms[:, pos].mean() if pos.any() else np.nan,
                   fpr=alarms[:, neg].mean() if neg.any() else np.nan, roc=np.nan, pr=np.nan)
        if pos.any() and neg.any():
            ranks = []
            for sequences in probs[:, eligible]:
                if n is not None:
                    sequences = [p[n - 1:n] for p in sequences]
                elif view == "pre_match_peak":
                    sequences = [p[:end] for p, end in zip(sequences, limit[eligible])]
                ranks.append(se.ranking_scores(sequences, labels))
            row["roc"] = np.mean([v["roc_auc"] for v in ranks])
            row["pr"] = np.mean([v["pr_auc"] for v in ranks])
        yield row


def analyse(P, configs, patterns, horizons, repeats, boot, seed):
    users = load_cutoffs(P, patterns)
    y = users.label.to_numpy()
    splits = cv_splits.outer_splits(users.label, repeats)
    indices = np.arange(len(y))[None, :]
    if boot:
        indices = np.vstack((indices, bootstrap_draws(y, boot, seed)))
    summary, timing, ranking = [], [], []
    for pattern in patterns:
        rule = alarm_samples(users[pattern].to_numpy()[None, :], y, indices)
        summary.append(summary_row(dict(config="first_match_rule", pattern=pattern), "full", rule, y))
    for name in configs:
        delays, probs = load_predictions(P, name, users, splits)
        full = alarm_samples(delays, y, indices)
        for pattern in patterns:
            key = dict(config=name, pattern=pattern)
            first = users[pattern].to_numpy()
            limit = np.where(first > 0, first - 1, users.n_posts.to_numpy())
            # A causal first alarm after the prefix cannot affect any earlier alarm.
            # A zero-length prefix stays in the all-user metrics with no alarm.
            pre = alarm_samples(np.where(delays <= limit, delays, 0), y, indices)
            for view, samples in [("full", full), ("pre_match", pre), ("pre_minus_full", pre - full)]:
                summary.append(summary_row(key, view, samples, y))
            timing.extend(timing_rows(key, delays, first, y, indices))
            ranking.extend(horizon_rows(key, probs, delays, limit, y, horizons))
    return {k: pd.DataFrame(v) for k, v in [("summary", summary), ("timing", timing), ("horizons", ranking)]}


def main(argv=None, P=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = [k for k, cols in EXPERIMENTS_V2.items() if set(FEATURE_GROUPS_V2["RE"]).isdisjoint(cols)]
    parser.add_argument("--configs", nargs="+", choices=sorted(choices + ["tfidf_lr"]), default=DEFAULT_CONFIGS)
    parser.add_argument("--patterns", nargs="+", choices=PATTERNS, default=list(PATTERNS))
    parser.add_argument("--horizons", nargs="+", type=int, default=DEFAULT_HORIZONS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=2000, help="stratified user bootstrap draws, 0 disables intervals")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed, independent of the CV seed")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="show plan only, no data access or output files")
    args = parser.parse_args(argv)
    if min(args.horizons) < 1 or args.repeats < 1 or args.boot < 0 or args.seed < 0:
        parser.error("horizons and repeats must be positive, boot and seed must be nonnegative")
    for values in (args.configs, args.patterns, args.horizons):
        if len(set(values)) != len(values):
            parser.error("duplicate config, pattern or horizon")
    P = P or Paths()
    out = args.output_dir or P.work / "pre_disclosure"
    plan = dict(configs=args.configs, patterns=args.patterns, horizons=args.horizons, repeats=args.repeats,
                boot=args.boot, seed=args.seed)
    metadata = dict(plan, cv_seed=cv_splits.SEED, folds=cv_splits.N_SPLITS,
                    predictions=str(P.models_dir.relative_to(P.root) / "cv_all"),
                    outputs=["summary.csv", "timing.csv", "horizons.csv", "metadata.json"],
                    cutoff="Both classes stop before the first matching body. Unmatched users keep their full history.",
                    patterns_role="Original is primary. Expanded is exploratory.",
                    intervals="95% bootstrap percentiles on stratified draws of users, excluding undefined draws.",
                    summary="All users. Zero available posts imply no alarm. Pre minus full uses paired draws.",
                    timing="Strict majority across repeats. Median lead pools all earlier user-repeat alarm pairs.",
                    horizon_eligibility="Require at least n pre-match posts, or one for either peak. Blank if undefined.")
    if args.dry_run:
        print(json.dumps(dict(metadata, output_dir=str(out)), indent=2))
        return
    tables = analyse(P, **plan)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.8g")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Saved aggregate results in", out)


if __name__ == "__main__":
    main()
