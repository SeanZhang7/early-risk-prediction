"""Which LSM scores carry the signal? Exploratory comparison of the LSM split configurations from cv_all.py.

    conda run -n hongyi python script/lsm_ablation.py

Same 5x3 cross-validation, splits, seeds and 2000 stratified bootstrap draws as cv_significance.py. The comparisons were
not pre-specified: Holm is applied within this small family, p-values are exploratory. models/v2/cv_all/summary.csv and
pairs.csv are not touched; results go to docs/figures/lsm_ablation*.csv.
"""
import numpy as np
import pandas as pd

import cv_significance as cs
from paths import Paths

CONFIGS = ["context_only", "only_LSM", "only_LSM_function", "only_LSM_pronoun", "only_LSM_content", "only_LSMX_function"]
NEW = CONFIGS[2:]
PAIRS = [(c, "context_only") for c in NEW] + [(c, "only_LSM") for c in NEW[:3]]
METRICS = ("roc", "pr", "auc10", "f1", "f_latency", "median_delay")
N_BOOT = 2000


def main():
    P = Paths()
    data = {c: cs.load_config(P, c, 3) for c in CONFIGS}
    missing = [c for c, d in data.items() if len(d) < 3]
    if missing:
        raise SystemExit(f"unfinished: {missing}")
    users = data["context_only"][0]["user"].to_numpy()
    y = data["context_only"][0]["y"].to_numpy()
    for c, d in data.items():
        if not all(np.array_equal(users, df["user"].to_numpy()) for df in d.values()):
            raise ValueError(f"{c}: user order differs")
    draws = cs.bootstrap_draws(y, N_BOOT)

    point, boot = {}, {}
    for c, d in data.items():
        reps = []
        per_draw = {m: np.zeros((len(d), N_BOOT)) for m in METRICS}
        pt = {m: [] for m in METRICS}
        for j, r in enumerate(sorted(d)):
            a = {col: d[r][col].to_numpy() for col in ("peak", "p10", "p100", "delay")}
            v = cs.metric_values(y, a["peak"], a["p10"], a["p100"], a["delay"])
            for m in METRICS:
                pt[m].append(v[m])
            for b in range(N_BOOT):
                i = draws[b]
                vb = cs.metric_values(y[i], a["peak"][i], a["p10"][i], a["p100"][i], a["delay"][i])
                for m in METRICS:
                    per_draw[m][j, b] = vb[m]
        point[c] = {m: float(np.mean(pt[m])) for m in METRICS}
        boot[c] = {m: np.nanmean(per_draw[m], axis=0) for m in METRICS}
        print("bootstrapped", c, flush=True)

    summary = []
    for c in CONFIGS:
        row = {"config": c, "n_features": None}
        for m in METRICS:
            lo, hi = np.nanpercentile(boot[c][m], [2.5, 97.5])
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = point[c][m], lo, hi
        summary.append(row)
    summary = pd.DataFrame(summary)
    from feature_cols import EXPERIMENTS_V2
    summary["n_features"] = [len(EXPERIMENTS_V2[c]) for c in CONFIGS]

    rows = []
    for a, b in PAIRS:
        row = {"A": a, "B": b}
        for m in METRICS:
            dd = boot[a][m] - boot[b][m]
            ok = dd[~np.isnan(dd)]
            p = min(1.0, 2 * min(np.mean(ok <= 0), np.mean(ok >= 0)))
            lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            row[f"d_{m}"], row[f"d_{m}_lo"], row[f"d_{m}_hi"] = point[a][m] - point[b][m], lo, hi
            row[f"p_{m}"] = max(p, 1.0 / (N_BOOT + 1))
        rows.append(row)
    pairs = pd.DataFrame(rows)
    for m in METRICS:
        pairs[f"p_{m}_holm"] = cs.holm(pairs[f"p_{m}"].to_numpy())

    out = P.figures_dir
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "lsm_ablation.csv", index=False, float_format="%.6f")
    pairs.to_csv(out / "lsm_ablation_pairs.csv", index=False, float_format="%.6f")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = summary[["config", "n_features"]].copy()
    for m in ("roc", "pr", "auc10", "f1", "median_delay"):
        show[m] = [f"{r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]" for _, r in summary.iterrows()]
    print(show.to_string(index=False))
    for m in ("roc", "pr", "f1"):
        print(f"\nA - B in {m}: difference [95% CI], bootstrap p, Holm p")
        print(pd.DataFrame({"A": pairs.A, "B": pairs.B,
                            "diff": [f"{r[f'd_{m}']:+.3f} [{r[f'd_{m}_lo']:+.3f}, {r[f'd_{m}_hi']:+.3f}]"
                                     for _, r in pairs.iterrows()],
                            "p": pairs[f"p_{m}"].round(4), "holm": pairs[f"p_{m}_holm"].round(4)}).to_string(index=False))


if __name__ == "__main__":
    main()
