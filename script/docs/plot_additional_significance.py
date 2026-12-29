"""Draw the exploratory RQ3 comparisons from aggregate files only.

    python -B script/docs/plot_additional_significance.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import Paths


NAMES = {"only_PHQ": "PHQ", "lean_PHQ_plus_LIWC": "34 features",
         "lean_without_RE": "42 features", "ft_logit": "Adapter"}
INK, MUTED, ACCENT = "#152f46", "#526c83", "#007967"


def main():
    p = Paths()
    src = p.work / "additional_significance"
    pairs = pd.read_csv(src / "pairs.csv")
    meta = json.loads((src / "metadata.json").read_text())
    if pairs[["A", "B"]].values.tolist() != meta["pairs"] or len(pairs) != 5:
        raise ValueError("Expected all five comparisons in metadata order")
    labels = [f"{NAMES[a]} − {NAMES[b]}" for a, b in zip(pairs.A, pairs.B)]
    panels = [("pr", "PR-AUC", 3), ("roc", "ROC-AUC", 4),
              ("f1", "F1", 3), ("median_delay", "Median alarm delay (posts)", 2)]
    plt.rcParams.update({"font.size": 9.5, "text.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.9), sharey=True)
    fig.subplots_adjust(left=.20, right=.863, wspace=1.35, top=.793, bottom=.222, hspace=.63)
    fig.text(.035, .938, "Paired differences in full-history predictions", weight="bold", size=17)
    fig.text(.035, .891, f"Exploratory comparisons   /   {meta['n_users']} users   /   "
             f"{meta['repeats']} repeats of {meta['folds']}-fold CV   /   {meta['boot']:,} paired bootstrap draws",
             color=MUTED, size=10)
    y = np.arange(len(pairs))
    for ax, (metric, title, digits) in zip(axes.flat, panels):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
        ax.text(1.06, 1.07, "Δ  (Holm p)", transform=ax.transAxes, weight="bold")
        ax.set_yticks(y, labels)
        ax.tick_params(axis="y", length=0, pad=9, labelcolor=INK)
        ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=8.5)
        ax.spines[:].set_visible(False)
        ax.set_ylim(len(y) - .5, -.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe6eb", lw=.7)
        ax.axvline(0, lw=1.1, color="#8c9eae")
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=.06)
        for j, row in pairs.iterrows():
            d, ph = row[f"d_{metric}"], row[f"p_{metric}_holm"]
            colour = ACCENT if ph < .05 else MUTED
            ax.hlines(j, row[f"d_{metric}_lo"], row[f"d_{metric}_hi"], lw=1.7, color=colour)
            ax.scatter(d, j, color=colour, marker="D" if ph < .05 else "o", s=29, zorder=3)
            adj = f"{ph:.4f}" if ph < .005 else f"{ph:.3f}"
            ax.text(1.06, j, f"{d:+.{digits}f}  ({adj})", transform=ax.get_yaxis_transform(),
                    color=colour, weight="bold" if ph < .05 else "normal", va="center")
    fig.legend([Line2D([], [], color=c, marker=m) for c, m in [(ACCENT, "D"), (MUTED, "o")]],
               ["Holm p < 0.05", "Holm p ≥ 0.05"], loc="lower left", bbox_to_anchor=(.026, .112),
               frameon=False, ncol=2)
    fig.text(.035, .083, "Lines show pointwise 95% intervals. Holm adjustment covers five comparisons per metric. "
             "Negative delay differences indicate earlier alarms.", color=MUTED)
    fig.text(.035, .044, "34 features = PHQ + three LIWC categories. 42 features = the same set + four "
             "count-based LSM scores and their running means.", color=MUTED)
    p.figures_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(p.figures_dir / f"fig_additional_significance.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
