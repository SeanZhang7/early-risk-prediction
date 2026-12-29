"""Plot the original-rule analysis from the default aggregate CSVs. No user data required.

    python script/docs/plot_pre_disclosure.py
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
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import Paths


LABELS = {
    "ft_logit": "MentalRoBERTa adapter",
    "mental_emb": "Frozen MentalRoBERTa",
    "tfidf_lr": "TF-IDF",
    "lean_PHQ_plus_LIWC": "PHQ + LIWC",
    "lean_without_RE": "PHQ + LIWC + LSM (42)",
    "lean2_without_RE": "PHQ + LIWC + alignment (74)",
    "only_PHQ": "PHQ",
    "only_OWN_LIWC": "LIWC",
    "only_LSM": "LSM counts",
    "only_LSMX_no_par": "LSM alignment",
    "only_BEHAVIOR": "Behaviour",
    "only_SIM": "Cosine similarity",
    "context_only": "Context only",
}
INK, TEAL, GREY, GRID = "#152f46", "#007967", "#576f85", "#d8e1e6"


def main():
    p = Paths()
    src = p.work / "pre_disclosure"
    meta = json.loads((src / "metadata.json").read_text())
    if set(meta["configs"]) != set(LABELS) or meta["repeats"] != 3 or not meta["boot"]:
        raise ValueError("Regenerate the default three-repeat analysis with bootstrap intervals first.")
    summary = pd.read_csv(src / "summary.csv").query("pattern == 'original'")
    timing = pd.read_csv(src / "timing.csv").query("pattern == 'original' and label == 1").set_index("config")
    full = summary.query("view == 'full' and config != 'first_match_rule'").set_index("config")
    pre = summary.query("view == 'pre_match'").set_index("config").sort_values("f1", ascending=False)
    full, timing = full.loc[pre.index], timing.loc[pre.index]
    if not (pre.index.is_unique and set(pre.index) == set(LABELS) and timing.n_matched.nunique() == 1
            and timing.index.equals(pre.index) and full.index.equals(pre.index)):
        raise ValueError("Inconsistent aggregate records")
    n_match = int(timing.n_matched.iloc[0])
    n = int(pre.n_positive.iloc[0] + pre.n_control.iloc[0])
    y = np.arange(len(pre))
    plt.rcParams.update({"font.size": 10, "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12, 6.65))
    a = fig.add_axes([.255, .19, .252, .632])
    b = fig.add_axes([.571, .19, .163, .632])
    fig.text(.035, .935, "Alarms before the first self-report match", weight="bold", size=17)
    fig.text(.035, .893, f"Original rule   /   {n} users   /   {n_match} label-positive users with a match"
             "   /   3 repeats of 5-fold cross-validation", color=GREY)
    for x, text in [(.035, "Model"), (.255, "F1 score"), (.571, "Early alarms"), (.827, "Recall"), (.91, "FPR")]:
        fig.text(x, .844, text, weight="bold")
    for ax in (a, b):
        ax.set_ylim(len(y) - .5, -.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.65)
        ax.tick_params(axis="x", colors=GREY, length=0, labelsize=9)
    a.set_xlim(.1, .85)
    a.set_xticks([.2, .4, .6, .8])
    a.hlines(y, pre.f1, full.f1, color="#95a9b7", lw=2)
    a.scatter(full.f1, y, s=32, facecolors="white", edgecolors=INK, lw=1.3, zorder=3, label="Full history")
    a.scatter(pre.f1, y, s=35, color=TEAL, zorder=3, label="Before first match")
    b.set_xlim(.15, .75)
    b.set_xticks([.2, .4, .6])
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.hlines(y, timing.majority_before_rate_lo, timing.majority_before_rate_hi, color=GREY, lw=1.6)
    b.scatter(timing.majority_before_rate, y, s=29, color=INK, zorder=3)
    for j, name in enumerate(pre.index):
        row_y = .19 + .632 * (1 - (j + .5) / len(y))
        fig.text(.035, row_y, LABELS[name], va="center", size=9.6)
        fig.text(.755, row_y, f"{int(timing.loc[name, 'majority_before'])}/{n_match}", va="center")
        fig.text(.879, row_y, f"{pre.loc[name, 'recall']:.1%}", va="center", ha="right", color=TEAL)
        fig.text(.953, row_y, f"{pre.loc[name, 'fpr']:.2%}", va="center", ha="right", color=TEAL)
    fig.legend(*a.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.023, .097),
               ncol=2, frameon=False, handletextpad=.25, columnspacing=1.4)
    fig.add_artist(Line2D([.035, .964], [.095, .095], transform=fig.transFigure, lw=.8, color=GRID))
    fig.text(.035, .062, "Early alarms occurred strictly before the first match in at least two repeats. "
             "Bars show 95% user bootstrap intervals.", fontsize=9, color=GREY)
    fig.text(.035, .033, "Recall and false-positive rate (FPR) use truncated histories for both classes. "
             "Users without a match retain all posts.", fontsize=9, color=GREY)
    p.figures_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(p.figures_dir / f"fig_pre_disclosure.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
