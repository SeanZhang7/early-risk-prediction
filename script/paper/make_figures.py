"""Build the paper figures from docs/figures/ and Results/v2/pre_disclosure/.

    python script/paper/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
FIG = ROOT / "docs" / "figures"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

LABELS = {"only_PHQ": "PHQ", "only_OWN_LIWC": "LIWC", "only_LSM": "LSM (counts)", "only_LSMX_no_par": "LSM alignment",
          "only_BEHAVIOR": "Behaviour", "only_SIM": "Cosine sim.", "context_only": "Context only",
          "lean_PHQ_plus_LIWC": "PHQ + 3 LIWC", "mental_emb": "MentalRoBERTa frozen", "ft_logit": "MentalRoBERTa adapter",
          "tfidf_lr": "TF-IDF"}
COLORS = {"context_only": "#7f7f7f", "only_PHQ": "#1f77b4", "only_OWN_LIWC": "#2ca02c", "only_LSM": "#d62728",
          "only_LSMX_no_par": "#9467bd", "only_SIM": "#8c564b", "only_BEHAVIOR": "#e377c2",
          "lean_PHQ_plus_LIWC": "#17becf", "mental_emb": "#ff7f0e", "ft_logit": "#000000", "tfidf_lr": "#7fc97f"}
REFS = {"lean_PHQ_plus_LIWC", "mental_emb", "ft_logit", "tfidf_lr"}


def fig_curves():
    cur = pd.read_csv(FIG / "groups_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35))
    titles = {"auc": "AUC after $n$ posts", "recall": "Depressed users flagged within $n$ posts",
              "fpr": "Control users flagged within $n$ posts"}
    for ax, metric in zip(axes, ("auc", "recall", "fpr")):
        for name, label in LABELS.items():
            d = cur[(cur.config == name) & (cur.metric == metric)]
            ax.plot(d["n"], d["mean"], "--" if name in REFS else "-", marker="o", ms=2, lw=1, color=COLORS[name],
                    label=label)
            ax.fill_between(d["n"], d["lo"], d["hi"], color=COLORS[name], alpha=0.07, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("posts read ($n$)")
        ax.set_title(titles[metric])
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].axhline(0.5, color="grey", lw=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.12),
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout()
    fig.savefig(PAPER / "fig_curves.pdf", bbox_inches="tight")
    plt.close(fig)


SHORT = {"only_PHQ": "PHQ", "only_OWN_LIWC": "LIWC", "only_LSM": "LSM", "only_LSMX_no_par": "LSM-al.",
         "only_BEHAVIOR": "Beh.", "lean_PHQ_plus_LIWC": "PHQ+L", "ft_logit": "Adapter", "tfidf_lr": "TF-IDF"}


def fig_errors():
    prof = pd.read_csv(FIG / "groups_errors.csv").set_index("config")
    order = list(SHORT)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw={"width_ratios": [1.0, 1.05, 1.05], "wspace": 0.55})
    y = np.arange(len(order))
    axes[0].barh(y - 0.2, prof.loc[order, "FN"], 0.4, color="#c0504d", label="false negatives (of 102)")
    axes[0].barh(y + 0.2, prof.loc[order, "FP"], 0.4, color="#3b6ea5", label="false positives (of 789)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[c] for c in order])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("users")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=6)
    axes[0].set_title("Misclassified users")
    for ax, kind in zip(axes[1:], ("fn", "fp")):
        m = pd.read_csv(FIG / f"groups_overlap_{kind}.csv", index_col=0).loc[order, order]
        im = ax.imshow(m.to_numpy(), vmin=0, vmax=1, cmap="Blues")
        for i in range(len(order)):
            for j in range(len(order)):
                if i != j:
                    ax.text(j, i, f"{m.iat[i, j]:.2f}"[1:], ha="center", va="center", fontsize=4.5,
                            color="white" if m.iat[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([SHORT[c] for c in order], rotation=50, ha="right")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([SHORT[c] for c in order])
        ax.set_title("Overlap of false negatives" if kind == "fn" else "Overlap of false positives")
    fig.colorbar(im, ax=list(axes[1:]), fraction=0.025, pad=0.02, aspect=25).set_label("Jaccard index")
    fig.savefig(PAPER / "fig_errors.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_timing():
    """Partition first alarms over the same matched users and all three repeats."""
    folder = ROOT / "Results" / "v2" / "pre_disclosure"
    repeats = json.loads((folder / "metadata.json").read_text())["repeats"]
    data = pd.read_csv(folder / "timing.csv")
    matched = data.query("pattern == 'original' and label == 1").set_index("config", verify_integrity=True)
    labels = {
        "only_PHQ": "PHQ", "only_OWN_LIWC": "LIWC", "only_LSM": "LSM (counts)",
        "only_LSMX_no_par": "LSM alignment", "only_BEHAVIOR": "Behaviour",
        "only_SIM": "Cosine similarity", "context_only": "Context only",
        "lean_PHQ_plus_LIWC": "PHQ + 3 LIWC (34)", "lean_without_RE": "PHQ + LIWC + LSM (42)",
        "lean2_without_RE": "PHQ + LIWC + align. (74)", "mental_emb": "Frozen encoder",
        "ft_logit": "Adapter", "tfidf_lr": "TF-IDF",
    }
    if repeats != 3 or set(matched.index) != set(labels) or not matched.n_matched.eq(83).all():
        raise ValueError("Expected the original 83 matched positive users in three repeats for all 13 models")
    fields = ["mean_before", "mean_on", "mean_after", "mean_no_alarm"]
    totals = matched.loc[list(labels), fields].to_numpy() * repeats
    counts = np.rint(totals).astype(int)
    if not np.allclose(totals, counts, atol=1e-4, rtol=0) or not (counts.sum(axis=1) == 249).all():
        raise ValueError("Alarm categories must partition all 249 evaluations")

    fig, ax = plt.subplots(figsize=(7.1, 2.73))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_axis_off()
    ax.set_xlim(-144, 449)
    ax.set_ylim(13.25, -1.8)
    y = np.arange(len(labels)) + np.repeat([0, .35, .70], [7, 3, 3])
    style = dict(va="center", fontsize=8.4, color="#183246")
    ax.text(-143, -1.25, "Model", weight="bold", **style)
    ax.text(0, -1.25, "First alarm relative to the first match", weight="bold", **style)
    for row, name in zip(y, labels.values()):
        ax.text(-143, row, name, **style)
    for line in (-.61, 6.675, 10.025):
        ax.axhline(line, color="#b5c5cf", lw=.5)
    start = np.zeros(len(y))
    for values, title, colour, centre, offset in zip(counts.T, ["Before", "On", "After", "None"],
                                                    ["#176e71", "#de9129", "#6486b1", "#dce4eb"],
                                                    [279, 326, 370, 421], [21, 10, 16, 16]):
        ax.barh(y, values, left=start, height=.66, color=colour)
        start += values
        ax.scatter(centre - offset, -1.25, color=colour, marker="s", s=24, linewidths=0)
        ax.text(centre - offset + 6, -1.25, title, weight="bold", **style)
        for row, value in zip(y, values):
            ax.text(centre, row, str(value), ha="center", **style)
    fig.savefig(PAPER / "fig_timing.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    fig_curves()
    fig_errors()
    fig_timing()
    print("saved")
