"""Generate LaTeX tables in paper/ from the aggregate result files.

    python script/paper/make_tables.py
"""
from functools import cache
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feature_cols import EXPERIMENTS_V2  # noqa: E402
from paths import Paths  # noqa: E402

P = Paths()
PAPER = P.paper_dir
CV = P.models_dir / "cv_all"
FIG = P.figures_dir

NAMES = {"only_PHQ": "PHQ", "only_OWN_LIWC": "LIWC (15 categories)", "only_LSM": "LSM (counts)",
         "only_LSMX_no_par": "LSM alignment", "only_BEHAVIOR": "Behaviour", "only_SIM": "Cosine similarity",
         "context_only": "Context only (control)", "lean_PHQ_plus_LIWC": "PHQ + 3 LIWC categories",
         "lean_without_RE": "PHQ + 3 LIWC + 4 LSM scores", "lean2_without_RE": "PHQ + 3 LIWC + LSM alignment",
         "mental_emb": "MentalRoBERTa, frozen", "ft_logit": "MentalRoBERTa, adapter-tuned", "tfidf_lr": "TF-IDF + logistic regression"}
GROUPS = ["only_PHQ", "only_OWN_LIWC", "only_LSM", "only_LSMX_no_par", "only_BEHAVIOR", "only_SIM", "context_only"]
COMBOS = ["lean_PHQ_plus_LIWC", "lean_without_RE", "lean2_without_RE", "mental_emb", "ft_logit", "tfidf_lr"]
SHORT = {"only_PHQ": "PHQ", "only_OWN_LIWC": "LIWC", "only_LSM": "LSM (counts)", "only_LSMX_no_par": "LSM alignment",
         "only_BEHAVIOR": "Behaviour", "only_SIM": "Cosine sim.", "context_only": "Context only",
         "lean_PHQ_plus_LIWC": "PHQ + 3 LIWC", "lean_without_RE": "PHQ + 3 LIWC + 4 LSM", "lean2_without_RE": "74 feat.",
         "mental_emb": "MentalRoBERTa frozen", "ft_logit": "MentalRoBERTa adapter", "tfidf_lr": "TF-IDF",
         "ft_logit_plus_lean2_without_RE": "Adapter + 74 feat.", "mental_plus_lean2_without_RE": "Frozen + 74 feat."}


@cache
def _csv(path, index_col=None):
    """Load each aggregate only when a table needs it."""
    return pd.read_csv(path, index_col=index_col)


def f3(x):
    return f"{x:.3f}"[1:] if x < 1 else f"{x:.3f}"


def ci(c, m):
    r = _csv(CV / "summary.csv", "config").loc[c]
    return f"{f3(r[m])} [{f3(r[m + '_lo'])}, {f3(r[m + '_hi'])}]"


def auc(c, n):
    curves = _csv(FIG / "groups_curves.csv")
    return curves[(curves.config == c) & (curves.metric == "auc") & (curves.n == n)]["mean"].iloc[0]


def rec(c, n):
    curves = _csv(FIG / "groups_curves.csv")
    return curves[(curves.config == c) & (curves.metric == "recall") & (curves.n == n)]["mean"].iloc[0]


def results():
    summary = _csv(CV / "summary.csv", "config")
    rule = _csv(FIG / "error_rule_baseline.csv").iloc[0]
    rows = [r"\toprule", r"Configuration & \#feat. & ROC-AUC & PR-AUC & AUC@10 & F1 & F$_{\mathrm{lat}}$ \\", r"\midrule",
            r"\multicolumn{7}{l}{\textit{Single feature groups (plus three context features)}} \\"]
    for c in GROUPS:
        rows.append(f"{NAMES[c]} & {len(EXPERIMENTS_V2[c])} & {ci(c, 'roc')} & {ci(c, 'pr')} & {f3(summary.loc[c, 'auc10'])} & "
                    f"{f3(summary.loc[c, 'f1'])} & {f3(summary.loc[c, 'f_latency'])} \\\\")
    rows += [r"\midrule", r"\multicolumn{7}{l}{\textit{Combinations and reference systems}} \\"]
    for c in COMBOS:
        nf = "--" if c == "tfidf_lr" else {"mental_emb": "771", "ft_logit": "4"}.get(c, str(len(EXPERIMENTS_V2[c])))
        rows.append(f"{NAMES[c]} & {nf} & {ci(c, 'roc')} & {ci(c, 'pr')} & {f3(summary.loc[c, 'auc10'])} & "
                    f"{f3(summary.loc[c, 'f1'])} & {f3(summary.loc[c, 'f_latency'])} \\\\")
    rows.append(f"First self-report phrase (no learning) & -- & {f3(rule['roc'])} & {f3(rule['pr'])} & {f3(rule['auc10'])} & "
                f"{f3(rule['f1'])} & {f3(rule['f_latency'])} \\\\")
    rows.append(r"\bottomrule")
    return "\n".join(rows)


def early():
    delay = _csv(FIG / "groups_delay.csv", "config")
    rule = _csv(FIG / "error_rule_baseline.csv").iloc[0]
    rows = [r"\toprule", r"Configuration & AUC@1 & AUC@10 & Flagged $\leq$10 & Precision & Median delay [Q1--Q3] \\", r"\midrule"]
    for c in GROUPS + ["lean_PHQ_plus_LIWC", "mental_emb", "ft_logit", "tfidf_lr"]:
        d = delay.loc[c]
        rows.append(f"{SHORT[c]} & {f3(auc(c, 1))} & {f3(auc(c, 10))} & {f3(rec(c, 10))} & {f3(d.precision)} & "
                    f"{d.median_delay:.1f} [{d.delay_q1:.0f}--{d.delay_q3:.0f}] \\\\")
    rows.append(f"First self-report phrase & -- & {f3(rule['auc10'])} & -- & {f3(rule['precision'])} & "
                f"{rule['median_delay']:.0f} [--] \\\\")
    rows.append(r"\bottomrule")
    return "\n".join(rows)


def errs():
    errors = _csv(FIG / "groups_errors.csv", "config")
    rows = [r"\toprule", r"& & & \multicolumn{3}{c}{False negatives} & \multicolumn{2}{c}{False positives} & \multicolumn{2}{c}{Recall by self-report} \\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            r"Configuration & FN & FP & Posts & MH & SR & Posts & SR & with & without \\", r"\midrule"]
    for c in ["only_PHQ", "only_OWN_LIWC", "only_LSM", "only_LSMX_no_par", "only_BEHAVIOR", "lean_PHQ_plus_LIWC", "ft_logit", "tfidf_lr"]:
        e = errors.loc[c]
        rows.append(f"{SHORT[c]} & {int(e.FN)} & {int(e.FP)} & {e.FN_median_posts:.0f} & {e.FN_share_mental_health * 100:.1f}\\% & {e.FN_self_report * 100:.0f}\\% & "
                    f"{e.FP_median_posts:.0f} & {e.FP_self_report * 100:.0f}\\% & {e.recall_with_self_report:.2f} & "
                    f"{e.recall_without_self_report:.2f} \\\\")
    rows.append(r"\bottomrule")
    return "\n".join(rows)


def sd(x):
    return f"{x:+.3f}".replace("0.", ".", 1).replace("-", "$-$")


def pval(p):
    if p >= 0.9995:
        return "1"
    return "$<$.001" if p < 0.001 else f"{p:.3f}"[1:]


def pairtable():
    pairs = _csv(CV / "pairs.csv")
    rows = [r"\toprule",
            r"Fam. & A $-$ B & $\Delta$ROC & Holm & NB & DeLong & $\Delta$PR & Holm & NB & $\Delta$F1 & Holm & McNemar \\", r"\midrule"]
    for _, r in pairs.iterrows():
        a, b = SHORT[r.A], SHORT[r.B]
        rows.append(f"{int(r.family)} & {a} $-$ {b} & {sd(r.d_roc)} & {pval(r.p_roc_holm)} & {pval(r.nb_p_roc)} & "
                    f"{pval(r.delong_p_median)} & {sd(r.d_pr)} & {pval(r.p_pr_holm)} & {pval(r.nb_p_pr)} & "
                    f"{sd(r.d_f1)} & {pval(r.p_f1_holm)} & {pval(r.mcnemar_p_median)} \\\\")
    rows.append(r"\bottomrule")
    return "\n".join(rows)


def followup_dir(name):
    folder = P.work / name
    meta = json.loads((folder / "metadata.json").read_text())
    if (meta["repeats"], meta["folds"], meta["boot"], meta["cv_seed"]) != (3, 5, 2000, 2025):
        raise ValueError(f"Check the paper's sampling protocol against {folder}")
    return folder


def rq3_pairs():
    # The original 22 comparisons in tab_pairs keep their original adjustments.
    pairs = _csv(followup_dir("additional_significance") / "pairs.csv")
    names = {"lean_PHQ_plus_LIWC": "34", "lean_without_RE": "42", "only_PHQ": "PHQ", "ft_logit": "Adapter"}
    expected = [("34", "PHQ"), ("42", "34"), ("42", "PHQ"), ("Adapter", "PHQ"), ("Adapter", "42")]
    indexed = {(names[r.A], names[r.B]): r for r in pairs.itertuples()}
    if (len(pairs) != 5 or set(indexed) != set(expected) or not pairs.family.eq(4).all()
            or not pairs.repeats.eq(3).all()):
        raise ValueError("Expected the five exploratory RQ3 contrasts")
    for a, b in expected:
        yield f"{a} $-$ {b}", indexed[a, b]


def adjusted(p):
    return f"{p:.4f}"[1:] if p < 0.005 else pval(p)


def keytable():
    rows = [r"\toprule", r"A $-$ B & $\Delta$PR & $\Delta$F1 & $\Delta$Delay \\", r"\midrule"]
    for pair, r in rq3_pairs():
        delay = f"{r.d_median_delay:+.2f}".replace("-", "$-$")
        rows.append(f"{pair} & {sd(r.d_pr)} ({adjusted(r.p_pr_holm)}) & {sd(r.d_f1)} ({adjusted(r.p_f1_holm)}) & "
                    f"{delay} ({adjusted(r.p_median_delay_holm)}) " + r"\\")
    return "\n".join(rows + [r"\bottomrule"])


def effect_ci(row, metric):
    values = [sd(getattr(row, metric + suffix)) for suffix in ("", "_lo", "_hi")]
    return f"{values[0]} [{values[1]}, {values[2]}]"


def rq3_details():
    rows = [r"\toprule",
            r"A $-$ B & $\Delta$ROC & Holm & NB & $\Delta$PR [95\% CI] & Raw & Holm & NB & "
            r"$\Delta F_{\mathrm{lat}}$ [95\% CI] & Holm \\", r"\midrule"]
    for pair, r in rq3_pairs():
        roc = f"{r.d_roc:+.4f}".replace("0.", ".").replace("-", "$-$")
        rows.append(f"{pair} & {roc} & {adjusted(r.p_roc_holm)} & {pval(r.nb_p_roc)} & "
                    f"{effect_ci(r, 'd_pr')} & {pval(r.p_pr)} & {adjusted(r.p_pr_holm)} & {pval(r.nb_p_pr)} & "
                    f"{effect_ci(r, 'd_f_latency')} & {adjusted(r.p_f_latency_holm)} " + r"\\")
    return "\n".join(rows + [r"\bottomrule"])


def pre_match():
    folder = followup_dir("pre_disclosure")
    timing = _csv(folder / "timing.csv").set_index(["config", "pattern", "label"], verify_integrity=True)
    summary = _csv(folder / "summary.csv").set_index(["config", "pattern", "view"], verify_integrity=True)
    rows = [r"\toprule", r"& & \multicolumn{5}{c}{Original pattern} & \multicolumn{2}{c}{Expanded pattern} \\",
            r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}",
            r"Model & Full F1 & Early / 83 & Recall & FPR & F1 & $\Delta$F1 [95\% CI] & Early / 92 & F1 \\",
            r"\midrule"]
    for c in GROUPS + COMBOS:
        full = summary.loc[c, "original", "full"]
        pre = summary.loc[c, "original", "pre_match"]
        diff = summary.loc[c, "original", "pre_minus_full"]
        expanded = summary.loc[c, "expanded", "pre_match"]
        early, broad = [timing.loc[c, p, 1] for p in ("original", "expanded")]
        if ((early.n_matched, broad.n_matched) != (83, 92)
                or any((r.n_positive, r.n_control) != (102, 789) for r in (full, pre, expanded))
                or abs(pre.f1 - full.f1 - diff.f1) > 1e-6
                or abs(full.f1 - _csv(CV / "summary.csv", "config").loc[c, "f1"]) > 1e-6):
            raise ValueError(f"Inconsistent pre-match results for {c}")
        if c == COMBOS[0]:
            rows.append(r"\midrule")
        name = {"mental_emb": "Frozen encoder", "ft_logit": "Adapter"}.get(c, SHORT[c])
        rows.append(f"{name} & {f3(full.f1)} & {early.majority_before:.0f} & {pre.recall:.1%} & {pre.fpr:.2%} & "
                    f"{f3(pre.f1)} & {effect_ci(diff, 'f1')} & {broad.majority_before:.0f} & {f3(expanded.f1)} "
                    .replace("%", r"\%") + r"\\")
    return "\n".join(rows + [r"\bottomrule"])


def pre_horizons():
    data = _csv(followup_dir("pre_disclosure") / "horizons.csv")
    points = data[(data.config == "ft_logit") & (data.pattern == "original") & (data.view == "at_n")]
    if list(points.n) != [1, 5, 10, 20, 50, 100]:
        raise ValueError("Expected six pre-match horizons for the adapter")
    rows = [r"\toprule", r"$n$ & Pos. & Ctrl. & ROC & PR & Recall & FPR \\", r"\midrule"]
    for r in points.itertuples():
        rows.append(f"{r.n:.0f} & {r.n_positive} & {r.n_control} & {f3(r.roc)} & {f3(r.pr)} & "
                    f"{r.recall:.1%} & {r.fpr:.2%} ".replace("%", r"\%") + r"\\")
    return "\n".join(rows + [r"\bottomrule"])


def lengthtable():
    d = _csv(FIG / "groups_length_bins.csv")
    bins = ["<100", "100-499", ">=500"]
    n = d[d.config == "only_PHQ"].set_index("posts")

    def lab(b):
        return b.replace(">=", "$\\geq$").replace("<", "$<$").replace("-", "--") + f" ({int(n.loc[b, 'n_depressed'])}/{int(n.loc[b, 'n_control'])})"

    rows = [r"\toprule", "Posts & " + " & ".join(lab(b) for b in bins) + " \\\\", r"\midrule"]
    for c in ["only_PHQ", "only_OWN_LIWC", "only_LSM", "only_LSMX_no_par", "only_BEHAVIOR", "lean_PHQ_plus_LIWC", "mental_emb",
              "ft_logit", "tfidf_lr"]:
        x = d[d.config == c].set_index("posts")
        name = {"mental_emb": "Frozen encoder", "ft_logit": "Adapter"}.get(c, SHORT[c])
        rows.append(f"{name} & " + " & ".join(f"{f3(x.loc[b, 'recall'])} ({f3(x.loc[b, 'false_alarm_rate'])})" for b in bins) + " \\\\")
    rows.append(r"\bottomrule")
    return "\n".join(rows)


def lsmtable():
    s = _csv(FIG / "lsm_ablation.csv", "config")
    p = _csv(FIG / "lsm_ablation_pairs.csv")
    pairs = _csv(CV / "pairs.csv")
    names = {"context_only": "Context only (control)", "only_LSM_function": "Function-word score (counts)",
             "only_LSMX_function": "Function-word score (rates)", "only_LSM_pronoun": "Four pronoun scores",
             "only_LSM_content": "Five content and emotion scores", "only_LSM": "All ten scores (counts)"}
    order = ["context_only", "only_LSM_function", "only_LSMX_function", "only_LSM_pronoun", "only_LSM_content", "only_LSM"]
    rows = [r"\toprule", r"Configuration & \#feat. & ROC-AUC & PR-AUC & F1 & $\Delta$PR vs control & $\Delta$PR vs all ten \\",
            r"\midrule"]

    def cell(a, b):
        d = p[(p.A == a) & (p.B == b)]
        if not len(d):
            return "--"
        hp = d.p_pr_holm.iloc[0]
        return f"{sd(d.d_pr.iloc[0])} ({f'{hp:.4f}'[1:] if hp < 0.01 else pval(hp)})"

    main = pairs[(pairs.A == "only_LSM") & (pairs.B == "context_only")].iloc[0]
    for c in order:
        r = s.loc[c]
        vs_ctl = cell(c, "context_only")
        if c == "only_LSM":
            vs_ctl = f"{sd(main.d_pr)} ({pval(main.p_pr_holm)})$^\\dagger$"
        rows.append(f"{names[c]} & {int(r.n_features)} & {_ci(r, 'roc')} & "
                    f"{_ci(r, 'pr')} & {f3(r.f1)} & {vs_ctl} & {cell(c, 'only_LSM')} \\\\")
    rows.append(r"\bottomrule")
    return "\n".join(rows)


def _ci(r, m):
    return f"{f3(r[m])} [{f3(r[m + '_lo'])}, {f3(r[m + '_hi'])}]"


SPECS = {"tab_results": "lrccccc", "tab_early": "lccccc", "tab_errors": "lccccccccc", "tab_pairs": "llrcccrccrcc",
         "tab_key": "lccc", "tab_length": "lccc", "tab_lsm": "lrccccc", "tab_rq3": "lrrrrrrrrr",
         "tab_pre_match": "lrrrrrcrr", "tab_pre_horizons": "rrrrrrr"}


if __name__ == "__main__":
    for name, text in (("tab_results", results()), ("tab_early", early()), ("tab_errors", errs()),
                       ("tab_pairs", pairtable()), ("tab_key", keytable()), ("tab_length", lengthtable()),
                       ("tab_lsm", lsmtable()), ("tab_rq3", rq3_details()), ("tab_pre_match", pre_match()),
                       ("tab_pre_horizons", pre_horizons())):
        body = "\\begin{tabular}{" + SPECS[name] + "}\n" + text + "\n\\end{tabular}\n"
        (PAPER / f"{name}.tex").write_text(body, encoding="utf-8")
        print("wrote", name)
