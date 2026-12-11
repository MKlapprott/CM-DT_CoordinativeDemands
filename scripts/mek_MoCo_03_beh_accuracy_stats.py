#!/usr/bin/env python3
"""
05_accuracy_stats.py  -  accuracy of the story questions (dual-speaker paradigm), cleaned-up version of the notebook.

Reads the PsychoPy csv of every participant (<PATHBEH>/<sub>/beh/*.csv), builds one trial table and runs the
same kind of analysis as 04_group_stats.py (colours, tables, report, stars). Lap times are NOT used: in particular
no question is dropped any more because its lap time was missing or out of range.

Groups with story questions: 1 = single task (cognitive), 3 = dual task easy, 4 = dual task difficult
(group 2 = motor single task has no questions).

Outputs in <OUTDIR>: accuracy_trials.csv, accuracy_participants.csv, table_acc_*.csv, stats_report_accuracy.txt, fig_acc_*.png

Analyses
  1  descriptives + boxplot (participant dots) with significance stars
  2  main effect of group on the participant accuracy: one-way ANOVA table + Tukey HSD post-hoc;
     sensitivity analysis as in the notebook: Kruskal-Wallis + Mann-Whitney U with Holm correction
  3  accuracy per question (difficulty of the 15 questions) and development over the questions (participant slopes)
  4  cognitive-motor interference on the cognitive level: accuracy cost of the dual-task groups relative to group 1

Exclusion: participants below MIN_STORY_ACC (default 30 %) are removed from the accuracy analysis here; because 09 reads
accuracy_participants.csv, they are also missing from the accuracy correlations. All other analyses are unaffected.

Usage:  python 05_accuracy_stats.py [path-to-sourcedata]
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# =============================================================================== settings
PATHBEH = Path(r"MAINPATH/sourcedata")
OUTDIR = Path(r"MAINPATH/derivatives/beh/accuracy_python")

GROUP_LABELS = {1: "Single task", 3: "Dual task easy", 4: "Dual task difficult"}
group_colors = {
    "1": "#0072B2",  # Single task (cognitive only)
    "3": "#E69F00",  # Dual task easy
    "4": "#D55E00",  # Dual task difficult
}
REF_GROUP = 1                 # reference for the dual-task cost
N_QUESTIONS = 15
MIN_VALID = 10                # a participant needs >= this many valid answers
MIN_FOR_SLOPE = 8             # >= this many valid answers for a slope over the questions
N_BOOT = 5000
SEED = 1
ALPHA = 0.05
MIN_STORY_ACC = 0.40          # participants with accuracy BELOW this value are excluded from this analysis (and, because 09 reads
                              # accuracy_participants.csv, from the accuracy correlations). None = nobody excluded.
EXCL_NOTE = ""                # filled in main(): who was excluded


# =============================================================================== data
def num(series):
    """PsychoPy writes some values as '[1]' -> numeric."""
    return pd.to_numeric(series.astype(str).str.strip("[] "), errors="coerce")


def load_trials(root):
    """One row per participant x question (15 per participant), same row logic as the notebook:
    questions 1-14 = rows 2-15 of mouse_rep.*, question 15 = the last response, which PsychoPy stores in
    mouse_rep_last.* (row 17 for group 1, row 18 for groups 3/4)."""
    rows, log = [], []
    for sub_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        csvs = sorted((sub_dir / "beh").glob("*.csv"))
        entry = dict(folder=sub_dir.name, participant="", group=np.nan, status="", n_valid=np.nan)
        if not csvs:
            entry["status"] = "skipped: no csv"
            log.append(entry); continue
        if len(csvs) > 1:
            entry["status"] = f"note: {len(csvs)} csv files, first one used"
        try:
            df = pd.read_csv(csvs[0])
            pid = str(df.loc[0, "participant"])
            cond = int(float(df.loc[0, "condition"]))
            entry.update(participant=pid, group=cond)
            if cond not in GROUP_LABELS:
                entry["status"] = (entry["status"] + "; " if entry["status"] else "") + "skipped: group without questions"
                log.append(entry); continue
            last_row = 17 if cond == 1 else 18
            sel = df.loc[2:2 + N_QUESTIONS - 1]
            corr = np.array(num(sel["mouse_rep.corr"]), dtype=float)
            rt = np.array(num(sel["mouse_rep.time"]), dtype=float)
            corr[-1] = num(pd.Series([df.loc[last_row, "mouse_rep_last.corr"]])).iloc[0]
            rt[-1] = num(pd.Series([df.loc[last_row, "mouse_rep_last.time"]])).iloc[0]
            if len(corr) != N_QUESTIONS:
                raise ValueError(f"{len(corr)} question rows instead of {N_QUESTIONS}")
            corr[~np.isin(corr, [0, 1])] = np.nan                  # anything else = no valid answer
            entry["n_valid"] = int(np.isfinite(corr).sum())
            entry["status"] = (entry["status"] + "; " if entry["status"] else "") + "ok"
            for q in range(N_QUESTIONS):
                rows.append(dict(subject=pid, folder=sub_dir.name, group=cond, question=q + 1,
                                 correct=corr[q], resp_time=rt[q]))
        except Exception as e:
            entry["status"] = f"FAILED: {e}"
        log.append(entry)
    return pd.DataFrame(rows), pd.DataFrame(log)


# =============================================================================== helpers (as in 04_group_stats.py)
def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp if sp > 0 else np.nan


def fmt_p(p):
    return "" if pd.isna(p) else ("<.001" if p < 0.001 else f"{p:.3f}".lstrip("0"))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def glabel(g):
    return GROUP_LABELS.get(g, str(g))


def palette():
    return {GROUP_LABELS[g]: group_colors[str(g)] for g in sorted(GROUP_LABELS)}


def anova_table(samples):
    k, N = len(samples), sum(len(s) for s in samples)
    allv = np.concatenate(samples)
    grand = allv.mean()
    ssb = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
    ssw = sum(((s - s.mean()) ** 2).sum() for s in samples)
    dfb, dfw = k - 1, N - k
    msb, msw = ssb / dfb, ssw / dfw
    F = msb / msw
    return dict(SS_group=ssb, df_group=dfb, MS_group=msb, SS_resid=ssw, df_resid=dfw, MS_resid=msw,
                F=F, p=stats.f.sf(F, dfb, dfw), partial_eta2=ssb / (ssb + ssw), N=N)


def tukey_pairs(groups):
    keys = sorted(groups)
    res = stats.tukey_hsd(*[groups[k] for k in keys])
    ci = res.confidence_interval(0.95)
    rows = []
    for i, j in combinations(range(len(keys)), 2):
        a, b = groups[keys[i]], groups[keys[j]]
        rows.append(dict(group_a=glabel(keys[i]), group_b=glabel(keys[j]), n_a=len(a), n_b=len(b),
                         mean_a=a.mean(), mean_b=b.mean(), mean_diff=res.statistic[i, j],
                         ci_low=ci.low[i, j], ci_high=ci.high[i, j], p_tukey=res.pvalue[i, j],
                         cohens_d=cohens_d(a, b)))
    return rows


def draw_brackets(ax, items, y_base, step):
    top = y_base
    for lvl, (x1, x2, p) in enumerate(sorted(items, key=lambda t: abs(t[1] - t[0]))):
        y = y_base + step * (lvl + 1)
        ax.plot([x1, x1, x2, x2], [y - step * 0.25, y, y, y - step * 0.25], color="k", lw=0.8, clip_on=False)
        ax.text((x1 + x2) / 2, y, stars(p), ha="center", va="bottom", fontsize=9)
        top = y + step * 0.7
    return top


# =============================================================================== analyses
def part_group_effect(part, out):
    pal = palette()
    desc = (part.groupby("group")["accuracy"].agg(N="count", mean="mean", SD="std", median="median",
                                                    q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
            .reset_index())
    desc["group"] = desc["group"].map(glabel)
    desc.to_csv(out / "table_acc_descriptives.csv", index=False, float_format="%.4g")

    groups = {g: x["accuracy"].values for g, x in part.groupby("group")}
    anova = pd.DataFrame([anova_table(list(groups.values()))])
    post = pd.DataFrame(tukey_pairs(groups))
    anova.to_csv(out / "table_acc_anova_group.csv", index=False, float_format="%.4g")
    post.to_csv(out / "table_acc_posthoc_tukey.csv", index=False, float_format="%.4g")

    # sensitivity: Kruskal-Wallis + Mann-Whitney U (Holm), as in the notebook
    H, pk = stats.kruskal(*groups.values())
    pairs = list(combinations(sorted(groups), 2))
    raw = [stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided").pvalue for a, b in pairs]
    adj = holm(raw)
    nonpar = pd.DataFrame([dict(test="Kruskal-Wallis", comparison="all groups", statistic=H, p=pk, p_holm=np.nan)] +
                          [dict(test="Mann-Whitney U", comparison=f"{glabel(a)} vs {glabel(b)}",
                                statistic=stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided").statistic,
                                p=r, p_holm=h) for (a, b), r, h in zip(pairs, raw, adj)])
    nonpar.to_csv(out / "table_acc_nonparametric.csv", index=False, float_format="%.4g")

    # ANOVA assumptions: normality (Shapiro-Wilk per group and on the residuals), homogeneity of variances
    # (Levene, median-centred = Brown-Forsythe), plus Welch's ANOVA as a robust alternative
    global ASSUMP_TXT
    vals = list(groups.values())
    resid = np.concatenate([v - v.mean() for v in vals])
    rows = [dict(test=f"Shapiro-Wilk, {glabel(g)}", statistic=stats.shapiro(v).statistic, p=stats.shapiro(v).pvalue)
            for g, v in groups.items()]
    rows.append(dict(test="Shapiro-Wilk, ANOVA residuals", statistic=stats.shapiro(resid).statistic,
                     p=stats.shapiro(resid).pvalue))
    lev = stats.levene(*vals, center="median")
    rows.append(dict(test="Levene (median-centred)", statistic=lev.statistic, p=lev.pvalue))
    k = len(vals); n = np.array([len(v) for v in vals]); m = np.array([v.mean() for v in vals])
    w = n / np.array([v.var(ddof=1) for v in vals]); mw = (w * m).sum() / w.sum()
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    Fw = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    df2 = (k ** 2 - 1) / (3 * lam)
    rows.append(dict(test=f"Welch ANOVA (df = {k - 1}, {df2:.1f})", statistic=Fw, p=stats.f.sf(Fw, k - 1, df2)))
    assump = pd.DataFrame(rows)
    assump.to_csv(out / "table_acc_anova_assumptions.csv", index=False, float_format="%.4g")
    ASSUMP_TXT = assump.to_string(index=False, float_format=lambda x: f"{x:.4g}")

    fig, ax = plt.subplots(figsize=(6, 5.5))
    d = part.assign(group_label=part["group"].map(glabel), pct=100 * part["accuracy"])
    kw = dict(data=d, x="group_label", y="pct", hue="group_label", order=list(pal), hue_order=list(pal))
    sns.boxplot(**kw, palette=pal, fliersize=0, linewidth=0.8, legend=False, ax=ax)
    sns.stripplot(**kw, palette={k: "k" for k in pal}, size=4, alpha=0.6, legend=False, ax=ax)
    ax.set_yticks(range(0, 101, 20))
    if anova["p"].iloc[0] < ALPHA:                                # stars only if the group effect is significant
        pos = {gl: i for i, gl in enumerate(pal)}
        items = [(pos[r.group_a], pos[r.group_b], r.p_tukey) for r in post.itertuples() if r.p_tukey < ALPHA]
        top = draw_brackets(ax, items, 100, 5)
        ax.set_ylim(ax.get_ylim()[0], max(105, top + 3))
    ax.set_xlabel(""); ax.set_ylabel("Correct answers (%)")
    ax.set_title("Story-question accuracy (per participant)\n(* p<.05, ** p<.01, *** p<.001, Tukey HSD; "
                 "shown if the group effect is significant)", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout(); fig.savefig(out / "fig_acc_groups.png", dpi=150); plt.close(fig)
    return desc, anova, post, nonpar


def part_questions(trials, part, out):
    pal = palette()
    d = trials.merge(part[["subject"]], on="subject").dropna(subset=["correct"])
    d["group_label"] = d["group"].map(glabel)

    # per-question table (% correct per group)
    pq = d.groupby(["group_label", "question"])["correct"].agg(N="count", pct_correct=lambda x: 100 * x.mean()).reset_index()
    pq.to_csv(out / "table_acc_by_question.csv", index=False, float_format="%.4g")
    wide = pq.pivot(index="question", columns="group_label", values="pct_correct")
    wide["mean_all_groups"] = wide.mean(axis=1)
    wide.sort_values("mean_all_groups").to_csv(out / "table_acc_question_difficulty_ranking.csv", float_format="%.4g")
    # similarity of the item-difficulty profiles: Spearman correlation of % correct per question between groups
    global ITEM_TXT
    cols = [c for c in wide.columns if c != "mean_all_groups"]
    sim = [dict(group_a=a, group_b=b, spearman_rho=stats.spearmanr(wide[a], wide[b]).statistic,
                p=stats.spearmanr(wide[a], wide[b]).pvalue) for a, b in combinations(cols, 2)]
    sim = pd.DataFrame(sim)
    sim.to_csv(out / "table_acc_question_profile_similarity.csv", index=False, float_format="%.4g")
    ITEM_TXT = sim.to_string(index=False, float_format=lambda x: f"{x:.3g}")

    fig, ax = plt.subplots(figsize=(10, 5))
    for gl, c in pal.items():
        s = d[d["group_label"] == gl].groupby("question")["correct"].agg(["mean", "sem"])
        ax.errorbar(s.index, 100 * s["mean"], 100 * s["sem"], color=c, marker="o", ms=5, lw=2, capsize=2, label=gl)
    ax.set_xticks(range(1, N_QUESTIONS + 1)); ax.set_yticks(range(0, 101, 20)); ax.set_ylim(0, 105)
    ax.set_xlabel("Question number"); ax.set_ylabel("Participants answering correctly (%)")
    ax.set_title("Accuracy per question (mean \u00b1 SEM across participants)")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "fig_acc_by_question.png", dpi=150); plt.close(fig)

    # development over the questions: participant slope (percentage points per question)
    sl = []
    for (sid, g), x in d.groupby(["subject", "group"]):
        if len(x) >= MIN_FOR_SLOPE:
            sl.append(dict(subject=sid, group=g, slope_pp_per_question=100 * stats.linregress(x["question"], x["correct"]).slope))
    sl = pd.DataFrame(sl)
    sl.to_csv(out / "table_acc_development_slopes_participant.csv", index=False, float_format="%.4g")
    grp, an, po = [], pd.DataFrame(), pd.DataFrame()
    groups = {g: x["slope_pp_per_question"].values for g, x in sl.groupby("group")}
    for g, v in groups.items():
        tt = stats.ttest_1samp(v, 0)
        grp.append(dict(group=glabel(g), N=len(v), mean_slope=v.mean(), SD=v.std(ddof=1), t_vs_0=tt.statistic, p_vs_0=tt.pvalue))
    if len(groups) >= 2:
        an = pd.DataFrame([anova_table(list(groups.values()))])
        po = pd.DataFrame(tukey_pairs(groups))
    grp = pd.DataFrame(grp)
    grp.to_csv(out / "table_acc_development_slopes_by_group.csv", index=False, float_format="%.4g")
    an.to_csv(out / "table_acc_development_anova_group.csv", index=False, float_format="%.4g")
    po.to_csv(out / "table_acc_development_posthoc_tukey.csv", index=False, float_format="%.4g")
    return wide, grp, an, po


def part_cost(part, out):
    """cognitive-motor interference on the cognitive level: accuracy cost relative to the single-task group."""
    rng = np.random.default_rng(SEED)
    pal = palette()
    ref = part[part["group"] == REF_GROUP]["accuracy"].values
    rows = []
    for g in sorted(GROUP_LABELS):
        if g == REF_GROUP:
            continue
        v = part[part["group"] == g]["accuracy"].values
        gm = rng.choice(v, (N_BOOT, len(v))).mean(1)
        rm = rng.choice(ref, (N_BOOT, len(ref))).mean(1)
        bs = (rm - gm) / rm * 100                                  # positive = lower accuracy than single task
        rows.append(dict(group=glabel(g), N_group=len(v), N_ref=len(ref), acc_group=100 * v.mean(), acc_ref=100 * ref.mean(),
                         cost_pct=(ref.mean() - v.mean()) / ref.mean() * 100,
                         ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5)))
    ci = pd.DataFrame(rows)
    ci.to_csv(out / "table_acc_cost_by_group.csv", index=False, float_format="%.4g")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for i, r in enumerate(ci.itertuples()):
        ax.errorbar([i], [r.cost_pct], [[r.cost_pct - r.ci_low], [r.ci_high - r.cost_pct]], fmt="o", ms=8,
                    color=pal[r.group], capsize=4)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(len(ci))); ax.set_xticklabels(ci["group"]); ax.set_xlim(-0.6, len(ci) - 0.4)
    ax.set_ylabel("Accuracy cost vs. single task (%)  [+ = less accurate]")
    ax.set_title("Dual-task cost on accuracy (mean, 95% bootstrap CI)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_acc_cost.png", dpi=150); plt.close(fig)
    return ci


# =============================================================================== report
def write_report(out, log, desc, anova, post, nonpar, wide, dev_grp, dev_an, dev_po, ci):
    L = []

    def sec(t):
        L.extend(["", "=" * 100, t, "=" * 100])

    def show(df, cols):
        d = df[cols].copy()
        for c in d.columns:
            if c.startswith("p") and d[c].dtype.kind == "f":
                d[c] = d[c].map(fmt_p)
            elif d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: f"{v:.3f}")
        return d.to_string(index=False)

    sec("DATA")
    L.append(EXCL_NOTE)
    okl = log[log.status.str.contains("ok")]
    L.append("participants per group: " + str({glabel(int(g)): n for g, n in okl.groupby("group").size().items()}))
    bad = log[~log.status.str.contains("ok") & ~log.status.str.contains("group without questions")]
    if len(bad):
        L.append("\nnot used / notes:\n" + bad.to_string(index=False))
    sec("ACCURACY (proportion correct per participant, shown as %)")
    L.append(show(desc.assign(mean=100 * desc["mean"], SD=100 * desc["SD"], median=100 * desc["median"],
                              q25=100 * desc["q25"], q75=100 * desc["q75"]),
                  ["group", "N", "mean", "SD", "median", "q25", "q75"]))
    sec("MAIN EFFECT OF GROUP (one-way ANOVA on participant accuracy)")
    L.append(show(anova, ["SS_group", "df_group", "SS_resid", "df_resid", "F", "p", "partial_eta2", "N"]))
    L.append("\nPost-hoc (Tukey HSD; diff = group_a - group_b, in proportion correct):")
    L.append(show(post, ["group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]))
    L.append("\nANOVA assumptions (p < .05 = violated) and Welch's ANOVA as robust alternative:")
    L.append(ASSUMP_TXT)
    L.append("\nSensitivity analysis (as in the notebook): Kruskal-Wallis and Mann-Whitney U, Holm-corrected:")
    L.append(show(nonpar, ["test", "comparison", "statistic", "p", "p_holm"]))
    sec("DEVELOPMENT OVER THE 15 QUESTIONS (participant slope, percentage points per question)")
    L.append(show(dev_grp, ["group", "N", "mean_slope", "SD", "t_vs_0", "p_vs_0"]))
    if len(dev_an):
        L.append("\nGroup effect on the slopes (ANOVA):")
        L.append(show(dev_an, ["SS_group", "df_group", "SS_resid", "df_resid", "F", "p", "partial_eta2", "N"]))
        L.append("\nPost-hoc (Tukey):")
        L.append(show(dev_po, ["group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]))
    sec("COGNITIVE-MOTOR INTERFERENCE: accuracy cost relative to the single-task group (positive = less accurate)")
    L.append(show(ci, ["group", "N_group", "N_ref", "acc_ref", "acc_group", "cost_pct", "ci_low", "ci_high"]))
    sec("QUESTION DIFFICULTY (% correct per group, sorted from hardest to easiest; mean over groups last)")
    L.append(wide.sort_values("mean_all_groups").round(1).to_string())
    L.append("\nSimilarity of the question-difficulty profiles between groups (Spearman rho over the 15 questions):")
    L.append(ITEM_TXT)
    (out / "stats_report_accuracy.txt").write_text("\n".join(L), encoding="utf-8")


# =============================================================================== main
def main():
    root = PATHBEH
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-") and Path(sys.argv[1]).is_dir():
        root = Path(sys.argv[1])
    out = OUTDIR if root == PATHBEH else root / "accuracy_python"
    out.mkdir(parents=True, exist_ok=True)

    trials, log = load_trials(root)
    log.to_csv(out / "accuracy_loading_log.csv", index=False)
    print(log["status"].value_counts().to_string())
    if trials.empty:
        raise SystemExit("no trials loaded - see accuracy_loading_log.csv")
    trials.to_csv(out / "accuracy_trials.csv", index=False)

    part = (trials.dropna(subset=["correct"]).groupby(["subject", "group"])["correct"]
            .agg(accuracy="mean", n_valid="count").reset_index())
    part = part[part["n_valid"] >= MIN_VALID].copy()
    thr = MIN_STORY_ACC
    low = part[part["accuracy"] < thr] if thr is not None else part.iloc[0:0]
    low.assign(group=low["group"].map(glabel)).to_csv(out / "table_acc_excluded_low_accuracy.csv", index=False, float_format="%.4g")
    global EXCL_NOTE
    EXCL_NOTE = ("No accuracy exclusion (MIN_STORY_ACC = None)" if thr is None else
                 f"Excluded because accuracy < {thr:.0%}: " + (", ".join(f"{s} ({glabel(g)}, {100 * a:.0f}%)" for s, g, a in
                 zip(low["subject"], low["group"], low["accuracy"])) or "nobody"))
    print(EXCL_NOTE)
    part = part.drop(index=low.index)
    part.to_csv(out / "accuracy_participants.csv", index=False, float_format="%.4g")   # without the excluded participants -> 09 uses this
    trials = trials[trials["subject"].isin(part["subject"])]
    print({glabel(g): n for g, n in part.groupby("group").size().items()})

    desc, anova, post, nonpar = part_group_effect(part, out)
    wide, dev_grp, dev_an, dev_po = part_questions(trials, part, out)
    ci = part_cost(part, out)
    write_report(out, log, desc, anova, post, nonpar, wide, dev_grp, dev_an, dev_po, ci)
    print(f"tables, report (stats_report_accuracy.txt) and figures in {out}")


if __name__ == "__main__":
    main()