#%% !/usr/bin/env python3
"""
04_group_stats.py  -  group statistics on the MATLAB gait output (reduced version).

Input  (written by mek_03_group_table.m):  <PATHGAIT>/gait_lap_level.csv
Output (in <PATHGAIT>/stats_python/):  tables (CSV) + stats_report.txt + figures (PNG)

Metrics: element duration (dur), cadence (foot_cadence), stride time (stride_time_mean).
Tests only the MAIN EFFECT OF GROUP, plus post-hoc comparisons between the single groups:
  - per element: one-way ANOVA table (Group / Residual: SS, df, MS, F, p, Holm-p across elements,
    partial eta^2) and Tukey HSD post-hoc (all group pairs; mean difference, 95% CI, p, Cohen's d)
  - development over laps: per-participant slope (% of own mean per lap) -> ANOVA + Tukey
  - cognitive-motor interference: dual-task cost vs. the single-task group, group 3 vs 4 compared

IMPORTANT for the cost: group 4 walks the harder parcour, there is no single-task measurement of it,
so its cost mixes dual-task cost and parcour difficulty. Only group 3 vs group 2 is a clean dual-task
contrast on the same parcour.

Usage:  python 04_group_stats.py [path-to-gait-folder]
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

#%% =============================================================================== settings
PATHGAIT = Path(r"MAINPATH/derivatives/gait/gait_matlab")

GROUP_LABELS = {2: "Single task", 3: "Dual task easy", 4: "Dual task difficult"}   # group 1 has no motor data
group_colors = {
    "2": "#56B4E9",  # Single task
    "3": "#E69F00",  # Dual task easy
    "4": "#D55E00",  # Dual task difficult
}
REF_GROUP = 2                      # reference for the dual-task cost

METRICS = ["dur", "foot_cadence", "stride_time_mean"]
METRIC_LABEL = {"dur": "Element duration (s)", "foot_cadence": "Cadence (steps/min)",
                "stride_time_mean": "Stride time (s)"}
LAP_LABEL = dict(METRIC_LABEL, dur="Lap duration (s)")      # labels for the whole-lap analyses
LOWER_IS_BETTER = {"dur": True, "stride_time_mean": True, "foot_cadence": False}   # sign of the cost

MIN_LAPS = 3            # a participant x element mean needs >= this many laps with a valid value
MIN_ELEM_PER_LAP = 4    # development: a participant x lap value needs >= this many elements
N_BOOT = 5000
SEED = 1
ALPHA = 0.05


#%% =============================================================================== helpers
def holm(p):
    """Holm-adjusted p-values (NaN-safe)."""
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
    if pd.isna(p):
        return ""
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def glabel(g):
    return GROUP_LABELS.get(g, str(g))


def palette():
    return {GROUP_LABELS[g]: group_colors[str(g)] for g in sorted(GROUP_LABELS)}


ASSUMP_COLS = ["sw_n_groups_p05", "sw_resid_p", "levene_p", "welch_p", "kruskal_p"]


def assumption_checks(samples):
    """ANOVA assumption checks for a list of group arrays: Shapiro-Wilk per group (number of groups with p < .05)
    and on the residuals, Levene (median-centred), plus Welch's ANOVA and Kruskal-Wallis as robust alternatives."""
    vals = [np.asarray(v, float) for v in samples]
    r = dict(sw_n_groups_p05=np.nan, sw_min_p=np.nan, sw_resid_W=np.nan, sw_resid_p=np.nan, levene_F=np.nan,
             levene_p=np.nan, welch_F=np.nan, welch_df2=np.nan, welch_p=np.nan, kruskal_H=np.nan, kruskal_p=np.nan)
    try:
        sw = [stats.shapiro(v).pvalue for v in vals if len(v) >= 3]
        r["sw_n_groups_p05"] = int(sum(p < .05 for p in sw)); r["sw_min_p"] = min(sw)
        t = stats.shapiro(np.concatenate([v - v.mean() for v in vals]))
        r["sw_resid_W"], r["sw_resid_p"] = t.statistic, t.pvalue
    except Exception:
        pass
    try:
        t = stats.levene(*vals, center="median"); r["levene_F"], r["levene_p"] = t.statistic, t.pvalue
    except Exception:
        pass
    try:
        k = len(vals); n = np.array([len(v) for v in vals]); m = np.array([v.mean() for v in vals])
        w = n / np.array([v.var(ddof=1) for v in vals]); mw = (w * m).sum() / w.sum()
        lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
        F = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
        df2 = (k ** 2 - 1) / (3 * lam)
        r["welch_F"], r["welch_df2"], r["welch_p"] = F, df2, stats.f.sf(F, k - 1, df2)
    except Exception:
        pass
    try:
        t = stats.kruskal(*vals); r["kruskal_H"], r["kruskal_p"] = t.statistic, t.pvalue
    except Exception:
        pass
    return r


def assumption_text(df, keys):
    """report block: one line per ANOVA with the assumption checks (p values formatted)."""
    if df is None or len(df) == 0 or "sw_resid_p" not in df.columns:
        return "n/a"
    d = df[keys + ASSUMP_COLS].copy()
    for c in ASSUMP_COLS[1:]:
        d[c] = d[c].map(lambda v: "n/a" if pd.isna(v) else ("<.001" if v < .001 else f"{v:.3f}".replace("0.", ".", 1)))
    return d.to_string(index=False)


ASSUMP_NOTE = ("sw_n_groups_p05 = number of groups with Shapiro-Wilk p < .05; sw_resid_p = Shapiro-Wilk on the ANOVA "
               "residuals;\nlevene_p = Levene (median-centred); welch_p / kruskal_p = Welch's ANOVA / Kruskal-Wallis as "
               "robustness checks.\nRule: with homogeneous variances (levene_p >= .05) and similar group sizes the ANOVA is "
               "robust to moderate non-normality;\nreport the non-parametric result as confirmation where normality is "
               "violated, and prefer it where the decisions differ.")


def anova_table(samples):
    """classic one-way ANOVA table from a list of arrays (Group / Residual), plus assumption checks."""
    k, N = len(samples), sum(len(s) for s in samples)
    allv = np.concatenate(samples)
    grand = allv.mean()
    ssb = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
    ssw = sum(((s - s.mean()) ** 2).sum() for s in samples)
    dfb, dfw = k - 1, N - k
    msb, msw = ssb / dfb, ssw / dfw
    F = msb / msw
    p = stats.f.sf(F, dfb, dfw)
    return dict(SS_group=ssb, df_group=dfb, MS_group=msb, SS_resid=ssw, df_resid=dfw, MS_resid=msw,
                F=F, p=p, partial_eta2=ssb / (ssb + ssw), N=N, **assumption_checks(samples))


def tukey_pairs(groups):
    """groups: dict group -> array. Tukey HSD for all pairs (mean difference a - b, 95% CI, p, d)."""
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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def draw_brackets(ax, items, y_base, step):
    """items: list of (x1, x2, p). Brackets with stars, stacked upward from y_base (shortest span lowest).
    Returns the top y used."""
    top = y_base
    for lvl, (x1, x2, p) in enumerate(sorted(items, key=lambda t: abs(t[1] - t[0]))):
        y = y_base + step * (lvl + 1)
        ax.plot([x1, x1, x2, x2], [y - step * 0.25, y, y, y - step * 0.25], color="k", lw=0.8, clip_on=False)
        ax.text((x1 + x2) / 2, y, stars(p), ha="center", va="bottom", fontsize=9)
        top = y + step * 0.7
    return top


def sig_items(post_m, names_el, labels, positions, p_col="p_tukey", alpha=ALPHA):
    """significant Tukey pairs of one element -> [(x1, x2, p)]; positions: group label -> x position."""
    out = []
    for _, r in post_m[post_m["name"] == names_el].iterrows():
        if r[p_col] < alpha:
            out.append((positions[r["group_a"]], positions[r["group_b"]], r[p_col]))
    return out


def load(path):
    lap = pd.read_csv(path / "gait_lap_level.csv")
    lap["group"] = lap["group"].astype(int)
    ok = lap["lap_ok"].astype(str).str.lower().isin(["1", "true"])
    lap = lap[ok & lap["group"].isin(GROUP_LABELS)].copy()
    lap["group_label"] = lap["group"].map(glabel)
    names = lap.dropna(subset=["name"]).drop_duplicates("elem").set_index("elem")["name"].to_dict()
    lap["name"] = lap["elem"].map(lambda e: names.get(e, f"elem{e}"))
    elems = sorted(lap["elem"].unique())
    return lap, [names.get(e, f"elem{e}") for e in elems], elems


def participant_means(lap, metric):
    """mean across laps per participant x element (needs >= MIN_LAPS valid laps)."""
    d = lap.dropna(subset=[metric])
    g = d.groupby(["subject", "group", "group_label", "elem", "name"])[metric].agg(
        value="mean", n="count").reset_index()
    return g[g["n"] >= MIN_LAPS].copy()


# =============================================================================== 1 descriptives + figures
def part_descriptives(pm, names, out, anova=None, post=None):
    rows = []
    pal = palette()
    for m, d in pm.items():
        s = d.groupby(["elem", "name", "group", "group_label"])["value"].agg(
            N="count", mean="mean", SD="std", median="median").reset_index()
        s.insert(0, "metric", m)
        rows.append(s)

        fig, ax = plt.subplots(figsize=(13, 5))
        kw = dict(data=d, x="name", y="value", hue="group_label", order=names, hue_order=list(pal))
        sns.boxplot(**kw, palette=pal, fliersize=0, linewidth=0.8, ax=ax)
        sns.stripplot(**kw, dodge=True, palette={k: "k" for k in pal}, size=2.5, alpha=0.6, legend=False, ax=ax)
        if anova is not None and len(anova) and len(post):
            # stars only in elements with a Holm-corrected significant group effect; star = Tukey p of the pair
            n = len(pal); wdt = 0.8 / n
            yr = d["value"].max() - d["value"].min()
            step = 0.06 * yr
            top = d["value"].max()
            am, pmm = anova[anova["metric"] == m], post[post["metric"] == m]
            for k, nm in enumerate(names):
                ar = am[am["name"] == nm]
                if ar.empty or not (ar["p_holm"].iloc[0] < ALPHA):
                    continue
                pos = {gl: k + (gi - (n - 1) / 2) * wdt for gi, gl in enumerate(pal)}
                base = d[d["name"] == nm]["value"].max()
                top = max(top, draw_brackets(ax, sig_items(pmm, nm, list(pal), pos), base, step))
            ax.set_ylim(ax.get_ylim()[0], max(ax.get_ylim()[1], top + step))
        ax.set_ylabel(METRIC_LABEL[m]); ax.set_xlabel("")
        ax.set_title(f"{METRIC_LABEL[m]}: mean across laps per participant\n(* p<.05, ** p<.01, *** p<.001, Tukey HSD; shown only where the Holm-corrected group effect is significant)", fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.legend(title="", frameon=False)
        fig.tight_layout(); fig.savefig(out / f"fig_group_{m}.png", dpi=150); plt.close(fig)
    desc = pd.concat(rows)
    desc.to_csv(out / "table_descriptives.csv", index=False, float_format="%.4g")
    return desc


# =============================================================================== 2 main effect of group
def part_group_effect(pm, out):
    anova_rows, post_rows = [], []
    for m, d in pm.items():
        a_m = []
        for e, de in d.groupby("elem"):
            groups = {g: x["value"].values for g, x in de.groupby("group")}
            if len(groups) < 2 or min(len(v) for v in groups.values()) < 3:
                continue
            t = anova_table(list(groups.values()))
            nm = de["name"].iloc[0]
            a_m.append(dict(metric=m, elem=e, name=nm, **t))
            for r in tukey_pairs(groups):
                post_rows.append(dict(metric=m, elem=e, name=nm, **r))
        if a_m:
            p_h = holm([r["p"] for r in a_m])
            for r, ph in zip(a_m, p_h):
                r["p_holm"] = ph
            anova_rows += a_m
    anova = pd.DataFrame(anova_rows)
    post = pd.DataFrame(post_rows)
    anova.to_csv(out / "table_anova_group.csv", index=False, float_format="%.4g")
    post.to_csv(out / "table_posthoc_tukey.csv", index=False, float_format="%.4g")
    return anova, post


# =============================================================================== 3 development over laps
def part_development(lap, names, elems, out):
    pal = palette()
    slope_rows, anova_rows, post_rows, grp_rows = [], [], [], []
    for m in METRICS:
        d = lap.dropna(subset=[m]).copy()
        cnt = d.groupby(["subject", "elem"])[m].transform("count")
        d = d[cnt >= MIN_LAPS].copy()
        d["rel"] = 100 * d[m] / d.groupby(["subject", "elem"])[m].transform("mean")   # % of own element mean
        agg = (d.groupby(["subject", "group", "group_label", "lap"])["rel"].agg(rel="mean", n_el="count")
               .reset_index())
        agg = agg[agg["n_el"] >= MIN_ELEM_PER_LAP]

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for gl, c in pal.items():
            s = agg[agg["group_label"] == gl].groupby("lap")["rel"].agg(["mean", "sem"])
            ax.errorbar(s.index, s["mean"], s["sem"], label=gl, color=c, marker="o", ms=3, capsize=2)
        ax.axhline(100, color="grey", ls=":", lw=0.8)
        ax.set_xlabel("Lap"); ax.set_ylabel("% of own mean (averaged over elements)")
        ax.set_title(f"{METRIC_LABEL[m]}: development over laps"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(out / f"fig_laps_{m}.png", dpi=150); plt.close(fig)

        fig, axs = plt.subplots(3, 3, figsize=(13, 9), sharex=True)
        for ax, e in zip(axs.ravel(), elems):
            for gl, c in pal.items():
                s = d[(d["elem"] == e) & (d["group_label"] == gl)].groupby("lap")[m].agg(["mean", "sem"])
                if len(s):
                    ax.errorbar(s.index, s["mean"], s["sem"], color=c, marker="o", ms=2.5, capsize=1.5, label=gl)
            ax.set_title(names[list(elems).index(e)], fontsize=9)
        axs.ravel()[0].legend(frameon=False, fontsize=7)
        fig.supxlabel("Lap"); fig.supylabel(METRIC_LABEL[m]); fig.tight_layout()
        fig.savefig(out / f"fig_laps_by_element_{m}.png", dpi=130); plt.close(fig)

        sl = []
        for (sid, g), x in agg.groupby(["subject", "group"]):
            if x["lap"].nunique() >= 5:
                sl.append(dict(metric=m, subject=sid, group=g, group_label=glabel(g),
                               slope_pct_per_lap=stats.linregress(x["lap"], x["rel"]).slope))
        sl = pd.DataFrame(sl)
        if sl.empty:
            continue
        slope_rows.append(sl)
        groups = {g: x["slope_pct_per_lap"].values for g, x in sl.groupby("group")}
        for g, v in groups.items():
            grp_rows.append(dict(metric=m, group=glabel(g), N=len(v), mean_slope=v.mean(), SD=v.std(ddof=1),
                                 t_vs_0=stats.ttest_1samp(v, 0).statistic, p_vs_0=stats.ttest_1samp(v, 0).pvalue))
        if len(groups) >= 2 and min(len(v) for v in groups.values()) >= 3:
            anova_rows.append(dict(metric=m, **anova_table(list(groups.values()))))
            post_rows += [dict(metric=m, **r) for r in tukey_pairs(groups)]

    pd.concat(slope_rows).to_csv(out / "table_development_slopes_participant.csv", index=False, float_format="%.4g")
    pd.DataFrame(grp_rows).to_csv(out / "table_development_slopes_by_group.csv", index=False, float_format="%.4g")
    an, po = pd.DataFrame(anova_rows), pd.DataFrame(post_rows)
    an.to_csv(out / "table_development_anova_group.csv", index=False, float_format="%.4g")
    po.to_csv(out / "table_development_posthoc_tukey.csv", index=False, float_format="%.4g")
    return pd.DataFrame(grp_rows), an, po


# =============================================================================== 4 cognitive-motor interference
def part_cmi(pm, names, elems, out):
    rng = np.random.default_rng(SEED)
    pal = palette()
    dual = [g for g in sorted(GROUP_LABELS) if g != REF_GROUP]
    ptc_rows, ci_rows, between_rows = [], [], []

    for m, d in pm.items():
        sign = 1 if LOWER_IS_BETTER[m] else -1                    # positive = worse than single-task
        for e in elems:
            ref = d[(d["group"] == REF_GROUP) & (d["elem"] == e)]["value"].values
            if len(ref) < 3:
                continue
            nm = d[d["elem"] == e]["name"].iloc[0]
            per_group = {}
            for g in dual:
                x = d[(d["group"] == g) & (d["elem"] == e)]
                if len(x) < 3:
                    continue
                v = x["value"].values
                dtc = sign * (v - ref.mean()) / ref.mean() * 100
                per_group[g] = dtc
                ptc_rows += [dict(metric=m, subject=s, group=g, group_label=glabel(g), elem=e, name=nm, dtc_pct=val)
                             for s, val in zip(x["subject"], dtc)]
                gm = rng.choice(v, (N_BOOT, len(v))).mean(1)
                rm = rng.choice(ref, (N_BOOT, len(ref))).mean(1)
                bs = sign * (gm - rm) / rm * 100
                ci_rows.append(dict(metric=m, elem=e, name=nm, group=glabel(g), N_group=len(v), N_ref=len(ref),
                                    cost_pct=sign * (v.mean() - ref.mean()) / ref.mean() * 100,
                                    ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5)))
            for g1, g2 in combinations(sorted(per_group), 2):
                a, b = per_group[g1], per_group[g2]
                t = stats.ttest_ind(a, b, equal_var=False)
                between_rows.append(dict(metric=m, elem=e, name=nm, group_a=glabel(g1), group_b=glabel(g2),
                                         mean_cost_a=a.mean(), mean_cost_b=b.mean(), mean_diff=a.mean() - b.mean(),
                                         t_welch=t.statistic, p=t.pvalue, cohens_d=cohens_d(a, b)))

    ptc, ci, bt = pd.DataFrame(ptc_rows), pd.DataFrame(ci_rows), pd.DataFrame(between_rows)
    ci["ci_excludes_0"] = (ci["ci_low"] > 0) | (ci["ci_high"] < 0)
    if len(bt):
        bt["p_holm"] = bt.groupby("metric")["p"].transform(lambda p: holm(p.values))
    ptc.to_csv(out / "table_cmi_cost_participant.csv", index=False, float_format="%.4g")
    ci.to_csv(out / "table_cmi_cost_by_group.csv", index=False, float_format="%.4g")
    bt.to_csv(out / "table_cmi_dual_groups_comparison.csv", index=False, float_format="%.4g")

    for m in METRICS:
        c = ci[ci["metric"] == m]
        if c.empty:
            continue
        fig, ax = plt.subplots(figsize=(13, 5))
        w = 0.8 / max(1, len(dual))
        for i, g in enumerate(dual):
            x = c[c["group"] == glabel(g)]
            pos = [list(elems).index(e) + (i - (len(dual) - 1) / 2) * w for e in x["elem"]]
            ax.errorbar(pos, x["cost_pct"], [x["cost_pct"] - x["ci_low"], x["ci_high"] - x["cost_pct"]],
                        fmt="o", color=pal[glabel(g)], capsize=3, label=glabel(g))
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(elems))); ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylabel("Dual-task cost (%)  [+ = " + ("slower" if LOWER_IS_BETTER[m] else "lower") + "]")
        ax.set_title(f"{METRIC_LABEL[m]}: cost vs. '{glabel(REF_GROUP)}' (mean, 95% bootstrap CI)")
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(out / f"fig_cmi_{m}.png", dpi=150); plt.close(fig)
    return ci, bt


# =============================================================================== 5 whole laps
def part_whole_lap(path, out):
    """Same analyses for WHOLE laps (one value per participant and lap) from gait_whole_lap.csv:
    dur = first element start -> last element stop, stride_time_mean / foot_cadence = all valid stride
    intervals of the lap pooled over the 9 elements."""
    f = path / "gait_whole_lap.csv"
    if not f.exists():
        print("   gait_whole_lap.csv not found (re-run mek_03_group_table.m) -> whole-lap part skipped")
        return None
    w = pd.read_csv(f)
    w["group"] = w["group"].astype(int)
    ok = w["lap_ok"].astype(str).str.lower().isin(["1", "true"])
    w = w[ok & w["group"].isin(GROUP_LABELS)].copy()
    w["group_label"] = w["group"].map(glabel)
    pal = palette()
    rng = np.random.default_rng(SEED)
    R = {k: [] for k in ["desc", "anova", "post", "slope_grp", "slope_an", "slope_post", "ci", "cmp"]}
    pms = {}
    curves = {}
    for m in METRICS:
        d = w.dropna(subset=[m])
        pmn = d.groupby(["subject", "group", "group_label"])[m].agg(value="mean", n="count").reset_index()
        pmn = pmn[pmn["n"] >= MIN_LAPS]
        pms[m] = pmn
        for g, x in pmn.groupby("group"):
            R["desc"].append(dict(metric=m, group=glabel(g), N=len(x), mean=x["value"].mean(),
                                  SD=x["value"].std(ddof=1), median=x["value"].median()))
        groups = {g: x["value"].values for g, x in pmn.groupby("group")}
        if len(groups) >= 2 and min(len(v) for v in groups.values()) >= 3:
            R["anova"].append(dict(metric=m, **anova_table(list(groups.values()))))
            R["post"] += [dict(metric=m, **r) for r in tukey_pairs(groups)]

        # development over laps (% of own mean) -> slope per participant
        d = d[d["subject"].isin(pmn["subject"])].copy()
        d["rel"] = 100 * d[m] / d.groupby("subject")[m].transform("mean")
        curves[m] = d
        sl = []
        for (sid, g), x in d.groupby(["subject", "group"]):
            if x["lap"].nunique() >= 5:
                sl.append(dict(subject=sid, group=g, slope=stats.linregress(x["lap"], x["rel"]).slope))
        sl = pd.DataFrame(sl)
        if len(sl):
            sg = {g: x["slope"].values for g, x in sl.groupby("group")}
            for g, v in sg.items():
                tt = stats.ttest_1samp(v, 0)
                R["slope_grp"].append(dict(metric=m, group=glabel(g), N=len(v), mean_slope=v.mean(),
                                           SD=v.std(ddof=1), t_vs_0=tt.statistic, p_vs_0=tt.pvalue))
            if len(sg) >= 2 and min(len(v) for v in sg.values()) >= 3:
                R["slope_an"].append(dict(metric=m, **anova_table(list(sg.values()))))
                R["slope_post"] += [dict(metric=m, **r) for r in tukey_pairs(sg)]

        # dual-task cost vs. the single-task group
        sign = 1 if LOWER_IS_BETTER[m] else -1
        ref = groups.get(REF_GROUP)
        if ref is not None and len(ref) >= 3:
            costs = {}
            for g in sorted(GROUP_LABELS):
                if g == REF_GROUP or g not in groups or len(groups[g]) < 3:
                    continue
                v = groups[g]
                costs[g] = sign * (v - ref.mean()) / ref.mean() * 100
                rm = rng.choice(ref, (N_BOOT, len(ref))).mean(1)
                gm = rng.choice(v, (N_BOOT, len(v))).mean(1)
                bs = sign * (gm - rm) / rm * 100
                R["ci"].append(dict(metric=m, group=glabel(g), N_group=len(v), N_ref=len(ref),
                                    cost_pct=sign * (v.mean() - ref.mean()) / ref.mean() * 100,
                                    ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5)))
            for g1, g2 in combinations(sorted(costs), 2):
                a, b = costs[g1], costs[g2]
                tt = stats.ttest_ind(a, b, equal_var=False)
                R["cmp"].append(dict(metric=m, group_a=glabel(g1), group_b=glabel(g2), mean_diff=a.mean() - b.mean(),
                                     t_welch=tt.statistic, p=tt.pvalue, cohens_d=cohens_d(a, b)))

    T = {k: pd.DataFrame(v) for k, v in R.items()}
    for k in T:                                           # in the tables the metric is called lap_duration
        if "metric" in T[k].columns:
            T[k]["metric"] = T[k]["metric"].replace({"dur": "lap_duration"})
    if len(T["anova"]):
        T["anova"]["p_holm"] = holm(T["anova"]["p"].values)     # Holm across the metrics
    for k, name in [("desc", "descriptives"), ("anova", "anova_group"), ("post", "posthoc_tukey"),
                    ("slope_grp", "development_slopes_by_group"), ("slope_an", "development_anova_group"),
                    ("slope_post", "development_posthoc_tukey"), ("ci", "cmi_cost_by_group"),
                    ("cmp", "cmi_dual_groups_comparison")]:
        T[k].to_csv(out / f"table_wholelap_{name}.csv", index=False, float_format="%.4g")

    # figures: groups | lap curves | cost
    fig, axs = plt.subplots(1, len(METRICS), figsize=(4.2 * len(METRICS), 4.5))
    for ax, m in zip(np.atleast_1d(axs), METRICS):
        d = pms[m]
        kw = dict(data=d, x="group_label", y="value", hue="group_label", order=list(pal), hue_order=list(pal))
        sns.boxplot(**kw, palette=pal, fliersize=0, linewidth=0.8, legend=False, ax=ax)
        sns.stripplot(**kw, palette={k: "k" for k in pal}, size=3, alpha=0.6, legend=False, ax=ax)
        mm = "lap_duration" if m == "dur" else m
        ar = T["anova"][T["anova"]["metric"] == mm] if len(T["anova"]) else pd.DataFrame()
        if len(ar) and ar["p_holm"].iloc[0] < ALPHA and len(T["post"]):
            pp = T["post"][T["post"]["metric"] == mm]
            pos = {gl: i for i, gl in enumerate(pal)}
            items = [(pos[r["group_a"]], pos[r["group_b"]], r["p_tukey"]) for _, r in pp.iterrows() if r["p_tukey"] < ALPHA]
            step = 0.07 * (d["value"].max() - d["value"].min())
            top = draw_brackets(ax, items, d["value"].max(), step)
            ax.set_ylim(ax.get_ylim()[0], max(ax.get_ylim()[1], top + step))
        ax.set_xlabel(""); ax.set_ylabel(LAP_LABEL[m]); ax.set_title(LAP_LABEL[m], fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle("Whole laps: mean across laps per participant   (* p<.05, ** p<.01, *** p<.001; Tukey HSD)"); fig.tight_layout()
    fig.savefig(out / "fig_wholelap_groups.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, len(METRICS), figsize=(4.6 * len(METRICS), 4.2))
    for ax, m in zip(np.atleast_1d(axs), METRICS):
        for gl, c in pal.items():
            s = curves[m][curves[m]["group_label"] == gl].groupby("lap")[m].agg(["mean", "sem"])
            ax.errorbar(s.index, s["mean"], s["sem"], color=c, marker="o", ms=3, capsize=2, label=gl)
        ax.set_xlabel("Lap"); ax.set_ylabel(LAP_LABEL[m]); ax.set_title(LAP_LABEL[m], fontsize=10)
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Whole laps: development over laps (mean ± SEM)"); fig.tight_layout()
    fig.savefig(out / "fig_wholelap_laps.png", dpi=150); plt.close(fig)

    if len(T["ci"]):
        dual = [glabel(g) for g in sorted(GROUP_LABELS) if g != REF_GROUP]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        wd = 0.8 / len(dual)
        for i, gl in enumerate(dual):
            x = T["ci"][T["ci"]["group"] == gl].set_index("metric").reindex(METRICS)
            pos = np.arange(len(METRICS)) + (i - (len(dual) - 1) / 2) * wd
            ax.errorbar(pos, x["cost_pct"], [x["cost_pct"] - x["ci_low"], x["ci_high"] - x["cost_pct"]],
                        fmt="o", color=pal[gl], capsize=3, label=gl)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(METRICS))); ax.set_xticklabels([LAP_LABEL[m] for m in METRICS])
        ax.set_ylabel("Dual-task cost (%) [+ = worse]")
        ax.set_title(f"Whole laps: cost vs. '{glabel(REF_GROUP)}' (mean, 95% bootstrap CI)")
        ax.legend(frameon=False); fig.tight_layout()
        fig.savefig(out / "fig_wholelap_cmi.png", dpi=150); plt.close(fig)
    return T


# =============================================================================== text report
def write_report(out, desc, anova, post, dev_grp, dev_an, dev_po, ci, bt, whole=None):
    L = []
    def sec(title):
        L.extend(["", "=" * 100, title, "=" * 100])

    def show(df, cols, rename=None):
        d = df[cols].copy()
        for c in d.columns:
            if c.startswith("p") and c not in ("partial_eta2",) and d[c].dtype.kind == "f":
                d[c] = d[c].map(fmt_p)
            elif d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: f"{v:.3f}")
        return d.to_string(index=False)

    sec("MAIN EFFECT OF GROUP per element (one-way ANOVA; p_holm = Holm-corrected across the elements of a metric)")
    for m in METRICS:
        a = anova[anova["metric"] == m]
        if a.empty:
            continue
        L.append(f"\n--- {METRIC_LABEL[m]} ---")
        L.append(show(a, ["name", "SS_group", "df_group", "SS_resid", "df_resid", "F", "p", "p_holm", "partial_eta2", "N"]))
    sec("POST-HOC (Tukey HSD, all group pairs within each element; diff = group_a - group_b)")
    for m in METRICS:
        p = post[post["metric"] == m]
        if p.empty:
            continue
        L.append(f"\n--- {METRIC_LABEL[m]} ---")
        L.append(show(p, ["name", "group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]))
    sec("DEVELOPMENT OVER LAPS (slope = % of own mean per lap)")
    if len(dev_grp):
        L.append("\nSlopes by group (t-test against 0):")
        L.append(show(dev_grp, ["metric", "group", "N", "mean_slope", "SD", "t_vs_0", "p_vs_0"]))
    if len(dev_an):
        L.append("\nGroup effect on the slopes (ANOVA):")
        L.append(show(dev_an, ["metric", "SS_group", "df_group", "SS_resid", "df_resid", "F", "p", "partial_eta2", "N"]))
    if len(dev_po):
        L.append("\nPost-hoc (Tukey):")
        L.append(show(dev_po, ["metric", "group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]))
    sec("COGNITIVE-MOTOR INTERFERENCE: dual-task cost vs. single-task group (positive = worse)")
    L.append("NOTE: group 4 walks the harder parcour -> its cost mixes dual-task and parcour effects.")
    if len(ci):
        L.append("\nCost by group and element (95% bootstrap CI):")
        L.append(show(ci, ["metric", "name", "group", "N_group", "N_ref", "cost_pct", "ci_low", "ci_high"]))
    if len(bt):
        L.append("\nDual-task groups compared (Welch t-test on the participant costs, Holm within metric):")
        L.append(show(bt, ["metric", "name", "group_a", "group_b", "mean_diff", "t_welch", "p", "p_holm", "cohens_d"]))
    sec("ANOVA ASSUMPTIONS (all one-way ANOVAs of this report)")
    L.append(ASSUMP_NOTE)
    L.append("\nMain effect of group per element:")
    L.append(assumption_text(anova, ["metric", "name"]))
    L.append("\nDevelopment over laps (slopes):")
    L.append(assumption_text(dev_an, ["metric"]))
    if whole:
        L.append("\nWhole laps (group effect, slopes):")
        L.append(assumption_text(whole.get("anova"), ["metric"]))
        L.append(assumption_text(whole.get("slope_an"), ["metric"]))
    if whole:
        sec("WHOLE LAPS (one value per participant and lap; duration = first element start to last element stop; "
            "stride time / cadence pooled over all strides of the lap)")
        if len(whole["desc"]):
            L.append("\nDescriptives (participant means across laps):")
            L.append(show(whole["desc"], ["metric", "group", "N", "mean", "SD", "median"]))
        if len(whole["anova"]):
            L.append("\nMain effect of group (one-way ANOVA; p_holm across the three metrics):")
            L.append(show(whole["anova"], ["metric", "SS_group", "df_group", "SS_resid", "df_resid", "F", "p", "p_holm",
                                           "partial_eta2", "N"]))
        if len(whole["post"]):
            L.append("\nPost-hoc (Tukey HSD; diff = group_a - group_b):")
            L.append(show(whole["post"], ["metric", "group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey",
                                          "cohens_d"]))
        if len(whole["slope_grp"]):
            L.append("\nDevelopment over laps: slope (% of own mean per lap), t-test against 0:")
            L.append(show(whole["slope_grp"], ["metric", "group", "N", "mean_slope", "SD", "t_vs_0", "p_vs_0"]))
        if len(whole["slope_an"]):
            L.append("\nGroup effect on the slopes (ANOVA):")
            L.append(show(whole["slope_an"], ["metric", "SS_group", "df_group", "SS_resid", "df_resid", "F", "p",
                                              "partial_eta2", "N"]))
        if len(whole["slope_post"]):
            L.append("\nPost-hoc (Tukey):")
            L.append(show(whole["slope_post"], ["metric", "group_a", "group_b", "mean_diff", "ci_low", "ci_high",
                                                "p_tukey", "cohens_d"]))
        if len(whole["ci"]):
            L.append("\nDual-task cost vs. single-task group (positive = worse; 95% bootstrap CI). "
                     "NOTE: group 4 walks the harder parcour.")
            L.append(show(whole["ci"], ["metric", "group", "N_group", "N_ref", "cost_pct", "ci_low", "ci_high"]))
        if len(whole["cmp"]):
            L.append("\nDual-task groups compared (Welch t-test on the participant costs):")
            L.append(show(whole["cmp"], ["metric", "group_a", "group_b", "mean_diff", "t_welch", "p", "cohens_d"]))
    (out / "stats_report.txt").write_text("\n".join(L), encoding="utf-8")


# =============================================================================== main
def main():
    # command line: optional folder argument. In Jupyter / VS Code interactive, sys.argv holds the kernel's
    # "--f=...json" argument instead, so only accept an argument that is an existing folder.
    path = PATHGAIT
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-") and Path(sys.argv[1]).is_dir():
        path = Path(sys.argv[1])
    out = path / "stats_python"
    out.mkdir(parents=True, exist_ok=True)
    lap, names, elems = load(path)
    missing = [m for m in METRICS if m not in lap.columns]
    if missing:
        raise SystemExit(f"columns missing in gait_lap_level.csv: {missing}")
    print(f"{lap['subject'].nunique()} participants; " +
          str({glabel(g): n for g, n in lap.groupby('group')['subject'].nunique().items()}))

    pm = {m: participant_means(lap, m) for m in METRICS}
    anova, post = part_group_effect(pm, out)
    desc = part_descriptives(pm, names, out, anova, post)
    dev_grp, dev_an, dev_po = part_development(lap, names, elems, out)
    ci, bt = part_cmi(pm, names, elems, out)
    whole = part_whole_lap(path, out)
    write_report(out, desc, anova, post, dev_grp, dev_an, dev_po, ci, bt, whole)
    print(f"tables, report (stats_report.txt) and figures in {out}")


if __name__ == "__main__":
    main()