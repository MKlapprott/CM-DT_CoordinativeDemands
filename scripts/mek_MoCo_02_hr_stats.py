#%%!/usr/bin/env python3
"""
06_hr_stats.py  -  heart rate (ECG, pre / intervention / post) per group; cleaned-up version of ecg_try.ipynb.

Reads <PATHHR>/<sub>/hr/*HR.txt (three blocks in file-name order = pre, int, post; columns separated by ';', heart
rate in the column 'HR [bpm]'). The group is read from the PsychoPy csv of the same participant
(<sub>/beh/*.csv, cell 'condition' in row 0), so the hard-coded group list of the notebook is no longer needed.

Outputs in <OUTDIR>: hr_block_means.csv, hr_bins_participant.csv, table_hr_*.csv, stats_report_hr.txt, fig_hr_*.png

Analyses (all 4 groups: 1 single task cognitive, 2 single task motor, 3 dual task easy, 4 dual task difficult)
  1  descriptives (group x block)
  2  mixed ANOVA: group (between) x block (within: pre, intervention, post), Greenhouse-Geisser correction
  3  group differences within each block: one-way ANOVA (Holm across the 3 blocks) + Tukey HSD, stars in the plot
  4  heart-rate change (intervention - pre, post - pre): one-way ANOVA (Holm across the 2 changes) + Tukey HSD
  5  block changes within each group: paired t-tests (Holm across all group x contrast tests)
  6  time course over the block (100 bins, mean +- SEM)

The first and last TRIM_S seconds (default 30 s) of every block are removed before averaging, because sitting down
and getting up at the block edges produce a U-shaped heart-rate course. Time comes from the time column of the HR
file if there is one, otherwise from the sample number and HR_FS.

Usage:  python 06_hr_stats.py [path-to-sourcedata]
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
PATHHR = Path(r"MAINPATH/sourcedata")
OUTDIR = Path(r"MAINPATH/derivatives/hr/hr_python")

GROUP_LABELS = {1: "Single task cognitive", 2: "Single task motor", 3: "Dual task easy", 4: "Dual task difficult"}
group_colors = {
    "1": "#0072B2",  # Single task cognitive
    "2": "#56B4E9",  # Single task motor
    "3": "#E69F00",  # Dual task easy
    "4": "#D55E00",  # Dual task difficult
}
BLOCKS = ["pre", "int", "post"]
BLOCK_LABEL = {"pre": "Pre", "int": "Intervention", "post": "Post"}

EXCLUDE = {"sub-016", "sub-043", "sub-048", "sub-074"}   # as in the notebook (folder names)
GROUP_OVERRIDE = {}                          # {"sub-0xx": group} if a group cannot be read from the beh csv
HR_RANGE = None                              # e.g. (30, 220): samples outside are set to NaN; None = keep all samples
TRIM_S = 30                                  # seconds removed at the start AND the end of every block (sitting down /
                                             # getting up); None or 0 = use the whole block
HR_FS = 1.0                                  # samples per second, only used if the HR file has no readable time column
N_BINS = 100
ALPHA = 0.05


#%% =============================================================================== data

def read_group(sub_dir):
    csvs = sorted((sub_dir / "beh").glob("*.csv"))
    if not csvs:
        return None
    df = pd.read_csv(csvs[0], nrows=1)
    return int(float(df.loc[0, "condition"]))


def load_hr(root):
    """returns block means (participant x block), 100-bin time courses and a loading log."""
    means, bins, log = [], [], []
    for sub_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        sid = sub_dir.name
        entry = dict(folder=sid, group=np.nan, status="")
        if sid in EXCLUDE:
            entry["status"] = "excluded (EXCLUDE list)"
            log.append(entry); continue
        try:
            group = GROUP_OVERRIDE.get(sid, read_group(sub_dir))
            if group is None:
                entry["status"] = "skipped: no beh csv (group unknown; use GROUP_OVERRIDE)"
                log.append(entry); continue
            entry["group"] = group
            if group not in GROUP_LABELS:
                entry["status"] = f"skipped: unknown group {group}"
                log.append(entry); continue
            files = sorted(f for f in (sub_dir / "hr").glob("*HR.txt"))
            if len(files) < 3:
                entry["status"] = f"skipped: {len(files)} HR files (3 needed)"
                log.append(entry); continue
            note = f"note: {len(files)} HR files, first three used; " if len(files) > 3 else ""
            for block, f in zip(BLOCKS, files[:3]):
                df = pd.read_table(f, sep=";")
                hr = pd.to_numeric(df["HR [bpm]"], errors="coerce").to_numpy(float)
                t, how = seconds_from_start(df, len(hr))
                hr, n_trim = trim_block(hr, t)
                if TRIM_S and how not in note:
                    note += f"trim {TRIM_S} s via {how}; "
                if HR_RANGE is not None:
                    hr[(hr < HR_RANGE[0]) | (hr > HR_RANGE[1])] = np.nan
                if np.isfinite(hr).sum() == 0:
                    raise ValueError(f"no valid heart-rate samples in {f.name}")
                means.append(dict(subject=sid, group=group, block=block, hr=np.nanmean(hr), n_samples=len(hr),
                                  n_trimmed=n_trim, n_valid=int(np.isfinite(hr).sum()), duration_s=float(t[-1]),
                                  hr_min=np.nanmin(hr), hr_max=np.nanmax(hr)))
                keep = np.isfinite(hr) if TRIM_S else np.ones(len(hr), bool)   # time course over the kept part only
                tk = t[keep]; span = max(tk[-1] - tk[0], 1e-9)
                pos = np.minimum(np.floor((tk - tk[0]) / span * N_BINS).astype(int), N_BINS - 1)
                b = pd.DataFrame(dict(bin=pos, hr=hr[keep])).groupby("bin")["hr"].mean()
                for k, v in b.items():
                    bins.append(dict(subject=sid, group=group, block=block, bin=k, hr=v))
            entry["status"] = note + "ok"
        except Exception as e:
            entry["status"] = f"FAILED: {e}"
        log.append(entry)
    return pd.DataFrame(means), pd.DataFrame(bins), pd.DataFrame(log)


# =============================================================================== helpers
def seconds_from_start(df, n):
    """time of every sample in s from the start of the block, from a time column if possible, otherwise n / HR_FS.
    returns (t, method)."""
    for c in [c for c in df.columns if "time" in c.lower()]:
        raw = df[c]
        num = pd.to_numeric(raw, errors="coerce")
        if num.notna().all():
            t = num.to_numpy(float)
            d = np.nanmedian(np.diff(t)) if len(t) > 1 else 1.0
            if d > 50:                                   # looks like milliseconds
                t = t / 1000.0
            return t - t[0], f"time column '{c}'"
        try:                                             # 'hh:mm:ss' or date-time strings
            td = pd.to_timedelta(raw.astype(str), errors="raise")
            t = td.dt.total_seconds().to_numpy(float)
        except Exception:
            try:
                dt = pd.to_datetime(raw, errors="raise")
                t = (dt - dt.iloc[0]).dt.total_seconds().to_numpy(float)
            except Exception:
                continue
        return t - t[0], f"time column '{c}'"
    return np.arange(n) / HR_FS, f"sample index / {HR_FS:g} Hz (no time column)"


def trim_block(hr, t):
    """sets samples within TRIM_S seconds of the block start and end to NaN; returns (hr, n_removed)."""
    if not TRIM_S:
        return hr, 0
    cut = (t < TRIM_S) | (t > t[-1] - TRIM_S)
    if cut.all():
        raise ValueError(f"block shorter than 2 x {TRIM_S} s; nothing left after trimming")
    hr = hr.copy(); hr[cut] = np.nan
    return hr, int(cut.sum())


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


def palette(groups=None):
    gs = sorted(GROUP_LABELS) if groups is None else sorted(groups)
    return {GROUP_LABELS[g]: group_colors[str(g)] for g in gs}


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
    k, N = len(samples), sum(len(s) for s in samples)
    allv = np.concatenate(samples)
    grand = allv.mean()
    ssb = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
    ssw = sum(((s - s.mean()) ** 2).sum() for s in samples)
    dfb, dfw = k - 1, N - k
    msb, msw = ssb / dfb, ssw / dfw
    F = msb / msw
    return dict(SS_group=ssb, df_group=dfb, MS_group=msb, SS_resid=ssw, df_resid=dfw, MS_resid=msw,
                F=F, p=stats.f.sf(F, dfb, dfw), partial_eta2=ssb / (ssb + ssw), N=N, **assumption_checks(samples))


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


def mixed_anova(Y, g):
    """Mixed ANOVA, one between factor (group) x one within factor (columns of Y), Greenhouse-Geisser.
    Y: subjects x blocks, g: group label per subject. The within effects are computed on J-1 orthonormal contrasts
    (block effect on the pooled sample, interaction = group differences in the contrasts, error = within-group
    deviations); epsilon from the pooled within-group covariance of the contrasts."""
    N, J = Y.shape
    g = np.asarray(g)
    groups = np.unique(g)
    G = len(groups)
    s = Y.mean(1)
    gm = s.mean()
    ss_group = J * sum((g == k).sum() * (s[g == k].mean() - gm) ** 2 for k in groups)
    ss_subj = J * sum(((s[g == k] - s[g == k].mean()) ** 2).sum() for k in groups)
    df_group, df_subj = G - 1, N - G

    _, _, Vt = np.linalg.svd(np.eye(J) - 1.0 / J)
    C = Vt[:J - 1]                                           # (J-1) x J, orthonormal, orthogonal to the constant
    Z = Y @ C.T
    zbar = Z.mean(0)
    ss_block = N * (zbar ** 2).sum()
    ss_inter = sum((g == k).sum() * ((Z[g == k].mean(0) - zbar) ** 2).sum() for k in groups)
    resid = Z.copy()
    for k in groups:
        resid[g == k] -= Z[g == k].mean(0)
    ss_err = (resid ** 2).sum()
    df_block, df_inter, df_err = J - 1, (G - 1) * (J - 1), (N - G) * (J - 1)

    S = resid.T @ resid / (N - G)
    eps = np.trace(S) ** 2 / ((J - 1) * np.trace(S @ S)) if J > 2 else 1.0
    eps = float(min(1.0, max(eps, 1.0 / (J - 1))))

    rows = []
    for name, ss, d1, ss_e, d2, e in [("Group", ss_group, df_group, ss_subj, df_subj, np.nan),
                                       ("Block", ss_block, df_block, ss_err, df_err, eps),
                                       ("Group x Block", ss_inter, df_inter, ss_err, df_err, eps)]:
        F = (ss / d1) / (ss_e / d2)
        p_unc = stats.f.sf(F, d1, d2)
        p_gg = stats.f.sf(F, d1 * e, d2 * e) if not np.isnan(e) else np.nan
        rows.append(dict(source=name, SS=ss, df1=d1, SS_error=ss_e, df2=d2, MS=ss / d1, MS_error=ss_e / d2, F=F,
                         p_unc=p_unc, GG_epsilon=e, p_GG=p_gg, partial_eta2=ss / (ss + ss_e)))
    return pd.DataFrame(rows)


# =============================================================================== analyses
def part_descriptives(means, out):
    d = (means.groupby(["group", "block"])["hr"].agg(N="count", mean="mean", SD="std", median="median").reset_index())
    d["group"] = d["group"].map(glabel)
    d["block"] = pd.Categorical(d["block"], BLOCKS, ordered=True)
    d = d.sort_values(["group", "block"])
    d.to_csv(out / "table_hr_descriptives.csv", index=False, float_format="%.4g")
    return d


def part_mixed(wide, out):
    sub = wide.dropna(subset=BLOCKS)
    tab = mixed_anova(sub[BLOCKS].to_numpy(float), sub["group"].to_numpy())
    tab["N_subjects"] = len(sub)
    tab.to_csv(out / "table_hr_mixed_anova.csv", index=False, float_format="%.4g")
    return tab


def boxpanel(ax, d, col, ylabel, groups_present, anova_p, post):
    pal = palette(groups_present)
    d = d.assign(group_label=d["group"].map(glabel))
    kw = dict(data=d, x="group_label", y=col, hue="group_label", order=list(pal), hue_order=list(pal))
    sns.boxplot(**kw, palette=pal, fliersize=0, linewidth=0.8, legend=False, ax=ax)
    sns.stripplot(**kw, palette={k: "k" for k in pal}, size=3, alpha=0.6, legend=False, ax=ax)
    if anova_p is not None and anova_p < ALPHA and post is not None and len(post):
        pos = {gl: i for i, gl in enumerate(pal)}
        items = [(pos[r.group_a], pos[r.group_b], r.p_tukey) for r in post.itertuples() if r.p_tukey < ALPHA]
        step = 0.06 * (d[col].max() - d[col].min())
        top = draw_brackets(ax, items, d[col].max(), step)
        ax.set_ylim(ax.get_ylim()[0], max(ax.get_ylim()[1], top + step))
    ax.set_xlabel(""); ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")


def part_blocks(means, wide, out):
    """group differences within each block (ANOVA + Tukey, Holm across blocks)"""
    an, po = [], []
    for b in BLOCKS:
        groups = {g: x[b].dropna().values for g, x in wide.groupby("group")}
        an.append(dict(block=b, **anova_table(list(groups.values()))))
        po += [dict(block=b, **r) for r in tukey_pairs(groups)]
    an, po = pd.DataFrame(an), pd.DataFrame(po)
    an["p_holm"] = holm(an["p"].values)
    an.to_csv(out / "table_hr_group_by_block_anova.csv", index=False, float_format="%.4g")
    po.to_csv(out / "table_hr_group_by_block_posthoc_tukey.csv", index=False, float_format="%.4g")

    present = sorted(wide["group"].unique())
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, b in zip(axs, BLOCKS):
        d = wide[["group", b]].dropna()
        boxpanel(ax, d, b, "Mean heart rate (bpm)", present, an.loc[an.block == b, "p_holm"].iloc[0],
                 po[po.block == b])
        ax.set_title(BLOCK_LABEL[b])
    fig.suptitle("Heart rate per block (* p<.05, ** p<.01, *** p<.001, Tukey HSD; shown where the Holm-corrected "
                 "group effect is significant)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_hr_group_by_block.png", dpi=150); plt.close(fig)
    return an, po


def part_change(wide, out):
    """heart-rate change relative to pre: intervention - pre, post - pre"""
    w = wide.dropna(subset=BLOCKS).copy()
    w["d_int_pre"] = w["int"] - w["pre"]
    w["d_post_pre"] = w["post"] - w["pre"]
    an, po, ds = [], [], []
    for col, name in [("d_int_pre", "intervention - pre"), ("d_post_pre", "post - pre")]:
        groups = {g: x[col].values for g, x in w.groupby("group")}
        an.append(dict(change=name, **anova_table(list(groups.values()))))
        po += [dict(change=name, **r) for r in tukey_pairs(groups)]
        for g, v in groups.items():
            ds.append(dict(change=name, group=glabel(g), N=len(v), mean=v.mean(), SD=v.std(ddof=1)))
    an, po, ds = pd.DataFrame(an), pd.DataFrame(po), pd.DataFrame(ds)
    an["p_holm"] = holm(an["p"].values)
    w.to_csv(out / "table_hr_change_participant.csv", index=False, float_format="%.4g")
    ds.to_csv(out / "table_hr_change_descriptives.csv", index=False, float_format="%.4g")
    an.to_csv(out / "table_hr_change_anova.csv", index=False, float_format="%.4g")
    po.to_csv(out / "table_hr_change_posthoc_tukey.csv", index=False, float_format="%.4g")

    present = sorted(w["group"].unique())
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.2))
    for ax, (col, name) in zip(axs, [("d_int_pre", "intervention - pre"), ("d_post_pre", "post - pre")]):
        boxpanel(ax, w[["group", col]], col, "Change in heart rate (bpm)", present,
                 an.loc[an.change == name, "p_holm"].iloc[0], po[po.change == name])
        ax.axhline(0, color="grey", ls=":", lw=0.8)
        ax.set_title(name.capitalize())
    fig.suptitle("Change in heart rate relative to pre (stars: Tukey HSD, shown where the Holm-corrected group effect "
                 "is significant)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_hr_change.png", dpi=150); plt.close(fig)
    return ds, an, po


def part_within(wide, out):
    """block changes within each group (paired t-tests, Holm across all tests)"""
    rows = []
    for g, x in wide.dropna(subset=BLOCKS).groupby("group"):
        for a, b in [("pre", "int"), ("int", "post"), ("pre", "post")]:
            diff = x[b].values - x[a].values
            t = stats.ttest_rel(x[b].values, x[a].values)
            rows.append(dict(group=glabel(g), contrast=f"{BLOCK_LABEL[b]} - {BLOCK_LABEL[a]}", N=len(diff),
                             mean_diff=diff.mean(), t=t.statistic, df=len(diff) - 1, p=t.pvalue,
                             cohens_dz=diff.mean() / diff.std(ddof=1)))
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r["p"].values)
    r.to_csv(out / "table_hr_within_group_paired.csv", index=False, float_format="%.4g")
    return r


def part_timecourse(bins, out):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True, layout="constrained")
    for ax, b in zip(axs, BLOCKS):
        d = bins[bins["block"] == b]
        for g in sorted(d["group"].unique()):
            x = d[d["group"] == g].groupby("bin")["hr"].agg(["mean", "sem"]).reindex(range(N_BINS))
            c = group_colors[str(g)]
            ax.plot(x.index + 0.5, x["mean"], color=c, lw=1.5, label=glabel(g))
            ax.fill_between(x.index + 0.5, x["mean"] - x["sem"], x["mean"] + x["sem"], color=c, alpha=0.2, lw=0)
        ax.set_title(BLOCK_LABEL[b]); ax.set_xlabel("Time (% of block)"); ax.set_xlim(0, 100)
    axs[0].set_ylabel("Heart rate (bpm)")
    axs[-1].legend(title="", frameon=False)
    fig.savefig(out / "fig_hr_timecourse.png", dpi=150); plt.close(fig)


# =============================================================================== report
def write_report(out, log, desc, mixed, blk_an, blk_po, chg_ds, chg_an, chg_po, within):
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
    L.append(f"first and last {TRIM_S} s of every block removed (sitting down / getting up)" if TRIM_S
             else "whole blocks used (TRIM_S = None)")
    ok = log[log["status"].str.contains("ok")]
    L.append("participants per group: " + str({glabel(int(g)): n for g, n in ok.groupby("group").size().items()}))
    bad = log[~log["status"].str.contains("ok")]
    if len(bad):
        L.append("\nnot used / notes:\n" + bad.to_string(index=False))
    sec("DESCRIPTIVES (mean heart rate per block, bpm)")
    L.append(show(desc, ["group", "block", "N", "mean", "SD", "median"]))
    sec("MIXED ANOVA: group (between) x block (within); p_GG = Greenhouse-Geisser corrected (use for Block and "
        "Group x Block)")
    L.append(show(mixed, ["source", "SS", "df1", "SS_error", "df2", "F", "p_unc", "GG_epsilon", "p_GG", "partial_eta2"]))
    sec("GROUP DIFFERENCES WITHIN EACH BLOCK (one-way ANOVA; p_holm across the three blocks)")
    L.append(show(blk_an, ["block", "SS_group", "df_group", "SS_resid", "df_resid", "F", "p", "p_holm", "partial_eta2", "N"]))
    L.append("\nPost-hoc (Tukey HSD; diff = group_a - group_b, bpm):")
    L.append(show(blk_po, ["block", "group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]))
    sec("HEART-RATE CHANGE RELATIVE TO PRE (bpm)")
    L.append(show(chg_ds, ["change", "group", "N", "mean", "SD"]))
    L.append("\nGroup effect on the change (one-way ANOVA; p_holm across the two changes):")
    L.append(show(chg_an, ["change", "SS_group", "df_group", "SS_resid", "df_resid", "F", "p", "p_holm", "partial_eta2", "N"]))
    L.append("\nPost-hoc (Tukey HSD):")
    L.append(show(chg_po, ["change", "group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]))
    sec("ANOVA ASSUMPTIONS (one-way ANOVAs per block and on the changes; the mixed ANOVA uses the Greenhouse-Geisser "
        "correction for sphericity)")
    L.append(ASSUMP_NOTE)
    L.append(assumption_text(blk_an, ["block"]))
    L.append(assumption_text(chg_an, ["change"]))
    sec("BLOCK CHANGES WITHIN EACH GROUP (paired t-tests; p_holm across all tests)")
    L.append(show(within, ["group", "contrast", "N", "mean_diff", "t", "df", "p", "p_holm", "cohens_dz"]))
    (out / "stats_report_hr.txt").write_text("\n".join(L), encoding="utf-8")


# =============================================================================== main
def main():
    root = PATHHR
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-") and Path(sys.argv[1]).is_dir():
        root = Path(sys.argv[1])
    out = OUTDIR if root == PATHHR else root / "hr_python"
    out.mkdir(parents=True, exist_ok=True)

    means, bins, log = load_hr(root)
    log.to_csv(out / "hr_loading_log.csv", index=False)
    print(log["status"].value_counts().to_string())
    if means.empty:
        raise SystemExit("no heart-rate data loaded - see hr_loading_log.csv")
    means.to_csv(out / "hr_block_means.csv", index=False, float_format="%.4g")
    bins.to_csv(out / "hr_bins_participant.csv", index=False, float_format="%.4g")

    wide = means.pivot(index="subject", columns="block", values="hr")[BLOCKS]
    wide["group"] = means.drop_duplicates("subject").set_index("subject")["group"]
    wide = wide.reset_index()
    print({glabel(int(g)): n for g, n in wide.groupby("group").size().items()})

    desc = part_descriptives(means, out)
    mixed = part_mixed(wide, out)
    blk_an, blk_po = part_blocks(means, wide, out)
    chg_ds, chg_an, chg_po = part_change(wide, out)
    within = part_within(wide, out)
    part_timecourse(bins, out)
    write_report(out, log, desc, mixed, blk_an, blk_po, chg_ds, chg_an, chg_po, within)
    print(f"tables, report (stats_report_hr.txt) and figures in {out}")


if __name__ == "__main__":
    main()
