#!/usr/bin/env python3
"""
00_sample_desc.py  -  sample description, subjective load ratings (NASA-TLX items) and type of sport per group.
Cleaned-up, publication-ready version of the notebook moco_sample_desc.ipynb (same style and colours as 04-09).

Input : <INPUT_FILE> = DualTask_SampleDesc.csv (one row per participant; columns see settings)
Output: <OUTDIR> tables (CSV, optional Excel), stats_report_sample.txt and figures (PNG 300 dpi + vector PDF):
  Figure_ratings   all five questionnaire items in one panel (mental load, physical load, effort, frustration, performance):
                   mean +- SD bars per group, brackets = significant Tukey / Games-Howell pairs (only where the
                   Holm-corrected omnibus test is significant)
  Figure_sport     percentage of participants engaging in each type of exercise, per group

Analyses
  1  sample description per group and in total (age, height, weight, gender) -> table_sample_description.csv and a
     formatted 'Table 1' (M (SD), n (%)) -> table_sample_table1.csv; group differences in age/height/weight (one-way ANOVA,
     Welch if Levene p < .05) and gender (chi-square)
  2  ratings: descriptives per group; omnibus test per rating (one-way ANOVA if Levene p >= .05, else Welch ANOVA; Holm across the
     5 ratings); post-hoc Tukey HSD (ANOVA) or Games-Howell (Welch); Kruskal-Wallis + Dunn (Holm) as non-parametric check
  3  type of sport: percentage per group (missing answers are left out of the denominator)
Only scipy is needed (no pingouin / scikit-posthocs).

Usage:  python mek_MoCo_01_sample_desc.py [path-to-DualTask_SampleDesc.csv]
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

# =============================================================================== settings
INPUT_FILE = Path(r"MAINPATH/sourcedata/DualTask_SampleDesc.csv")
OUTDIR = Path(r"MAINPATH/derivatives/sample_python")
CSV_SEP = None                 # None = detect automatically
DECIMAL = ","                  # decimal separator of the csv
WRITE_EXCEL = True             # also one Excel file with all tables (needs openpyxl; skipped if missing)

GROUPS = [1, 2, 3, 4]
GROUP_NAMES = {1: "Single task cognitive", 2: "Single task motor", 3: "Dual task easy", 4: "Dual task difficult"}
group_colors = {1: "#0072B2", 2: "#56B4E9", 3: "#E69F00", 4: "#D55E00"}

ID_COL, COND_COL = "sub_id", "condition"
AGE, HEIGHT, WEIGHT, GENDER = "dt_alter_jahre", "dt_groesse_cm", "dt_gewicht_kg", "dt_geschlecht"
GENDER_CODES = {1: "Male", 2: "Female"}

# rating column -> label (the order is the order in the figure)
LOAD_RATINGS = {"dt_anst_geistig": "Mental load", "dt_anst_koerperlich": "Physical load",
                "dt_anst_anstrengung": "Effort", "dt_anst_frustration": "Frustration"}
PERF_RATINGS = {"dt_anst_leistung": "Performance"}
RATINGS = {**LOAD_RATINGS, **PERF_RATINGS}
SCALE = (0, 10)                # rating scale (0 = low / bad, 10 = high / good)

SPORT_PREFIX = "dt_sport_liste_auswahl___"
SPORTS = {1: "Dancing", 2: "Gymnastics", 3: "Martial arts", 4: "Climbing", 5: "Slackline", 6: "Parkour",
          7: "Acrobatics", 8: "Surfing", 9: "Ball sports", 10: "Skiing"}
SORT_SPORTS = True             # sort the exercise types by overall frequency in the figure

ALPHA = 0.05
DPI = 300
MM = 1 / 25.4
DOUBLE_COL = 180 * MM
FONT = "Arial"                 # falls back to Liberation Sans / DejaVu Sans if not installed
FS_AXIS, FS_TICK, FS_TITLE, FS_STAR, FS_PANEL = 10, 9, 10, 12, 13


# =============================================================================== helpers
def setup_style():
    import matplotlib.font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    family = FONT if FONT in have else ("Liberation Sans" if "Liberation Sans" in have else "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family, "font.size": FS_TICK, "axes.labelsize": FS_AXIS, "axes.titlesize": FS_TITLE,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.linewidth": 0.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 100, "savefig.dpi": DPI, "figure.constrained_layout.use": True})
    return family


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=DPI)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(order) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def fmt_p(p):
    if pd.isna(p):
        return ""
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def ptxt(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".")


def dftxt(df):
    return f"{df:.0f}" if abs(df - round(df)) < 1e-9 else f"{df:.1f}"


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def hedges_g(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (1 - 3 / (4 * (na + nb) - 9)) * (np.mean(a) - np.mean(b)) / sp if sp > 0 else np.nan


def anova_classic(samples):
    k, N = len(samples), sum(len(s) for s in samples)
    grand = np.concatenate(samples).mean()
    ssb = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
    ssw = sum(((s - s.mean()) ** 2).sum() for s in samples)
    F = (ssb / (k - 1)) / (ssw / (N - k))
    return dict(test="One-way ANOVA", F=F, df1=k - 1, df2=N - k, p=stats.f.sf(F, k - 1, N - k), eta2=ssb / (ssb + ssw))


def anova_welch(samples):
    k = len(samples)
    n = np.array([len(s) for s in samples], float)
    m = np.array([s.mean() for s in samples])
    v = np.array([s.var(ddof=1) for s in samples])
    w = n / v
    mw = (w * m).sum() / w.sum()
    lam = (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
    F = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    df2 = (k ** 2 - 1) / (3 * lam)
    eta2 = anova_classic(samples)["eta2"]                  # classical eta^2 reported for both tests
    return dict(test="Welch ANOVA", F=F, df1=k - 1, df2=df2, p=stats.f.sf(F, k - 1, df2), eta2=eta2)


def omnibus(samples):
    """Levene (median) decides: ANOVA if equal variances, Welch otherwise. Returns dict incl. Levene p."""
    lev = stats.levene(*samples, center="median")
    res = anova_classic(samples) if lev.pvalue >= ALPHA else anova_welch(samples)
    res.update(levene_p=lev.pvalue)
    return res


def tukey_table(groups):
    keys = sorted(groups)
    res = stats.tukey_hsd(*[groups[k] for k in keys])
    ci = res.confidence_interval(0.95)
    rows = []
    for i, j in combinations(range(len(keys)), 2):
        a, b = groups[keys[i]], groups[keys[j]]
        rows.append(dict(group_a=keys[i], group_b=keys[j], mean_a=a.mean(), mean_b=b.mean(), diff=res.statistic[i, j],
                         ci_low=ci.low[i, j], ci_high=ci.high[i, j], p=res.pvalue[i, j], hedges_g=hedges_g(a, b),
                         test="Tukey HSD"))
    return rows


def games_howell_table(groups):
    keys = sorted(groups)
    k = len(keys)
    rows = []
    for i, j in combinations(range(k), 2):
        a, b = groups[keys[i]], groups[keys[j]]
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        t = (a.mean() - b.mean()) / np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        p = stats.studentized_range.sf(abs(t) * np.sqrt(2), k, df)
        rows.append(dict(group_a=keys[i], group_b=keys[j], mean_a=a.mean(), mean_b=b.mean(), diff=a.mean() - b.mean(),
                         ci_low=np.nan, ci_high=np.nan, p=p, hedges_g=hedges_g(a, b), test="Games-Howell"))
    return rows


def dunn_table(groups):
    """Dunn's test on the pooled ranks (tie-corrected), Holm-adjusted over the pairs."""
    keys = sorted(groups)
    allv = np.concatenate([groups[k] for k in keys])
    N = len(allv)
    ranks = stats.rankdata(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum()
    sigma2 = (N * (N + 1) / 12 - tie / (12 * (N - 1)))
    mean_rank, start = {}, 0
    for k in keys:
        n = len(groups[k]); mean_rank[k] = ranks[start:start + n].mean(); start += n
    rows = []
    for a, b in combinations(keys, 2):
        z = (mean_rank[a] - mean_rank[b]) / np.sqrt(sigma2 * (1 / len(groups[a]) + 1 / len(groups[b])))
        rows.append(dict(group_a=a, group_b=b, z=z, p=2 * stats.norm.sf(abs(z))))
    ph = holm([r["p"] for r in rows])
    for r, p in zip(rows, ph):
        r["p_holm"] = p
    return rows


# =============================================================================== data
def load(path):
    df = pd.read_csv(path, sep=CSV_SEP, engine="python", decimal=DECIMAL, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    need = [ID_COL, COND_COL, AGE, HEIGHT, WEIGHT, GENDER] + list(RATINGS)
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SystemExit(f"columns missing in {Path(path).name}: {miss}\n  found: {list(df.columns)}")
    df[COND_COL] = pd.to_numeric(df[COND_COL].astype("string").str.strip(), errors="coerce")
    if df[COND_COL].isna().any():
        raise SystemExit("some participants have no experimental condition assigned")
    df[COND_COL] = df[COND_COL].astype(int)
    unknown = sorted(set(df[COND_COL]) - set(GROUPS))
    if unknown:
        raise SystemExit(f"unexpected condition values: {unknown} (expected {GROUPS})")
    for c in [AGE, HEIGHT, WEIGHT, GENDER] + list(RATINGS):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = sorted(set(df[GENDER].dropna()) - set(GENDER_CODES))
    if bad:
        raise SystemExit(f"unexpected gender codes {bad} (expected {list(GENDER_CODES)})")
    return df


# =============================================================================== 1 sample description
def describe(d):
    r = dict(N=d[ID_COL].nunique())
    for name, col in (("Age", AGE), ("Height_cm", HEIGHT), ("Weight_kg", WEIGHT)):
        r.update({f"{name}_Mean": d[col].mean(), f"{name}_SD": d[col].std(), f"{name}_Min": d[col].min(), f"{name}_Max": d[col].max()})
    r.update(Male_N=int((d[GENDER] == 1).sum()), Female_N=int((d[GENDER] == 2).sum()), Gender_Missing_N=int(d[GENDER].isna().sum()))
    valid = d[GENDER].notna().sum()
    r["Female_Percent"] = r["Female_N"] / valid * 100 if valid else np.nan
    return r


def part_sample(df, out, report):
    rows = [dict(Group="Total sample", **describe(df))] + [dict(Group=GROUP_NAMES[g], **describe(df[df[COND_COL] == g])) for g in GROUPS]
    desc = pd.DataFrame(rows)
    desc.to_csv(out / "table_sample_description.csv", index=False, float_format="%.4g")

    def ms(d, c):
        return f"{d[c].mean():.1f} ({d[c].std():.1f})"
    t1 = []
    for lab, c in (("Age (years), M (SD)", AGE), ("Height (cm), M (SD)", HEIGHT), ("Weight (kg), M (SD)", WEIGHT)):
        samples = {g: df.loc[df[COND_COL] == g, c].dropna().values for g in GROUPS}
        om = omnibus(list(samples.values()))
        t1.append(dict(Variable=lab, Total=ms(df, c), **{GROUP_NAMES[g]: ms(df[df[COND_COL] == g], c) for g in GROUPS},
                       Test=f"{om['test']}: F({dftxt(om['df1'])}, {dftxt(om['df2'])}) = {om['F']:.2f}, {ptxt(om['p'])}"))
    ct = pd.crosstab(df[COND_COL], df[GENDER].map(GENDER_CODES))
    chi = stats.chi2_contingency(ct.values)
    t1.append(dict(Variable="Female, n (%)", Total=f"{(df[GENDER] == 2).sum()} ({(df[GENDER] == 2).mean() * 100:.0f}%)",
                   **{GROUP_NAMES[g]: f"{(df.loc[df[COND_COL] == g, GENDER] == 2).sum()} ({(df.loc[df[COND_COL] == g, GENDER] == 2).mean() * 100:.0f}%)" for g in GROUPS},
                   Test=f"chi-square({chi[2]}) = {chi[0]:.2f}, {ptxt(chi[1])}"))
    t1 = pd.DataFrame(t1)
    t1.insert(1, "N", ["", "", "", ""]); t1.loc[0, "N"] = f"total {len(df)}; " + ", ".join(f"{GROUP_NAMES[g]} {(df[COND_COL] == g).sum()}" for g in GROUPS)
    t1.to_csv(out / "table_sample_table1.csv", index=False)
    gd = pd.crosstab(df[COND_COL].map(GROUP_NAMES), df[GENDER].map(GENDER_CODES), margins=True)
    gd.to_csv(out / "table_gender_distribution.csv")
    miss = df[[ID_COL, COND_COL, AGE, HEIGHT, WEIGHT, GENDER] + list(RATINGS)].isna().sum().rename("Missing_N").reset_index()
    miss.columns = ["Variable", "Missing_N"]; miss["Missing_percent"] = miss["Missing_N"] / len(df) * 100
    miss.to_csv(out / "table_missing_data.csv", index=False, float_format="%.3g")
    report += ["SAMPLE DESCRIPTION", "=" * 60, t1.drop(columns="N").to_string(index=False), "", "Gender x group:", gd.to_string(), "",
               "Missing data (variables with missing values):", miss[miss["Missing_N"] > 0].to_string(index=False) or "none", ""]
    return desc, t1, gd, miss


# =============================================================================== 2 ratings
def part_ratings(df, out, report):
    long = df.melt(id_vars=[ID_COL, COND_COL], value_vars=list(RATINGS), var_name="col", value_name="score")
    long["rating"] = long["col"].map(RATINGS)
    long.drop(columns="col").to_csv(out / "table_ratings_long.csv", index=False)
    desc = (long.groupby(["rating", COND_COL])["score"].agg(N="count", mean="mean", SD="std", median="median", min="min", max="max")
            .reset_index())
    desc["group"] = desc[COND_COL].map(GROUP_NAMES)
    desc.drop(columns=COND_COL).to_csv(out / "table_ratings_descriptives.csv", index=False, float_format="%.4g")
    om_rows, ph_rows, kw_rows, dn_rows = [], [], [], []
    for rating in RATINGS.values():
        d = long[long["rating"] == rating].dropna(subset=["score"])
        groups = {g: x["score"].values for g, x in d.groupby(COND_COL)}
        om = omnibus(list(groups.values()))
        om_rows.append(dict(rating=rating, N=len(d), **om))
        for r in (tukey_table(groups) if om["test"] == "One-way ANOVA" else games_howell_table(groups)):
            ph_rows.append(dict(rating=rating, **r))
        h = stats.kruskal(*groups.values())
        kw_rows.append(dict(rating=rating, H=h.statistic, df=len(groups) - 1, p=h.pvalue))
        for r in dunn_table(groups):
            dn_rows.append(dict(rating=rating, **r))
    om = pd.DataFrame(om_rows); om["p_holm"] = holm(om["p"].values)
    kw = pd.DataFrame(kw_rows); kw["p_holm"] = holm(kw["p"].values)
    ph, dn = pd.DataFrame(ph_rows), pd.DataFrame(dn_rows)
    for t in (ph, dn):
        for c in ("group_a", "group_b"):
            t[c] = t[c].map(GROUP_NAMES)
    om.to_csv(out / "table_ratings_omnibus.csv", index=False, float_format="%.4g")
    ph.to_csv(out / "table_ratings_posthoc.csv", index=False, float_format="%.4g")
    kw.to_csv(out / "table_ratings_kruskal.csv", index=False, float_format="%.4g")
    dn.to_csv(out / "table_ratings_dunn.csv", index=False, float_format="%.4g")
    report += ["RATINGS: group differences (Holm across the 5 ratings)", "=" * 60]
    for _, r in om.iterrows():
        report.append(f"{r['rating']:<14} {r['test']:<13} F({dftxt(r['df1'])}, {dftxt(r['df2'])}) = {r['F']:.2f}, {ptxt(r['p'])}, "
                      f"p_Holm {'< .001' if r['p_holm'] < 0.001 else '= ' + fmt_p(r['p_holm'])}, eta2 = {r['eta2']:.2f}  (Levene {ptxt(r['levene_p'])})")
    report += ["", "Post-hoc pairs (Tukey HSD after ANOVA, Games-Howell after Welch), only p < .05:"]
    sig = ph[ph["p"] < ALPHA]
    report.append(sig[["rating", "group_a", "group_b", "diff", "p", "hedges_g", "test"]].to_string(index=False, float_format="%.3f") if len(sig) else "none")
    report += ["", "Kruskal-Wallis (Holm across the 5 ratings):", kw.to_string(index=False, float_format="%.4f"), ""]
    return long, om, ph, kw, dn


# =============================================================================== sports
def part_sports(df, out, report):
    cols = {c: n for k, n in SPORTS.items() for c in [f"{SPORT_PREFIX}{k}"] if c in df.columns}
    if not cols:
        report += ["SPORT: no columns starting with " + SPORT_PREFIX + " found -> skipped", ""]
        return None
    rows = []
    for g in GROUPS:
        d = df[df[COND_COL] == g]
        for c, name in cols.items():
            v = pd.to_numeric(d[c], errors="coerce").dropna()
            rows.append(dict(group=g, exercise=name, N_valid=len(v), n_yes=int((v == 1).sum()), percent=(v == 1).mean() * 100 if len(v) else np.nan))
    sp = pd.DataFrame(rows)
    sp.assign(group=sp["group"].map(GROUP_NAMES)).to_csv(out / "table_sport_percentages.csv", index=False, float_format="%.4g")
    piv = sp.pivot(index="exercise", columns="group", values="percent").rename(columns=GROUP_NAMES)
    report += ["TYPE OF SPORT (% of participants per group)", "=" * 60, piv.round(1).to_string(), ""]
    return sp


# =============================================================================== figures
def panel_letter(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold", ha="right", va="bottom")


def pair_levels():
    pairs = [(a, b) for a, b in combinations(GROUPS, 2)]
    order = sorted(pairs, key=lambda k: (GROUPS.index(k[1]) - GROUPS.index(k[0]), GROUPS.index(k[0])))
    return {k: i for i, k in enumerate(order)}


def fig_ratings(long, om, ph, out):
    """one panel for the whole questionnaire: mean +- SD bars per group; brackets = significant post-hoc pairs."""
    ratings = list(RATINGS.values())
    levels = pair_levels()
    n = len(GROUPS); w = 0.8 / n
    stat = long.groupby(["rating", COND_COL])["score"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 3.9))
    pos = {}
    for k, rating in enumerate(ratings):
        for gi, g in enumerate(GROUPS):
            x = k + (gi - (n - 1) / 2) * w
            pos[(k, g)] = x
            m, sd = stat.loc[(rating, g), "mean"], stat.loc[(rating, g), "std"]
            ax.bar(x, m, width=w * .92, color=group_colors[g], edgecolor="k", linewidth=.6, zorder=2)
            ax.errorbar(x, m, yerr=sd, color="k", capsize=2.5, lw=.9, capthick=.9, zorder=3)
    base = max(SCALE[1], float((stat["mean"] + stat["std"]).max()) + 0.2)
    step = 0.055 * (SCALE[1] - SCALE[0])
    top = base
    for k, rating in enumerate(ratings):
        o = om[om["rating"] == rating]
        if o.empty or not (o["p_holm"].iloc[0] < ALPHA):
            continue
        for _, r in ph[(ph["rating"] == rating) & (ph["p"] < ALPHA)].iterrows():
            a_ = [g for g in GROUPS if GROUP_NAMES[g] == r["group_a"]][0]; b_ = [g for g in GROUPS if GROUP_NAMES[g] == r["group_b"]][0]
            y = base + step * (levels[(a_, b_)] + 1)
            x1, x2 = pos[(k, a_)], pos[(k, b_)]
            ax.plot([x1, x1, x2, x2], [y - step * .25, y, y, y - step * .25], color="k", lw=.7, clip_on=False)
            ax.text((x1 + x2) / 2, y - step * .12, stars(r["p"]), ha="center", va="bottom", fontsize=FS_STAR - 4)
            top = max(top, y + step * .8)
    ax.set_ylim(SCALE[0], top + step * .3)
    ax.set_yticks(range(SCALE[0], SCALE[1] + 1))
    ax.spines["left"].set_bounds(SCALE[0], SCALE[1])
    ax.yaxis.grid(True, alpha=.25, zorder=0); ax.set_axisbelow(True)
    ax.set_xticks(range(len(ratings)))
    ax.set_xticklabels([r if r != "Performance" else "Performance\n(0 = bad, 10 = good)" for r in ratings], fontsize=FS_TICK)
    ax.set_xlim(-.6, len(ratings) - .4)
    ax.set_ylabel("Rating (0 = low, 10 = high), mean \u00b1 SD")
    fig.legend(handles=[Patch(facecolor=group_colors[g], edgecolor="k", label=GROUP_NAMES[g]) for g in GROUPS],
               loc="outside lower center", ncol=4, frameon=False, fontsize=FS_TICK)
    save(fig, out, "Figure_ratings")


def fig_sport(sp, df, out):
    order = list(SPORTS.values())
    order = [e for e in order if e in set(sp["exercise"])]
    if SORT_SPORTS:
        tot = sp.groupby("exercise")["n_yes"].sum()
        order = sorted(order, key=lambda e: -tot[e])
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 3.6))
    n = len(GROUPS); w = 0.8 / n
    x = np.arange(len(order))
    for gi, g in enumerate(GROUPS):
        v = sp[sp["group"] == g].set_index("exercise").reindex(order)["percent"].values
        ax.bar(x + (gi - (n - 1) / 2) * w, v, width=w * .95, color=group_colors[g], edgecolor="k", linewidth=.6,
               label=f"{GROUP_NAMES[g]} (n = {(df[COND_COL] == g).sum()})")
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Participants engaging in exercise (%)")
    top = np.nanmax(sp["percent"]); ax.set_ylim(0, max(10, np.ceil(top / 10) * 10))
    ax.set_xlim(-.6, len(order) - .4)
    ax.yaxis.grid(True, alpha=.25); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper right")
    save(fig, out, "Figure_sport")


# =============================================================================== main
def main(path=INPUT_FILE, out=OUTDIR):
    path, out = Path(path), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    family = setup_style()
    df = load(path)
    print(f"font: {family}; {len(df)} participants; groups: " + ", ".join(f"{GROUP_NAMES[g]} {(df[COND_COL] == g).sum()}" for g in GROUPS))
    report = ["SAMPLE DESCRIPTION, RATINGS AND SPORT", f"file: {path.name}", ""]
    desc, t1, gd, miss = part_sample(df, out, report)
    long, om, ph, kw, dn = part_ratings(df, out, report)
    sp = part_sports(df, out, report)
    for name, fn in (("Figure_ratings", lambda: fig_ratings(long, om, ph, out)),
                     ("Figure_sport", lambda: fig_sport(sp, df, out) if sp is not None else print("sport figure skipped"))):
        try:
            fn()
        except Exception as e:
            import traceback
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
            print("   " + traceback.format_exc().strip().splitlines()[-3].strip())
    (out / "stats_report_sample.txt").write_text("\n".join(report), encoding="utf-8")
    if WRITE_EXCEL:
        try:
            with pd.ExcelWriter(out / "sample_results.xlsx") as xw:
                for name, t in (("Sample description", desc), ("Table 1", t1), ("Gender", gd.reset_index()), ("Missing", miss),
                                ("Ratings omnibus", om), ("Ratings posthoc", ph), ("Kruskal-Wallis", kw), ("Dunn", dn)):
                    t.to_excel(xw, sheet_name=name, index=False)
                if sp is not None:
                    sp.assign(group=sp["group"].map(GROUP_NAMES)).to_excel(xw, sheet_name="Sport", index=False)
        except Exception as e:
            print(f"Excel file not written ({type(e).__name__}: {e})")
    print("\n".join(report)); print(f"\nall files in {out}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-") and Path(a).exists()]       # ignores Jupyter's --f=...
    main(*(args[:1]))
