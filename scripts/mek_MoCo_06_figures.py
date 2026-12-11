#%%!/usr/bin/env python3
"""
08_publication_figures.py  -  publication-quality versions of the pre/post figures.

Does NOT recompute anything: it reads the files written by 07_prepost_stats.py
  prepost_participants.csv, table_pp_within_group_change.csv, table_pp_contrasts.csv
so the figures always match the tables (including exclusions). Run 07 first.

ALSO: heart rate (06), story-question accuracy (05) and gait (04) -> see the sections at the end of this docstring.

Figures (PNG at 300 dpi + vector PDF with editable text), written to <OUTDIR>/publication/
  Figure_prepost_boxplots   primary outcomes: one box for pre and one for post in every group, participant dots,
                            stars (within-group paired t-test, Holm) all on one line      [panels A-C]
  Figure_prepost_lines      same data as paired lines per participant with mean and 95% CI  [3 rows x 4 groups]
  Figure_prepost_means      group mean pre -> post as one line per group, 95% CI, three panels (VS RT, Go/NoGo d', Go/NoGo RT)
  Figure_contrasts          planned contrasts H1-H3, standardised, 95% CI                    [panels A-C]
  Figure_S_secondary_boxplots   Go/NoGo accuracy and hit rate (supplement)
  figure_captions_draft.txt     caption drafts with the sample sizes

Manipulation checks (read the tables/figure data of 04/05/06; every section is skipped if its folder is missing)
  <HR_DIR>/publication/   Figure_HR_blocks (A: HR per block and group, brackets = Tukey, significant pairs of the
                          intervention block), Figure_HR_timecourse (mean +- SEM over the course of each block)
  <ACC_DIR>/publication/  Figure_accuracy (A: accuracy per group + Tukey brackets, B: accuracy per question)
  <GAIT_DIR>/stats_python/publication/
                          Figure_gait_elements (A-C: element duration, cadence, stride time per element and group),
                          Figure_gait_wholelap (whole-lap values), Figure_gait_laps (development over laps)
  Brackets always sit at the same heights (one level per group pair), only significant pairs are drawn, and only
  where the omnibus test (Holm-corrected for gait) is significant.

Sizes follow common journal widths (DOUBLE_COL = 180 mm, SINGLE_COL = 85 mm); change them below.
Usage:  python 08_publication_figures.py [path-to-07-output-folder] [gait=PATH] [hr=PATH] [acc=PATH]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

#%% =============================================================================== settings
INDIR = Path(r"MAINPATH/derivatives/beh/prepost_python")     # output folder of 07_prepost_stats.py

GAIT_DIR = Path(r"MAINPATH/derivatives/gait/gait_matlab")      # input of 04 (stats in stats_python/)
HR_DIR = Path(r"MAINPATH/derivatives/hr/hr_python")            # output folder of 06
ACC_DIR = Path(r"MAINPATH/derivatives/beh/accuracy_python")     # output folder of 05
GAIT_SCRIPT = Path(__file__).with_name("04_group_stats.py") if "__file__" in globals() else Path("04_group_stats.py")

DPI = 300
MM = 1 / 25.4
SINGLE_COL, DOUBLE_COL = 85 * MM, 180 * MM            # inches
FONT = "Arial"                                         # falls back to DejaVu Sans if not installed
FS_AXIS, FS_TICK, FS_TITLE, FS_STAR, FS_PANEL = 10, 9, 10, 12, 13

GROUPS = [1, 2, 3, 4]
GROUP_LABELS = {1: "Single task\ncognitive", 2: "Single task\nmotor", 3: "Dual task\neasy", 4: "Dual task\ndifficult"}
GROUP_NAMES = {1: "single task cognitive", 2: "single task motor", 3: "dual task easy", 4: "dual task difficult"}
group_colors = {1: "#0072B2", 2: "#56B4E9", 3: "#E69F00", 4: "#D55E00"}

# measure: (panel title, y label)
PRIMARY = {
    "vs_rt":      ("Visual search speed", "Median RT (s)"),
    "gng_dprime": ("Go/NoGo sensitivity", "d\u2032"),
    "gng_rt":     ("Go/NoGo speed", "Median RT of hits (s)"),
}
SECONDARY = {
    "gng_acc": ("Go/NoGo accuracy", "Proportion correct"),
    "gng_hit": ("Go/NoGo hit rate", "Hit rate"),
}
HYP_SHORT = {"H1 movement vs seated cognitive": "H1\nmovement vs.\nseated cognitive",
             "H2 dual task vs single task": "H2\ndual task vs.\nsingle task",
             "H3 high vs low sensorimotor load": "H3\nhigh vs. low\nsensorimotor load"}
CONTRAST_LABELS = {"vs_rt": "Visual search RT", "gng_dprime": "Go/NoGo d\u2032", "gng_rt": "Go/NoGo RT"}
HYP_DIRECTION = {"H1 movement vs seated cognitive": ("seated", "movement"),       # (negative side, positive side)
                 "H2 dual task vs single task": ("single task", "dual task"),
                 "H3 high vs low sensorimotor load": ("low load", "high load")}
ALPHA = 0.05
BORDERLINE_P = 0.10          # contrasts with ALPHA <= p < BORDERLINE_P get a dot (set None to switch the marker off)
BORDERLINE_MARK = "\u2022"   # bullet; use "\u2020" (dagger) for the APA-style marker
CI_TXT, SIDED_TXT = "95%", "two-sided"       # overwritten from table_pp_contrasts.csv (ci_level / sidedness) when 07 wrote them
STD_YLIM = (-1.3, 1.3)        # y range of Figure_prepost_means for the standardised data (None = automatic)

#%%

def setup_style():
    import matplotlib.font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    family = FONT if FONT in have else ("Liberation Sans" if "Liberation Sans" in have else "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family, "font.size": FS_TICK, "axes.labelsize": FS_AXIS, "axes.titlesize": FS_TITLE,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.linewidth": 0.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",       # text stays editable in vector files
        "figure.dpi": 100, "savefig.dpi": DPI, "figure.constrained_layout.use": True,
    })
    return family


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=DPI)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def wide(part, m):
    d = part.dropna(subset=[m])
    if d.empty:
        raise ValueError(f"no valid values of '{m}' in prepost_participants.csv (all NaN - exclusion too strict?)")
    w = d.pivot_table(index=["subject", "group"], columns="time", values=m, aggfunc="first").reset_index()
    return w.dropna(subset=["pre", "post"])


def panel_letter(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold", ha="right", va="bottom")


def box_panel(ax, w, within, m, title, ylabel, letter=None):
    rng = np.random.default_rng(1)
    for i, g in enumerate(GROUPS):
        x = w[w["group"] == g]
        col = group_colors[g]
        for off, t, alpha in ((-.2, "pre", .35), (.2, "post", .95)):
            pos = i + off
            bp = ax.boxplot(x[t].values, positions=[pos], widths=.34, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.6), whiskerprops=dict(color="k", lw=.9),
                            capprops=dict(color="k", lw=.9), boxprops=dict(edgecolor="k", lw=.9))
            bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(alpha)
            ax.scatter(pos + rng.uniform(-.08, .08, len(x)), x[t], s=5, color="k", alpha=.4, zorder=3, linewidths=0)
    lo, hi = w[["pre", "post"]].values.min(), w[["pre", "post"]].values.max()
    span = hi - lo
    ax.set_ylim(lo - 0.05 * span, hi + 0.2 * span)
    for i, g in enumerate(GROUPS):                       # all stars on one line
        k = within[(within["measure"] == m) & (within["group"] == g)]
        if len(k):
            s = stars(k["p_holm"].iloc[0])
            ax.text(i, hi + 0.07 * span, s, ha="center", va="bottom", fontsize=FS_STAR if s != "n.s." else FS_TICK)
    ax.set_xticks([i + off for i in range(len(GROUPS)) for off in (-.2, .2)])      # Pre / Post under every box
    ax.set_xticklabels(["Pre", "Post"] * len(GROUPS), fontsize=FS_TICK - 2.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-.6, len(GROUPS) - .4)
    ax.set_ylabel(ylabel); ax.set_title(title, pad=8)
    if letter:
        panel_letter(ax, letter)


def fig_boxplots(part, within, measures, out, name, letters=True):
    n = len(measures)
    fig, axes = plt.subplots(1, n, figsize=(DOUBLE_COL if n > 2 else SINGLE_COL * 2 * 0.9, 3.5))
    axes = np.atleast_1d(axes)
    for ax, (m, (title, ylabel)), L in zip(axes, measures.items(), "ABCDEF"):
        box_panel(ax, wide(part, m), within, m, title, ylabel, L if letters else None)
    fig.legend(handles=[Patch(facecolor=group_colors[g], edgecolor="k", label=GROUP_NAMES[g].capitalize()) for g in GROUPS],
               loc="outside lower center", ncol=4 if n > 2 else 2, frameon=False, fontsize=FS_TICK)
    save(fig, out, name)


def fig_lines(part, within, measures, out, name):
    nrow = len(measures)
    fig, axes = plt.subplots(nrow, 4, figsize=(DOUBLE_COL, 2.2 * nrow + 0.4), sharey="row")
    axes = np.atleast_2d(axes)
    for r, (m, (title, ylabel)) in enumerate(measures.items()):
        w = wide(part, m)
        for c, g in enumerate(GROUPS):
            ax, x, col = axes[r, c], w[w["group"] == g], group_colors[g]
            for _, row in x.iterrows():
                ax.plot([0, 1], [row["pre"], row["post"]], color="grey", alpha=.35, lw=.6)
            for t, vals in ((0, x["pre"]), (1, x["post"])):
                ci = stats.t.ppf(.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals))
                ax.errorbar(t, vals.mean(), yerr=ci, color=col, marker="o", ms=5, capsize=3, lw=1.6, zorder=5)
            ax.plot([0, 1], [x["pre"].mean(), x["post"].mean()], color=col, lw=2, zorder=4)
            k = within[(within["measure"] == m) & (within["group"] == g)]
            if len(k):
                s = stars(k["p_holm"].iloc[0])
                ax.text(.5, 1.0, s, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=FS_STAR if s != "n.s." else FS_TICK)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Pre", "Post"]); ax.set_xlim(-.4, 1.4)
            if r == 0:
                ax.set_title(GROUP_LABELS[g].replace("\n", " "), pad=14, fontsize=FS_TITLE - 1)
            if c == 0:
                ax.set_ylabel(f"{title}\n{ylabel}")
        panel_letter(axes[r, 0], "ABCDEF"[r])
    save(fig, out, name)


def fig_means(part, within, measures, out, name, ylim=None):
    """one panel per outcome; one line per group from the pre mean to the post mean (mean +- 95% CI)."""
    n = len(measures)
    fig, axes = plt.subplots(1, n, figsize=(DOUBLE_COL, 3.4))
    axes = np.atleast_1d(axes)
    offs = np.linspace(-.12, .12, len(GROUPS))                  # tiny x offsets so the error bars do not overlap
    for ax, (m, (title, ylabel)), L in zip(axes, measures.items(), "ABCDEF"):
        w = wide(part, m)
        for off, g in zip(offs, GROUPS):
            x, col = w[w["group"] == g], group_colors[g]
            mu = [x["pre"].mean(), x["post"].mean()]
            ci = [stats.t.ppf(.975, len(x) - 1) * x[t].std(ddof=1) / np.sqrt(len(x)) for t in ("pre", "post")]
            ax.errorbar([0 + off, 1 + off], mu, yerr=ci, color=col, marker="o", ms=5.5, lw=2, capsize=3,
                        elinewidth=1.1, zorder=4, label=GROUP_NAMES[g].capitalize())
            k = within[(within["measure"] == m) & (within["group"] == g)]
            if len(k) and k["p_holm"].iloc[0] < ALPHA:             # star next to the post mean = significant pre-post change
                ax.text(1.16 + off * 0.3, mu[1], stars(k["p_holm"].iloc[0]), color=col, ha="left", va="center",
                        fontsize=FS_STAR, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pre", "Post"]); ax.set_xlim(-.3, 1.55)
        ax.set_title(title, pad=8)
        if ylim is None or L == "A":                          # standardised version (ylim set): one shared y label, on panel A only
            ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
            ax.set_yticks(np.arange(np.ceil(ylim[0] / 0.5) * 0.5, ylim[1] + 1e-9, 0.5))     # ticks at multiples of 0.5 inside the range
            ax.axhline(0, color="grey", lw=.6, ls=":", zorder=0)
        panel_letter(ax, L)
    fig.legend(handles=[Patch(facecolor=group_colors[g], label=GROUP_NAMES[g].capitalize()) for g in GROUPS],
               loc="outside lower center", ncol=4, frameon=False, fontsize=FS_TICK)
    save(fig, out, name)


def fig_contrasts(con, out, name):
    prim = con[con["measure"].isin(PRIMARY)]
    hyps = list(HYP_SHORT)
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL, 2.9), sharey=True)
    ms = list(PRIMARY)
    for ax, h, L in zip(axes, hyps, "ABC"):
        for i, m in enumerate(ms):
            r = prim[(prim["measure"] == m) & (prim["hypothesis"] == h)].iloc[0]
            lo, hi, e = r["morris_ci_low"], r["morris_ci_high"], r["morris_d"]      # Morris (2008) d, bootstrap CI
            ax.errorbar(e, len(ms) - 1 - i, xerr=[[e - lo], [hi - e]], fmt="o", color="k", ms=5, capsize=3, lw=1.3)
            if r["p"] < ALPHA:
                ax.text(hi, len(ms) - 1 - i + .15, stars(r["p"]), ha="left", fontsize=FS_STAR)
            elif BORDERLINE_P and r["p"] < BORDERLINE_P:                       # borderline: same place as the stars
                ax.text(hi, len(ms) - 1 - i + .15, BORDERLINE_MARK, ha="left", va="baseline", fontsize=FS_STAR + 4)
        x0, x1 = ax.get_xlim(); ax.set_xlim(x0, x1 + 0.07 * (x1 - x0))          # room for the stars / dot at the right end
        ax.axvline(0, color="k", lw=.8, ls="--")
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels([CONTRAST_LABELS.get(m, PRIMARY[m][0]) for m in ms][::-1])
        ax.set_ylim(-1.05, len(ms) - .4)                                       # room for the direction labels
        ax.set_title(HYP_SHORT[h], pad=6, fontsize=FS_TITLE - 1)
        neg, pos = HYP_DIRECTION.get(h, ("", ""))
        ax.set_xlabel("Difference in improvement")
        tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(0.03, -0.8, f"\u2190 {neg}\nimproved more", transform=tr, ha="left", va="center",
                fontsize=FS_TICK - 1, color="0.35", linespacing=1.0, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        ax.text(0.97, -0.8, f"{pos} \u2192\nimproved more", transform=tr, ha="right", va="center",
                fontsize=FS_TICK - 1, color="0.35", linespacing=1.0, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        panel_letter(ax, L)
    save(fig, out, name)


def captions(part, within, out):
    n = {g: part[(part.group == g)].dropna(subset=["vs_rt"]).subject.nunique() for g in GROUPS}
    n_gng = {g: part[(part.group == g)].dropna(subset=["gng_dprime"]).subject.nunique() for g in GROUPS}
    ns = lambda d: ", ".join(f"{GROUP_NAMES[g]} n = {d[g]}" for g in GROUPS)
    txt = f"""Figure_prepost_boxplots (draft caption)
Pre- and post-intervention performance in the (A) visual search task, (B) auditory Go/NoGo task (sensitivity d') and (C) Go/NoGo reaction time. Boxes show the median and interquartile range, whiskers 1.5 x IQR (pre: light, post: dark); dots are individual participants. Stars indicate within-group pre-post differences (paired t-test, Holm-corrected across groups; * p < .05, ** p < .01, *** p < .001, n.s. = not significant). Visual search: {ns(n)}. Go/NoGo: {ns(n_gng)}.

Figure_prepost_lines (draft caption)
Individual pre-post changes (grey lines) with group means and 95% confidence intervals for the same outcomes as above. Stars as above.

Figure_prepost_means (draft caption)
Pre-to-post change of the group means in the (A) visual search task (median RT), (B) Go/NoGo sensitivity (d') and (C) Go/NoGo reaction time. Lines connect the pre and post means of each group; error bars are 95% confidence intervals. Stars next to the post mean mark a significant within-group pre-post difference (paired t-test, Holm-corrected across groups; * p < .05, ** p < .01, *** p < .001). Visual search: {ns(n)}. Go/NoGo: {ns(n_gng)}.

Figure_contrasts (draft caption)
Planned contrasts on the pre-to-post change: (A) H1, movement groups vs. single task cognitive; (B) H2, dual task groups vs. single task groups; (C) H3, dual task difficult vs. dual task easy. Estimates from the linear mixed model are shown as improvement (positive = first set of groups improved more; RT changes sign-reversed) expressed as Morris' d (difference in pre-to-post change divided by the pooled pre-intervention SD, with small-sample correction), with {CI_TXT} bootstrap confidence intervals. Stars mark {SIDED_TXT} p < .05 and a dot (\u2022) marks .05 \u2264 p < .10 (borderline) (mixed-model contrast, {'directed hypotheses; ' if SIDED_TXT == 'one-sided' else ''}not corrected for the three outcomes).
"""
    (out / "figure_captions_draft.txt").write_text(txt, encoding="utf-8")



# =============================================================================== shared helpers for the manipulation checks
def wrap_label(name):
    """two-line x tick labels that do not collide: 'Dual task easy' -> 'Dual task' / 'easy'."""
    words = name.split()
    return name if len(words) < 3 else " ".join(words[:2]) + "\n" + " ".join(words[2:]) if words[0] == "Dual" \
        else " ".join(words[:1]) + "\n" + " ".join(words[1:])


def pair_levels(keys):
    """one fixed level per group pair (shorter spans lower), so that brackets have the same height in every panel."""
    order = sorted(keys, key=lambda k: (k[1] - k[0], k[0]))
    return {k: i for i, k in enumerate(order)}


def draw_pair_brackets(ax, sig, levels, y0, step):
    """sig: list of (x1, x2, p) (significant pairs only). Returns the top y used (None if nothing drawn)."""
    top = None
    gap = max(1.0, 1.6 * FS_STAR / 16)                  # distance between bracket levels grows with the star size
    for x1, x2, p in sig:
        y = y0 + step * gap * (levels[(x1, x2)] + 1)
        ax.plot([x1, x1, x2, x2], [y - step * .25, y, y, y - step * .25], color="k", lw=.8, clip_on=False)
        ax.text((x1 + x2) / 2, y - step * .05, stars(p), ha="center", va="bottom", fontsize=FS_STAR - 1)
        top = max(top or y, y + step * gap * .9)
    return top


def boxes_dodged(ax, df, cats, gcol, groups, colors, value="value", xcol="cat", width=0.8, dots=True, seed=1):
    """boxes for every category (x) and group (hue, dodged). Returns {(cat_index, group): x position}."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    w = width / n
    pos = {}
    for k, c in enumerate(cats):
        for gi, g in enumerate(groups):
            x = k + (gi - (n - 1) / 2) * w
            pos[(k, g)] = x
            v = df[(df[xcol] == c) & (df[gcol] == g)][value].dropna().values
            if len(v) == 0:
                continue
            bp = ax.boxplot(v, positions=[x], widths=w * .85, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.4), whiskerprops=dict(color="k", lw=.8),
                            capprops=dict(color="k", lw=.8), boxprops=dict(edgecolor="k", lw=.8))
            bp["boxes"][0].set_facecolor(colors[g])
            if dots:
                ax.scatter(x + rng.uniform(-w * .25, w * .25, len(v)), v, s=4, color="k", alpha=.35, zorder=3, linewidths=0)
    return pos


def sig_pairs_from_table(post, positions, labels, keycols=None, p_col="p_tukey"):
    """post: Tukey table rows of ONE test (group_a, group_b, p_tukey). positions: label -> x. Returns significant pairs."""
    out = []
    for _, r in post.iterrows():
        if r[p_col] < ALPHA:
            a, b = positions[r["group_a"]], positions[r["group_b"]]
            out.append((min(a, b), max(a, b), r[p_col]))
    return out


# =============================================================================== heart rate
HR_BLOCKS = ["pre", "int", "post"]
HR_BLOCK_LABEL = {"pre": "Pre", "int": "Intervention", "post": "Post"}
HR_GROUP_NAMES = {1: "Single task cognitive", 2: "Single task motor", 3: "Dual task easy", 4: "Dual task difficult"}


def hr_figures(hr_dir):
    out = hr_dir / "publication"; out.mkdir(exist_ok=True)
    bm = pd.read_csv(hr_dir / "hr_block_means.csv")
    post = pd.read_csv(hr_dir / "table_hr_group_by_block_posthoc_tukey.csv")
    anova = pd.read_csv(hr_dir / "table_hr_group_by_block_anova.csv")
    groups = [g for g in GROUPS if g in set(bm["group"])]
    name2x = {HR_GROUP_NAMES[g]: i for i, g in enumerate(groups)}

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * .62, 3.6))
    bm["cat"] = bm["block"]
    pos = boxes_dodged(ax, bm, HR_BLOCKS, "group", groups, group_colors, value="hr", width=0.82)
    lo, hi = bm["hr"].min(), bm["hr"].max()
    step = 0.075 * (hi - lo)
    levels = pair_levels([(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))])
    top = hi
    for k, b in enumerate(HR_BLOCKS):
        a = anova[anova["block"] == b]
        sig = []
        if len(a) and a["p_holm"].iloc[0] < ALPHA:
            for _, r in post[post["block"] == b].iterrows():
                if r["p_tukey"] < ALPHA:
                    ga = [g for g in groups if HR_GROUP_NAMES[g] == r["group_a"]][0]
                    gb = [g for g in groups if HR_GROUP_NAMES[g] == r["group_b"]][0]
                    i, j = sorted((groups.index(ga), groups.index(gb)))
                    sig.append((pos[(k, groups[i])], pos[(k, groups[j])], r["p_tukey"], (i, j)))
        for x1, x2, p, key in sig:
            y = hi + step * (levels[key] + 1)
            ax.plot([x1, x1, x2, x2], [y - step * .25, y, y, y - step * .25], color="k", lw=.8)
            ax.text((x1 + x2) / 2, y - step * .05, stars(p), ha="center", va="bottom", fontsize=FS_STAR - 1)
            top = max(top, y + step * .9)
    ax.set_ylim(lo - 0.04 * (hi - lo), top + step * .3)
    ax.set_xticks(range(len(HR_BLOCKS))); ax.set_xticklabels([HR_BLOCK_LABEL[b] for b in HR_BLOCKS])
    ax.set_xlim(-.55, len(HR_BLOCKS) - .45)
    ax.set_ylabel("Heart rate (bpm)")
    fig.legend(handles=[Patch(facecolor=group_colors[g], edgecolor="k", label=HR_GROUP_NAMES[g]) for g in groups],
               loc="outside lower center", ncol=2, frameon=False, fontsize=FS_TICK)
    save(fig, out, "Figure_HR_blocks")

    bins = pd.read_csv(hr_dir / "hr_bins_participant.csv")
    nb = bins["bin"].nunique()
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE_COL, 3.0), sharey=True)
    for ax, b, L in zip(axs, HR_BLOCKS, "ABC"):
        d = bins[bins["block"] == b]
        for g in groups:
            x = d[d["group"] == g].groupby("bin")["hr"].agg(["mean", "sem"])
            xs = (x.index + .5) * 100 / nb
            ax.plot(xs, x["mean"], color=group_colors[g], lw=1.6)
            ax.fill_between(xs, x["mean"] - x["sem"], x["mean"] + x["sem"], color=group_colors[g], alpha=.25, lw=0)
        ax.set_title(HR_BLOCK_LABEL[b], pad=6); ax.set_xlabel("Time in block (%)"); ax.set_xlim(0, 100)
        panel_letter(ax, L)
    axs[0].set_ylabel("Heart rate (bpm)")
    fig.legend(handles=[Patch(facecolor=group_colors[g], edgecolor="none", label=HR_GROUP_NAMES[g]) for g in groups],
               loc="outside lower center", ncol=4, frameon=False, fontsize=FS_TICK)
    save(fig, out, "Figure_HR_timecourse")
    return out


# =============================================================================== story-question accuracy
ACC_GROUPS = [1, 3, 4]
ACC_NAMES = {1: "Single task", 3: "Dual task easy", 4: "Dual task difficult"}


def acc_figures(acc_dir):
    out = acc_dir / "publication"; out.mkdir(exist_ok=True)
    part = pd.read_csv(acc_dir / "accuracy_participants.csv")
    part["pct"] = 100 * part["accuracy"]
    post = pd.read_csv(acc_dir / "table_acc_posthoc_tukey.csv")
    anova = pd.read_csv(acc_dir / "table_acc_anova_group.csv")
    groups = [g for g in ACC_GROUPS if g in set(part["group"])]
    x_of = {ACC_NAMES[g]: i for i, g in enumerate(groups)}

    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.4))
    part["cat"] = "all"
    rng = np.random.default_rng(1)
    for i, g in enumerate(groups):
        v = part[part["group"] == g]["pct"].values
        bp = ax.boxplot(v, positions=[i], widths=.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color="k", lw=1.5), whiskerprops=dict(color="k", lw=.9),
                        capprops=dict(color="k", lw=.9), boxprops=dict(edgecolor="k", lw=.9))
        bp["boxes"][0].set_facecolor(group_colors[g])
        ax.scatter(i + rng.uniform(-.14, .14, len(v)), v, s=6, color="k", alpha=.4, zorder=3, linewidths=0)
    lo, hi = part["pct"].min(), 100
    step = 0.08 * (hi - lo)
    if len(anova) and anova["p"].iloc[0] < ALPHA:
        sig = sig_pairs_from_table(post, x_of, None)
        levels = pair_levels([(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))])
        top = draw_pair_brackets(ax, sig, levels, hi, step)
        ax.set_ylim(lo - 4, (top or hi) + step * .3)
    else:
        ax.set_ylim(lo - 4, hi + 4)
    ax.set_yticks([t for t in range(0, 101, 10) if t >= lo - 4])          # no ticks above 100 %
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([wrap_label(ACC_NAMES[g]) for g in groups])
    ax.set_xlim(-.6, len(groups) - .4)
    ax.set_ylabel("Correct answers (%)")

    save(fig, out, "Figure_accuracy")
    return out


# =============================================================================== gait
def pretty_element(n):
    return str(n).replace("_", " ").capitalize()


def load_gait_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gait04", GAIT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gait_figures(gait_dir):
    g4 = load_gait_module()
    st = gait_dir / "stats_python"
    out = st / "publication"; out.mkdir(exist_ok=True)
    lap, names, elems = g4.load(gait_dir)
    groups = sorted(g4.GROUP_LABELS)
    gl = g4.GROUP_LABELS
    colors = {g: g4.group_colors[str(g)] for g in groups}
    anova = pd.read_csv(st / "table_anova_group.csv")
    post = pd.read_csv(st / "table_posthoc_tukey.csv")
    metrics = g4.METRICS
    ylab = g4.METRIC_LABEL

    # ---- elements
    fig, axs = plt.subplots(len(metrics), 1, figsize=(DOUBLE_COL, 2.9 * len(metrics)), sharex=True)
    levels = pair_levels([(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))])
    for ax, m, L in zip(np.atleast_1d(axs), metrics, "ABCDEF"):
        d = g4.participant_means(lap, m)
        d["cat"] = d["name"]
        pos = boxes_dodged(ax, d, names, "group", groups, colors, value="value", width=0.82)
        lo, hi = d["value"].min(), d["value"].max()
        step = 0.13 * (hi - lo)                          # larger step: 9 elements side by side need room for the stars
        top = hi
        for k, nm in enumerate(names):
            a = anova[(anova["metric"] == m) & (anova["name"] == nm)]
            if a.empty or not (a["p_holm"].iloc[0] < ALPHA):
                continue
            sig = []
            for _, r in post[(post["metric"] == m) & (post["name"] == nm)].iterrows():
                if r["p_tukey"] < ALPHA:
                    ga = [g for g in groups if gl[g] == r["group_a"]][0]; gb = [g for g in groups if gl[g] == r["group_b"]][0]
                    i, j = sorted((groups.index(ga), groups.index(gb)))
                    sig.append((pos[(k, groups[i])], pos[(k, groups[j])], r["p_tukey"], (i, j)))
            for x1, x2, p, key in sig:
                y = hi + step * (levels[key] + 1)
                ax.plot([x1, x1, x2, x2], [y - step * .25, y, y, y - step * .25], color="k", lw=.7)
                ax.text((x1 + x2) / 2, y - step * .12, stars(p), ha="center", va="bottom", fontsize=FS_STAR - 4)
                top = max(top, y + step * .8)
        ax.set_ylim(lo - .04 * (hi - lo), top + step * .3)
        ax.set_ylabel(ylab[m]); ax.set_xlim(-.6, len(names) - .4)
        panel_letter(ax, L)
    axs = np.atleast_1d(axs)
    axs[-1].set_xticks(range(len(names)))
    axs[-1].set_xticklabels([pretty_element(n) for n in names], rotation=40, ha="right", rotation_mode="anchor")
    fig.legend(handles=[Patch(facecolor=colors[g], edgecolor="k", label=gl[g]) for g in groups],
               loc="outside lower center", ncol=3, frameon=False, fontsize=FS_TICK)
    save(fig, out, "Figure_gait_elements")

    # ---- whole laps
    f = gait_dir / "gait_whole_lap.csv"
    if not f.exists():
        return out
    w = pd.read_csv(f)
    w["group"] = w["group"].astype(int)
    ok = w["lap_ok"].astype(str).str.lower().isin(["1", "true"])
    w = w[ok & w["group"].isin(groups)].copy()
    wa = pd.read_csv(st / "table_wholelap_anova_group.csv")
    wp = pd.read_csv(st / "table_wholelap_posthoc_tukey.csv")
    fig, axs = plt.subplots(1, len(metrics), figsize=(DOUBLE_COL, 3.4))
    rng = np.random.default_rng(1)
    for ax, m, L in zip(np.atleast_1d(axs), metrics, "ABCDEF"):
        d = w.dropna(subset=[m])
        pm = d.groupby(["subject", "group"])[m].agg(value="mean", n="count").reset_index()
        pm = pm[pm["n"] >= g4.MIN_LAPS]
        for i, g in enumerate(groups):
            v = pm[pm["group"] == g]["value"].values
            bp = ax.boxplot(v, positions=[i], widths=.6, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.5), whiskerprops=dict(color="k", lw=.9),
                            capprops=dict(color="k", lw=.9), boxprops=dict(edgecolor="k", lw=.9))
            bp["boxes"][0].set_facecolor(colors[g])
            ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=6, color="k", alpha=.4, zorder=3, linewidths=0)
        lo, hi = pm["value"].min(), pm["value"].max()
        step = 0.08 * (hi - lo)
        mm = "lap_duration" if m == "dur" else m
        a = wa[wa["metric"] == mm]
        top = hi
        if len(a) and a["p_holm"].iloc[0] < ALPHA:
            xs = {gl[g]: i for i, g in enumerate(groups)}
            sig = sig_pairs_from_table(wp[wp["metric"] == mm], xs, None)
            t = draw_pair_brackets(ax, sig, levels, hi, step)
            top = t or hi
        ax.set_ylim(lo - .05 * (hi - lo), top + step * .3)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([wrap_label(gl[g]) for g in groups], fontsize=FS_TICK - 1)
        ax.set_xlim(-.6, len(groups) - .4)
        ax.set_ylabel(g4.LAP_LABEL[m]); panel_letter(ax, L)
    save(fig, out, "Figure_gait_wholelap")

    # ---- development over laps
    fig, axs = plt.subplots(1, len(metrics), figsize=(DOUBLE_COL, 3.2))
    for ax, m, L in zip(np.atleast_1d(axs), metrics, "ABCDEF"):
        d = w.dropna(subset=[m])
        cnt = d.groupby(["subject", "group"])[m].transform("count")
        d = d[cnt >= g4.MIN_LAPS]
        for g in groups:
            s = d[d["group"] == g].groupby("lap")[m].agg(["mean", "sem"])
            ax.errorbar(s.index, s["mean"], s["sem"], color=colors[g], marker="o", ms=3, lw=1.4, capsize=2)
        ax.set_xlabel("Lap"); ax.set_ylabel(g4.LAP_LABEL[m]); panel_letter(ax, L)
    fig.legend(handles=[Patch(facecolor=colors[g], edgecolor="k", label=gl[g]) for g in groups],
               loc="outside lower center", ncol=3, frameon=False, fontsize=FS_TICK)
    save(fig, out, "Figure_gait_laps")
    return out


def read_checked(path, cols):
    """read a csv and say clearly what is wrong if it is empty or lacks columns (e.g. an old or empty 07 output)."""
    d = pd.read_csv(path)
    missing = [c for c in cols if c not in d.columns]
    if d.empty or missing:
        raise SystemExit(f"\n{path.name}: {'EMPTY (0 rows)' if d.empty else ''} "
                         f"{'missing columns: ' + str(missing) if missing else ''}\n"
                         f"  columns found: {list(d.columns)}\n  -> re-run 07_prepost_stats.py (current version) and check its report.")
    return d


def prepost_figures(indir):
    indir = Path(indir)
    out = indir / "publication"; out.mkdir(exist_ok=True)
    std = (indir / "standardized.flag").exists()          # output of the pooled pre-SD standardisation (07, subfolder 'standardized')
    prim = {k: (t, "Score (pre-SD units;\nbaseline = 0)" if std else y) for k, (t, y) in PRIMARY.items()}
    sec = {k: (t, "Score (pre-SD units;\nbaseline = 0)" if std else y) for k, (t, y) in SECONDARY.items()}
    print(f"\n[{'standardised' if std else 'raw'}] reading the pre/post tables from {indir}")
    part = read_checked(indir / "prepost_participants.csv", ["subject", "group", "time"] + list(PRIMARY) + list(SECONDARY))
    within = read_checked(indir / "table_pp_within_group_change.csv", ["measure", "group", "p_holm"])
    within["group"] = within["group"].map({v: k for k, v in {1: "Single task cognitive", 2: "Single task motor",
                                                             3: "Dual task easy", 4: "Dual task difficult"}.items()})
    con = read_checked(indir / "table_pp_contrasts.csv", ["measure", "hypothesis", "estimate", "morris_d", "morris_ci_low", "morris_ci_high", "p"])
    global CI_TXT, SIDED_TXT
    if "ci_level" in con.columns:
        CI_TXT, SIDED_TXT = f"{con['ci_level'].iloc[0]:.0%}", str(con["sidedness"].iloc[0])
    print(f"contrasts: {SIDED_TXT} p-values, {CI_TXT} CI")
    steps = [("Figure_prepost_boxplots", lambda: fig_boxplots(part, within, prim, out, "Figure_prepost_boxplots")),
             ("Figure_prepost_lines", lambda: fig_lines(part, within, prim, out, "Figure_prepost_lines")),
             ("Figure_prepost_means", lambda: fig_means(part, within, prim, out, "Figure_prepost_means", ylim=STD_YLIM if std else None)),
             ("Figure_contrasts", lambda: fig_contrasts(con, out, "Figure_contrasts")),
             ("Figure_S_secondary_boxplots", lambda: fig_boxplots(part, within, sec, out, "Figure_S_secondary_boxplots")),
             ("captions", lambda: captions(part, within, out))]
    for name, fn in steps:
        try:
            fn()
        except Exception as e:
            import traceback
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
            print("   " + traceback.format_exc().strip().splitlines()[-3].strip())
    print(f"prepost figures (PNG {DPI} dpi + PDF) in {out}")


def main(indir=INDIR, gait=GAIT_DIR, hr=HR_DIR, acc=ACC_DIR):
    indir = Path(indir)
    family = setup_style()
    print(f"font: {family}")
    prepost_figures(indir)
    if (indir / "standardized" / "prepost_participants.csv").exists():      # also the pooled-pre-SD version, if 07 wrote it
        prepost_figures(indir / "standardized")
    for name, fn, d, need in (("heart rate", hr_figures, Path(hr), "hr_block_means.csv"),
                              ("story questions", acc_figures, Path(acc), "accuracy_participants.csv"),
                              ("gait", gait_figures, Path(gait), "stats_python/table_anova_group.csv")):
        if not (d / need).exists():
            print(f"{name}: {d / need} not found -> skipped"); continue
        try:
            print(f"{name}: figures in {fn(d)}")
        except Exception as e:
            print(f"{name}: FAILED ({type(e).__name__}: {e})")


if __name__ == "__main__":
    kw = {}
    plain = []
    for a in sys.argv[1:]:                                  # Jupyter/VS Code pass --f=... which is ignored
        if a.startswith("-"):
            continue
        if "=" in a and a.split("=", 1)[0] in ("gait", "hr", "acc") and Path(a.split("=", 1)[1]).is_dir():
            kw[a.split("=", 1)[0]] = Path(a.split("=", 1)[1])
        elif Path(a).is_dir():
            plain.append(a)
    main(plain[0] if plain else INDIR, **kw)
