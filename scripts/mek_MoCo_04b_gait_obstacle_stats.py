#%%!/usr/bin/env python3
"""
04b_obstacle_stats.py  -  cadence and stride time on the OBSTACLE elements only (walking parts left out).

Why: in the walking elements (outdoor walking, indoor walking 1-3) the two dual-task groups do not differ in what they
do, so including them dilutes the group comparison. Here only the discriminating parts of the parcours are used.

Uses the same data, filters, helpers and figure style as 04_group_stats.py / 08_publication_figures.py (both must lie in
the same folder). Input: <GAIT_DIR>/gait_lap_level.csv. Output: <GAIT_DIR>/stats_python/obstacles/

Analyses (metrics: cadence, stride time; groups 2, 3, 4)
  1  per obstacle element: one-way ANOVA (Holm across the obstacle elements, within a metric) + Tukey HSD
  2  all obstacles together: per participant the mean of the element means (needs >= MIN_OBSTACLES valid elements);
     one-way ANOVA (Holm across the two metrics) + Tukey HSD
Figures (PNG 300 dpi + vector PDF): Figure_gait_obstacles_elements (boxes per obstacle element and group),
  Figure_gait_obstacles_mean (one box per group, all obstacles combined). Brackets = significant Tukey pairs, only where the
  Holm-corrected omnibus test is significant.
Tables: table_obst_*.csv, report: stats_report_obstacles.txt

Usage: python 04b_obstacle_stats.py [path-to-gait-folder]
"""
import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

#%% =============================================================================== settings
GAIT_DIR = Path(r"MAINPATH/derivatives/gait/gait_matlab")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
GAIT_SCRIPT = "MAINPATH/scripts/motion/mek_04_group_stats.py"                 # change if 04 lies in another folder (or: gait_script=PATH on the command line)
PUB_SCRIPT = Path(r"MAINPATH/scripts/plots/08_publication_figures.py")          # change if 08 lies in another folder (or: pub_script=PATH on the command line)

OBSTACLES = ["balancing", "gait_adaptation", "coordination_ladder", "hand_eye_coordination", "slalom"]   # element names in gait_lap_level.csv
METRICS = ["foot_cadence", "stride_time_mean"]
MIN_OBSTACLES = 3          # a participant needs this many valid obstacle elements for the combined value
ALPHA = 0.05

#%%

def load_module(file, name):
    file = Path(file)
    if not file.exists():
        raise SystemExit(f"\nscript not found: {file}\n  -> set GAIT_SCRIPT / PUB_SCRIPT at the top of 04b_obstacle_stats.py "
                         f"or pass gait_script=PATH / pub_script=PATH (or scripts=FOLDER) on the command line.")
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def analyse(g4, pm, group_key):
    """one-way ANOVA + Tukey for every metric (and element if present in pm). Returns anova, post tables."""
    arows, prows = [], []
    for m, d in pm.items():
        part = []
        for e, de in d.groupby("name"):
            groups = {g: x["value"].values for g, x in de.groupby("group")}
            if len(groups) < 2 or min(len(v) for v in groups.values()) < 3:
                continue
            part.append(dict(metric=m, name=e, **g4.anova_table(list(groups.values()))))
            for r in g4.tukey_pairs(groups):
                prows.append(dict(metric=m, name=e, **r))
        if part:
            for r, ph in zip(part, g4.holm([r["p"] for r in part])):
                r["p_holm"] = ph
            arows += part
    return pd.DataFrame(arows), pd.DataFrame(prows)


def descr(pm):
    rows = []
    for m, d in pm.items():
        s = d.groupby(["name", "group"])["value"].agg(N="count", mean="mean", SD="std", median="median").reset_index()
        s.insert(0, "metric", m); rows.append(s)
    return pd.concat(rows)


def box_panel_mc(ax, f8, dd, groups, colors, tick_names, p_om, post, xs_name, ylab, letter, pct=False):
    """one box-plot panel of the manipulation-check figures (boxes + participants + Tukey brackets)."""
    rng = np.random.default_rng(1)
    for i, g in enumerate(groups):
        v = dd[dd["group"] == g]["value"].values
        bp = ax.boxplot(v, positions=[i], widths=.6, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=1.5),
                        whiskerprops=dict(color="k", lw=.9), capprops=dict(color="k", lw=.9), boxprops=dict(edgecolor="k", lw=.9))
        bp["boxes"][0].set_facecolor(colors[g])
        ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=6, color="k", alpha=.4, zorder=3, linewidths=0)
    lo, hi = dd["value"].min(), (100 if pct else dd["value"].max())
    step = 0.08 * (hi - lo); top = hi
    levels = f8.pair_levels([(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))])
    if p_om is not None and np.isfinite(p_om) and p_om < ALPHA:
        sig = f8.sig_pairs_from_table(post, xs_name, None)
        top = f8.draw_pair_brackets(ax, sig, levels, hi, step) or hi
    ax.set_ylim(lo - .05 * (hi - lo) - (3 if pct else 0), top + step * .3)
    if pct:
        ax.set_yticks([t for t in range(0, 101, 10) if t >= lo - 4])      # no ticks above 100 %
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f8.wrap_label(tick_names[g]) for g in groups], fontsize=f8.FS_TICK - 1.5)
    ax.set_xlim(-.6, len(groups) - .4); ax.set_ylabel(ylab); f8.panel_letter(ax, letter)


def combined_figure(g4, f8, gait_dir, out, pm_all, po_all, an_all, groups, gl, colors, levels, xs_name, acc_dir=None):
    """A = whole-lap duration (all laps, all elements), B = cadence and C = stride time over the obstacle elements.
    If the output of 05 is found (acc_dir), also Figure_manipulation_checks: 2 x 2 with A = story-question accuracy,
    B = lap duration, C = cadence, D = stride time."""
    w = pd.read_csv(gait_dir / "gait_whole_lap.csv")
    w["group"] = w["group"].astype(int)
    w = w[w["lap_ok"].astype(str).str.lower().isin(["1", "true"]) & w["group"].isin(groups)]
    d = w.dropna(subset=["dur"]).groupby(["subject", "group"])["dur"].agg(value="mean", n="count").reset_index()
    lap = d[d["n"] >= g4.MIN_LAPS].copy()
    st = gait_dir / "stats_python"
    ta, tp = st / "table_wholelap_anova_group.csv", st / "table_wholelap_posthoc_tukey.csv"
    if ta.exists() and tp.exists():                              # same numbers as in 04 (Holm across its whole-lap metrics)
        wa, wp = pd.read_csv(ta), pd.read_csv(tp)
        wa, wp = wa[wa["metric"] == "lap_duration"], wp[wp["metric"] == "lap_duration"]
        p_lap = wa["p_holm"].iloc[0] if len(wa) else np.nan
        src = "04 tables"
    else:                                                        # fallback: compute here (uncorrected omnibus)
        samples = {g: x["value"].values for g, x in lap.groupby("group")}
        p_lap = g4.anova_table(list(samples.values()))["p"]
        wp = pd.DataFrame(g4.tukey_pairs(samples)); src = "computed here (table_wholelap_*.csv from 04 not found; omnibus p uncorrected)"
    print(f"combined figure: lap duration statistics from {src}")
    panels = [("dur", lap, p_lap, wp, g4.LAP_LABEL["dur"]),
              ("foot_cadence", pm_all["foot_cadence"], an_all.set_index("metric")["p_holm_metrics"].get("foot_cadence"),
               po_all[po_all["metric"] == "foot_cadence"], "Cadence (steps/min)\nobstacles"),
              ("stride_time_mean", pm_all["stride_time_mean"], an_all.set_index("metric")["p_holm_metrics"].get("stride_time_mean"),
               po_all[po_all["metric"] == "stride_time_mean"], "Stride time (s)\nobstacles")]
    fig, axs = plt.subplots(1, 3, figsize=(f8.DOUBLE_COL, 3.5))
    for ax, (m, dd, p_om, post, ylab), L in zip(axs, panels, "ABC"):
        box_panel_mc(ax, f8, dd, groups, colors, gl, p_om, post, xs_name, ylab, L)
    f8.save(fig, out, "Figure_gait_combined")

    # ---- 2 x 2: accuracy of the story questions + the three gait panels
    acc_dir = Path(acc_dir) if acc_dir else Path(f8.ACC_DIR)
    fp, ft, fa = acc_dir / "accuracy_participants.csv", acc_dir / "table_acc_posthoc_tukey.csv", acc_dir / "table_acc_anova_group.csv"
    if not (fp.exists() and ft.exists() and fa.exists()):
        print(f"Figure_manipulation_checks: skipped (output of 05 not found in {acc_dir}; set acc=PATH)")
        return
    acc = pd.read_csv(fp); acc["group"] = acc["group"].astype(int); acc["value"] = 100 * acc["accuracy"]
    acc_groups = [g for g in f8.ACC_GROUPS if g in set(acc["group"])]
    acc_xs = {f8.ACC_NAMES[g]: i for i, g in enumerate(acc_groups)}                # labels as written by 05
    names = dict(f8.HR_GROUP_NAMES)                     # full display names, so 'single task' is unambiguous across panels
    cols = {g: f8.group_colors[g] for g in f8.group_colors}; cols.update(colors)
    fig, axs = plt.subplots(2, 2, figsize=(f8.DOUBLE_COL * 0.8, 6.4))
    box_panel_mc(axs[0, 0], f8, acc, acc_groups, cols, names, pd.read_csv(fa)["p"].iloc[0], pd.read_csv(ft), acc_xs,
                 "Correct answers (%)", "A", pct=True)
    for ax, (m, dd, p_om, post, ylab), L in zip(axs.ravel()[1:], panels, "BCD"):
        box_panel_mc(ax, f8, dd, groups, cols, names, p_om, post, xs_name, ylab, L)
    f8.save(fig, out, "Figure_manipulation_checks")


def main(gait_dir=GAIT_DIR, gait_script=None, pub_script=None, acc_dir=None):
    gait_dir = Path(gait_dir)
    g4 = load_module(gait_script or GAIT_SCRIPT, "gait04")
    f8 = load_module(pub_script or PUB_SCRIPT, "pub08")
    f8.setup_style()
    out = gait_dir / "stats_python" / "obstacles"; out.mkdir(parents=True, exist_ok=True)

    lap, names, elems = g4.load(gait_dir)
    found = [n for n in OBSTACLES if n in set(lap["name"])]
    missing = [n for n in OBSTACLES if n not in found]
    print(f"elements in the data: {names}")
    print(f"obstacle elements used: {found}" + (f"   NOT FOUND (check spelling): {missing}" if missing else ""))
    if not found:
        raise SystemExit("none of the OBSTACLES names occurs in gait_lap_level.csv")
    lap = lap[lap["name"].isin(found)]
    groups = sorted(g4.GROUP_LABELS)
    gl, colors = g4.GROUP_LABELS, {g: g4.group_colors[str(g)] for g in groups}

    # ---- 1 per obstacle element
    pm_el = {m: g4.participant_means(lap, m) for m in METRICS}
    an_el, po_el = analyse(g4, pm_el, "name")
    descr(pm_el).to_csv(out / "table_obst_descriptives_element.csv", index=False, float_format="%.4g")
    an_el.to_csv(out / "table_obst_anova_element.csv", index=False, float_format="%.4g")
    po_el.to_csv(out / "table_obst_posthoc_element.csv", index=False, float_format="%.4g")

    # ---- 2 all obstacles combined
    pm_all = {}
    for m in METRICS:
        d = pm_el[m].groupby(["subject", "group"])["value"].agg(value="mean", n_elem="count").reset_index()
        d = d[d["n_elem"] >= MIN_OBSTACLES]
        d["name"] = "all obstacles"
        pm_all[m] = d
    an_all, po_all = analyse(g4, pm_all, "name")
    descr(pm_all).to_csv(out / "table_obst_descriptives_mean.csv", index=False, float_format="%.4g")
    an_all.to_csv(out / "table_obst_anova_mean.csv", index=False, float_format="%.4g")
    po_all.to_csv(out / "table_obst_posthoc_mean.csv", index=False, float_format="%.4g")
    pd.concat(pm_all.values()).assign(metric=lambda x: np.repeat(METRICS, [len(v) for v in pm_all.values()])) \
        .to_csv(out / "table_obst_participant_values.csv", index=False, float_format="%.5g")

    # ---- figures
    levels = f8.pair_levels([(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))])
    xs_name = {gl[g]: i for i, g in enumerate(groups)}
    lab = g4.METRIC_LABEL

    fig, axs = plt.subplots(len(METRICS), 1, figsize=(f8.DOUBLE_COL, 3.0 * len(METRICS)), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, m, L in zip(axs, METRICS, "AB"):
        d = pm_el[m].copy(); d["cat"] = d["name"]
        pos = f8.boxes_dodged(ax, d, found, "group", groups, colors, value="value", width=0.8)
        lo, hi = d["value"].min(), d["value"].max(); step = 0.12 * (hi - lo); top = hi
        for k, nm in enumerate(found):
            a = an_el[(an_el["metric"] == m) & (an_el["name"] == nm)]
            if a.empty or not (a["p_holm"].iloc[0] < ALPHA):
                continue
            for _, r in po_el[(po_el["metric"] == m) & (po_el["name"] == nm) & (po_el["p_tukey"] < ALPHA)].iterrows():
                ga = [g for g in groups if gl[g] == r["group_a"]][0]; gb = [g for g in groups if gl[g] == r["group_b"]][0]
                i, j = sorted((groups.index(ga), groups.index(gb)))
                y = hi + step * (levels[(i, j)] + 1)
                x1, x2 = pos[(k, groups[i])], pos[(k, groups[j])]
                ax.plot([x1, x1, x2, x2], [y - step * .25, y, y, y - step * .25], color="k", lw=.7)
                ax.text((x1 + x2) / 2, y - step * .12, f8.stars(r["p_tukey"]), ha="center", va="bottom", fontsize=f8.FS_STAR - 4)
                top = max(top, y + step * .8)
        ax.set_ylim(lo - .04 * (hi - lo), top + step * .3); ax.set_ylabel(lab[m]); ax.set_xlim(-.6, len(found) - .4)
        f8.panel_letter(ax, L)
    axs[-1].set_xticks(range(len(found)))
    axs[-1].set_xticklabels([f8.pretty_element(n) for n in found], rotation=25, ha="right", rotation_mode="anchor")
    fig.legend(handles=[Patch(facecolor=colors[g], edgecolor="k", label=gl[g]) for g in groups],
               loc="outside lower center", ncol=3, frameon=False, fontsize=f8.FS_TICK)
    f8.save(fig, out, "Figure_gait_obstacles_elements")

    fig, axs = plt.subplots(1, len(METRICS), figsize=(f8.DOUBLE_COL * .9, 3.4))
    rng = np.random.default_rng(1)
    for ax, m, L in zip(np.atleast_1d(axs), METRICS, "AB"):
        d = pm_all[m]
        for i, g in enumerate(groups):
            v = d[d["group"] == g]["value"].values
            bp = ax.boxplot(v, positions=[i], widths=.6, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=1.5),
                            whiskerprops=dict(color="k", lw=.9), capprops=dict(color="k", lw=.9), boxprops=dict(edgecolor="k", lw=.9))
            bp["boxes"][0].set_facecolor(colors[g])
            ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=6, color="k", alpha=.4, zorder=3, linewidths=0)
        lo, hi = d["value"].min(), d["value"].max(); step = 0.08 * (hi - lo); top = hi
        a_h = None
        if len(an_all):
            ph = dict(zip(an_all["metric"], g4.holm(an_all["p"].values)))
            a_h = ph.get(m)
        if a_h is not None and a_h < ALPHA:
            sig = f8.sig_pairs_from_table(po_all[po_all["metric"] == m], xs_name, None)
            top = f8.draw_pair_brackets(ax, sig, levels, hi, step) or hi
        ax.set_ylim(lo - .05 * (hi - lo), top + step * .3)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([f8.wrap_label(gl[g]) for g in groups], fontsize=f8.FS_TICK - 1)
        ax.set_xlim(-.6, len(groups) - .4); ax.set_ylabel(lab[m] + "\n(mean of obstacle elements)"); f8.panel_letter(ax, L)
    f8.save(fig, out, "Figure_gait_obstacles_mean")

    # Holm across the two metrics is added to an_all below (needed by the combined figure)
    if len(an_all):
        an_all["p_holm_metrics"] = g4.holm(an_all["p"].values)

    # ---- combined figure: A lap duration (whole lap), B cadence (obstacles), C stride time (obstacles)
    try:
        combined_figure(g4, f8, gait_dir, out, pm_all, po_all, an_all, groups, gl, colors, levels, xs_name, acc_dir)
    except Exception as e:
        print(f"Figure_gait_combined: FAILED ({type(e).__name__}: {e})")

    # Holm across the two metrics for the combined analysis
    if len(an_all):
        an_all.to_csv(out / "table_obst_anova_mean.csv", index=False, float_format="%.4g")
    L_ = ["OBSTACLE-ONLY ANALYSIS (cadence, stride time)", "=" * 60, f"elements: {found}", "",
          "--- all obstacles combined: descriptives ---", descr(pm_all).to_string(index=False), "",
          "--- all obstacles combined: ANOVA (p_holm_metrics = Holm over the two metrics) ---",
          an_all[["metric", "df_group", "df_resid", "F", "p", "p_holm_metrics", "partial_eta2", "N"]].to_string(index=False) if len(an_all) else "n/a", "",
          "--- all obstacles combined: Tukey HSD ---",
          po_all[["metric", "group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]].to_string(index=False) if len(po_all) else "n/a", "",
          "--- per element: ANOVA (p_holm = Holm across the obstacle elements within a metric) ---",
          an_el[["metric", "name", "df_group", "df_resid", "F", "p", "p_holm", "partial_eta2"]].to_string(index=False) if len(an_el) else "n/a", "",
          "--- per element: Tukey HSD ---",
          po_el[["metric", "name", "group_a", "group_b", "mean_diff", "ci_low", "ci_high", "p_tukey", "cohens_d"]].to_string(index=False) if len(po_el) else "n/a", "",
          "--- ANOVA assumptions ---", g4.ASSUMP_NOTE, "",
          "all obstacles combined:", g4.assumption_text(an_all, ["metric"]), "",
          "per element:", g4.assumption_text(an_el, ["metric", "name"])]
    (out / "stats_report_obstacles.txt").write_text("\n".join(L_), encoding="utf-8")
    print("\n".join(L_[:22])); print(f"\nfiles in {out}")


if __name__ == "__main__":
    kw, plain = {}, []
    for a in sys.argv[1:]:                                  # ignores Jupyter's --f=...
        if a.startswith("-"):
            continue
        if "=" in a:
            k, v = a.split("=", 1)
            if k == "scripts" and Path(v).is_dir():
                kw["gait_script"] = Path(v) / "04_group_stats.py"; kw["pub_script"] = Path(v) / "08_publication_figures.py"
            elif k in ("gait_script", "pub_script"):
                kw[k] = Path(v)
            elif k == "acc":
                kw["acc_dir"] = Path(v)
        elif Path(a).is_dir():
            plain.append(a)
    main(*(plain[:1]), **kw)