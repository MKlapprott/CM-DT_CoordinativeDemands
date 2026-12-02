#%%!/usr/bin/env python3
"""
mek_MoCo_02b_hr_pre_individual.py  -  heart rate of the PRE block for every participant, one plot per group.

Reads the same raw files as mek_MoCo_02_hr_stats.py (<PATHHR>/<sub>/hr/*HR.txt, first file in name order = pre block,
column 'HR [bpm]', group from the PsychoPy csv in <sub>/beh).  Every participant is one thin line, labelled with the
subject id (legend + label at the end of the line), so that odd participants can be identified.

Outputs in <OUTDIR>:
  fig_hr_pre_all_groups.png      2 x 2 panels, one per group (same y range)
  fig_hr_pre_group<g>.png        one larger figure per group
  hr_pre_summary.csv             per participant: n samples, n valid, mean, min, max, SD of the pre block

Usage:  python mek_MoCo_02b_hr_pre_individual.py [path-to-sourcedata]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

#%% =============================================================================== settings
PATHHR = Path(r"MAINPATH/sourcedata")
OUTDIR = Path(r"MAINPATH/derivatives/hr/hr_python")

GROUP_LABELS = {1: "Single task cognitive", 2: "Single task motor", 3: "Dual task easy", 4: "Dual task difficult"}
EXCLUDE = set()                  # e.g. {"sub-016"}; the three excluded in 06 are NOT excluded here on purpose, so you can look at them
GROUP_OVERRIDE = {}              # {"sub-0xx": group}
BLOCK_INDEX = 0                  # 0 = first HR file = pre
HR_RANGE = None                  # e.g. (30, 220): samples outside are set to NaN (and listed in the summary); None = show everything
X_AXIS = "auto"                  # "auto": a time column if the file has one, otherwise the sample number; or "sample"
SMOOTH_SAMPLES = None            # e.g. 15: rolling median over 15 samples for the plotted lines only (summary stays raw); None = raw
HIGHLIGHT_IF_SD_ABOVE = None     # e.g. 15: draw participants with a very variable pre block in black, thicker


def read_group(sub_dir):
    csvs = sorted((sub_dir / "beh").glob("*.csv"))
    if not csvs:
        return None
    return int(float(pd.read_csv(csvs[0], nrows=1).loc[0, "condition"]))


def load(root):
    rows, series, log = [], {}, []
    for sub_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        sid = sub_dir.name
        if sid in EXCLUDE:
            continue
        try:
            group = GROUP_OVERRIDE.get(sid, read_group(sub_dir))
            files = sorted((sub_dir / "hr").glob("*HR.txt"))
            if group not in GROUP_LABELS or len(files) <= BLOCK_INDEX:
                log.append(f"{sid}: skipped (group {group}, {len(files)} HR files)"); continue
            df = pd.read_table(files[BLOCK_INDEX], sep=";")
            hr = pd.to_numeric(df["HR [bpm]"], errors="coerce").to_numpy(float)
            n_out = 0
            if HR_RANGE is not None:
                bad = (hr < HR_RANGE[0]) | (hr > HR_RANGE[1])
                n_out = int(bad.sum()); hr[bad] = np.nan
            x, xlabel = np.arange(len(hr)), "Sample"
            tcol = [c for c in df.columns if "time" in c.lower()]
            if X_AXIS == "auto" and tcol:
                t = pd.to_numeric(df[tcol[0]], errors="coerce").to_numpy(float)
                if np.isfinite(t).all() and len(t) == len(hr):
                    x, xlabel = t - t[0], f"{tcol[0]} (from start of block)"
            series[sid] = (group, x, hr, xlabel)
            rows.append(dict(subject=sid, group=group, file=files[BLOCK_INDEX].name, n_samples=len(hr),
                             n_valid=int(np.isfinite(hr).sum()), n_outside_range=n_out, mean=np.nanmean(hr),
                             sd=np.nanstd(hr, ddof=1), min=np.nanmin(hr), max=np.nanmax(hr)))
        except Exception as e:
            log.append(f"{sid}: FAILED ({e})")
    return pd.DataFrame(rows), series, log


def draw(ax, sids, series, summ, title, big=False):
    cmap = plt.get_cmap("tab20")
    for i, sid in enumerate(sids):
        g, x, hr, _ = series[sid]
        if SMOOTH_SAMPLES:
            hr = pd.Series(hr).rolling(SMOOTH_SAMPLES, center=True, min_periods=1).median().to_numpy()
        hl = HIGHLIGHT_IF_SD_ABOVE is not None and summ.set_index("subject").loc[sid, "sd"] > HIGHLIGHT_IF_SD_ABOVE
        col = "k" if hl else cmap(i % 20)
        ax.plot(x, hr, color=col, lw=1.6 if hl else (1.0 if big else 0.8), alpha=.9, label=sid.replace("sub-", ""))
        ok = np.where(np.isfinite(hr))[0]
        if len(ok) and big:
            ax.text(x[ok[-1]], hr[ok[-1]], " " + sid.replace("sub-", ""), fontsize=7, color=col, va="center")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("Heart rate (bpm)")
    ax.spines[["top", "right"]].set_visible(False)


def main(root=PATHHR, out=OUTDIR):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    summ, series, log = load(root)
    for l in log:
        print(l)
    if summ.empty:
        raise SystemExit("no heart-rate data loaded")
    summ.to_csv(out / "hr_pre_summary.csv", index=False, float_format="%.4g")
    ylo = min(np.nanmin(s_[2]) for s_ in series.values())
    yhi = max(np.nanmax(s_[2]) for s_ in series.values())
    pad = 0.03 * (yhi - ylo)
    xlabel = next(iter(series.values()))[3]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True, constrained_layout=True)
    for ax, g in zip(axes.ravel(), GROUP_LABELS):
        sids = list(summ[summ["group"] == g]["subject"])
        draw(ax, sids, series, summ, f"{GROUP_LABELS[g]} (n = {len(sids)})")
        ax.set_ylim(ylo - pad, yhi + pad)
        ax.legend(fontsize=6, ncol=2, frameon=False, loc="center left", bbox_to_anchor=(1.0, .5), title="Subject", title_fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel(xlabel)
    fig.suptitle("Heart rate, pre block, all participants", fontsize=12)
    fig.savefig(out / "fig_hr_pre_all_groups.png", dpi=200); plt.close(fig)

    for g in GROUP_LABELS:
        sids = list(summ[summ["group"] == g]["subject"])
        if not sids:
            continue
        fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        draw(ax, sids, series, summ, f"{GROUP_LABELS[g]} (n = {len(sids)}): heart rate, pre block", big=True)
        ax.set_ylim(ylo - pad, yhi + pad); ax.set_xlabel(xlabel)
        ax.legend(fontsize=7, ncol=2, frameon=False, loc="center left", bbox_to_anchor=(1.06, .5), title="Subject")
        fig.savefig(out / f"fig_hr_pre_group{g}.png", dpi=200); plt.close(fig)
    print(f"figures and hr_pre_summary.csv in {out}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-") and Path(a).is_dir()]   # ignores Jupyter's --f=...
    main(*(args[:1]))
