#%%!/usr/bin/env python3
"""
07_prepost_stats.py  -  pre/post behavioural outcomes (visual search, auditory Go/NoGo): descriptives, plots and
a linear mixed model (time x group) with the planned contrasts H1-H3 on the pre-to-post change.

Groups: 1 = single task cognitive (STC), 2 = single task motor (STM), 3 = dual task easy (CM-DT1),
        4 = dual task difficult (CM-DT2)

Planned contrasts on the pre-to-post change (weights over groups 1,2,3,4; every set sums to 0)
  H1  movement vs seated cognitive   [STM, DT1, DT2] vs STC       (-1, 1/3, 1/3, 1/3)
  H2  dual task vs single task       [DT1, DT2] vs [STC, STM]     (-1/2, -1/2, 1/2, 1/2)
  H3  high vs low sensorimotor load  DT2 vs DT1                   (0, 0, -1, 1)

Direction: every effect is reported as IMPROVEMENT, i.e. positive = more improvement. For measures where lower is
better (reaction times) the sign of (post - pre) is flipped. So a positive contrast always means
"the first set of groups improved more", whatever the measure.

Model (primary):  outcome ~ time * group + (1 | participant), REML (statsmodels MixedLM), Wald z tests.
Cross-checks (no statsmodels needed, reported next to the LMM):
  - change-score analysis (one-way model on post - pre; with 2 time points and complete data this is
    equivalent to the LMM contrast, t instead of z)
  - ANCOVA on the post score with the pre score as covariate (robust to baseline differences between groups)

Outputs in <OUTDIR>: prepost_participants.csv (one row per participant x session), prepost_loading_log.csv,
table_pp_*.csv, stats_report_prepost.txt, fig_pp_<measure>_prepost.png / _change.png, fig_pp_contrasts.png

Usage:  python 07_prepost_stats.py [path-to-sourcedata]
"""
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm

try:
    import statsmodels.formula.api as smf
    HAVE_SM = True
except Exception:                                   # the script still runs (change-score + ANCOVA only)
    HAVE_SM = False

#%% =============================================================================== settings
PATHBEH = Path(r"MAINPATH/sourcedata")
OUTDIR = Path(r"MAINPATH/derivatives/beh/prepost_python")

GROUP_LABELS = {1: "Single task cognitive", 2: "Single task motor", 3: "Dual task easy", 4: "Dual task difficult"}
group_colors = {"1": "#0072B2", "2": "#56B4E9", "3": "#E69F00", "4": "#D55E00"}

# participants to leave out (e.g. {"sub-016", "sub-048", "sub-074"} as in the heart-rate analysis); empty = everybody
EXCLUDE = set()

# Go/NoGo: participants with a hit rate below this value (in pre OR post) are removed from the Go/NoGo measures only
# (visual search is kept). None = nobody is removed. Participants below HIT_FLAG are always listed in
# table_pp_low_hit_rate.csv so that you can decide.
# Two alternative criteria (use one, or both = removed if either is violated). Both are checked in pre AND post.
MIN_HIT_RATE = 0.60          # e.g. 0.60  (hit rate)
MIN_ACCURACY = None          # e.g. 0.60  (overall accuracy = (hits + correct rejections) / all scored trials)
HIT_FLAG = 0.60              # listing only
ACC_FLAG = 0.60

# RT outliers. Both tasks are always CHECKED and listed in table_pp_outliers.csv, but participants are only REMOVED from the
# tasks named in OUTLIER_TASKS (default: visual search only, i.e. Go/NoGo RT is left untouched). A participant flagged in
# pre OR post is removed from that task (visual search: vs_rt; Go/NoGo: all gng_* measures), not from the other task.
#   None    = nobody is removed (flagged participants are still listed in table_pp_outliers.csv)
#   "fixed" = fixed upper limit in seconds, OUTLIER_FIXED_MAX (None = no limit for that task)
#   "mad"   = data driven: log RT more than OUTLIER_MAD_K robust SDs (1.4826 * MAD) from the median,
#             computed per session over all participants of all groups together
OUTLIER_METHOD = "mad"
OUTLIER_TASKS = ("vs")       # tasks the outlier removal is applied to: ("vs",) = visual search only; ("vs", "gng") = both
OUTLIER_FIXED_MAX = {"vs": 4.5, "gng": None}
OUTLIER_MAD_K = 3.0

# group assignment: taken from the csv ('condition'); this table fills in / overrides where it is missing (as in the notebook)
_G = {1: [1, 2, 3, 4, 5, 6, 16, 48, 49, 50, 51, 52, 53, 59, 61, 64, 66, 67, 68, 74, 83, 88],
      2: [7, 8, 9, 10, 34, 35, 36, 39, 40, 54, 56, 57, 58, 60, 62, 63, 71, 72, 73, 82, 84, 85],
      3: [11, 12, 13, 14, 15, 27, 28, 30, 31, 32, 33, 37, 38, 41, 42, 43, 44, 45, 65, 69, 70, 86],
      4: [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 29, 46, 47, 55, 75, 76, 77, 78, 79, 80, 81, 87]}
GROUP_TABLE = {f"sub-{n:03d}": g for g, ns in _G.items() for n in ns}
GROUP_OVERRIDE = {"sub-082": 2}                      # csv says otherwise (as in the notebook)

# measures: name -> (label, unit/axis text, higher_is_better, primary)
MEASURES = {
    "vs_rt":      ("Visual search: median RT (correct trials)", "RT (s)",      False, True),
    "gng_dprime": ("Go/NoGo: sensitivity d'",                    "d'",          True,  True),
    "gng_rt":     ("Go/NoGo: median RT (hits)",                  "RT (s)",      False, True),
    "gng_acc":    ("Go/NoGo: accuracy",                          "proportion correct", True, False),
    "gng_hit":    ("Go/NoGo: hit rate",                          "proportion",  True,  False),
}

HYPOTHESES = {   # weights per group, applied to the change (post - pre)
    "H1 movement vs seated cognitive": {1: -1, 2: 1 / 3, 3: 1 / 3, 4: 1 / 3},
    "H2 dual task vs single task":     {1: -1 / 2, 2: -1 / 2, 3: 1 / 2, 4: 1 / 2},
    "H3 high vs low sensorimotor load": {1: 0, 2: 0, 3: -1, 4: 1},
}
# Go/NoGo trial type from the logged tone. The 'tone' cell of a row lags one trial behind the response in the same row
# (checked on an example participant who withheld correctly): the NoGo trial is the row AFTER the first row of a new tone.
#   "after_change": NoGo = the previous row was a tone change (first two rows cannot be classified and are dropped)  <- default
#   "change":       NoGo = the tone of this row differs from the previous row (rule of the original notebook)
GNG_RULE = "after_change"
BEH_FILE_PRE, BEH_FILE_POST = 1, 2     # position of the pre / post csv among the sorted csv files of <sub>/beh (as in the notebook)
ALPHA = 0.05
# Planned contrasts: the hypotheses H1-H3 are DIRECTED (preregistered). Effects are expressed as improvement, so a positive
# contrast estimate = the direction predicted by the hypothesis (H1: STM/DT1/DT2 improve more than STC; H2: DT1/DT2 more than
# STC/STM; H3: DT2 more than DT1). ONE_SIDED = True: p-values of the contrasts are one-sided (upper tail); the matching
# two-sided CI then has level 90% (5% in each tail, i.e. the same critical value as the one-sided test at alpha = .05).
# ONE_SIDED = False gives the usual two-sided tests with 95% CIs. Both p-values are always written to the table.
# The within-group paired t-tests, the baseline test and the correlations stay two-sided.
ONE_SIDED = True
CI_LEVEL = 0.90 if ONE_SIDED else 0.95
N_BOOT = 5000                 # bootstrap resamples for the CI of Morris' d
SEED = 1

# Standardisation requested by the supervisor: for every measure, subtract the PRE mean of the participant's own
# group and divide by the pooled PRE standard deviation (pooled over the four groups). All groups then start at 0 and
# every effect is in pre-SD units (like Cohen's d). The standardised analysis is written to <OUTDIR>/standardized/
# in addition to the raw one.
STANDARDIZE_PRE = True
_STD = False                  # internal flag: True while the standardised analysis runs


# =============================================================================== data
def num(series):
    return pd.to_numeric(series.astype(str).str.strip("[] "), errors="coerce")


def score_vs(df):
    d = df[["thisN", "loop_vs.tar_answer.time", "loop_vs.tar_answer.corr"]].copy()
    d["corr"] = num(d["loop_vs.tar_answer.corr"])
    d["rt"] = num(d["loop_vs.tar_answer.time"])
    d = d[d["corr"].isin([0, 1])]
    ok = d[(d["corr"] == 1) & d["rt"].notna()]
    return dict(vs_rt=ok["rt"].median() if len(ok) else np.nan, vs_n_trials=len(d), vs_n_correct=len(ok))


def nogo_flags(tone):
    """Return (is_nogo, classifiable) for a series of logged tones, see GNG_RULE."""
    if GNG_RULE == "after_change":
        return (tone.shift(1) != tone.shift(2)), tone.shift(2).notna()
    return (tone != tone.shift(1)), tone.shift(1).notna()


def score_gng(df):
    d = df[["trial_index", "tone", "response", "RT"]].copy()
    d["trial_index"] = pd.to_numeric(d["trial_index"], errors="coerce")
    d = d.dropna(subset=["trial_index"]).sort_values("trial_index").reset_index(drop=True)
    d["RT"] = num(d["RT"])
    nogo, valid = nogo_flags(d["tone"])
    d["go"] = ~nogo
    d = d[valid].copy()
    resp = d["response"].astype(str).str.strip().str.lower()
    d["responded"] = d["response"].notna() & ~resp.isin(["", "[]", "nan", "none"])
    hits = int((d["go"] & d["responded"]).sum()); miss = int((d["go"] & ~d["responded"]).sum())
    fas = int((~d["go"] & d["responded"]).sum()); crs = int((~d["go"] & ~d["responded"]).sum())
    n_go, n_nogo = hits + miss, fas + crs
    if n_go == 0 or n_nogo == 0:
        return dict(gng_dprime=np.nan, gng_acc=np.nan, gng_fa=np.nan, gng_hit=np.nan, gng_rt=np.nan, gng_n_hits=hits)
    dprime = norm.ppf((hits + .5) / (n_go + 1)) - norm.ppf((fas + .5) / (n_nogo + 1))   # log-linear correction
    rts = d.loc[d["go"] & d["responded"] & d["RT"].notna(), "RT"]
    return dict(gng_dprime=dprime, gng_acc=(hits + crs) / (n_go + n_nogo), gng_fa=fas / n_nogo, gng_hit=hits / n_go,
                gng_rt=rts.median() if len(rts) else np.nan, gng_n_hits=hits)


def gng_diag(df, sid, time):
    """How often did the participant respond, per tone value and per reconstructed trial type? If the tone VALUE
    (not 'same as previous') defines Go/NoGo, the response rate differs strongly between tone values."""
    d = df[["trial_index", "tone", "response"]].copy()
    d["trial_index"] = pd.to_numeric(d["trial_index"], errors="coerce")
    d = d.dropna(subset=["trial_index"]).sort_values("trial_index").reset_index(drop=True)
    resp = d["response"].astype(str).str.strip().str.lower()
    d["responded"] = d["response"].notna() & ~resp.isin(["", "[]", "nan", "none"])
    nogo, valid = nogo_flags(d["tone"])
    d["type_reconstructed"] = np.where(nogo, f"NoGo ({GNG_RULE})", f"Go ({GNG_RULE})")
    d.loc[~valid, "type_reconstructed"] = "not classifiable (first trials)"
    rows = []
    for key, col in (("tone", "tone"), ("type", "type_reconstructed")):
        for v, x in d.groupby(col):
            rows.append(dict(subject=sid, time=time, by=key, value=str(v), n_trials=len(x), response_rate=x["responded"].mean()))
    return rows


def load_all(root):
    rows, log = [], []
    global DIAG
    DIAG = []
    for sub_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        sid = sub_dir.name
        entry = dict(folder=sid, group=np.nan, status="")
        if sid in EXCLUDE:
            entry["status"] = "excluded (EXCLUDE)"; log.append(entry); continue
        csvs = sorted((sub_dir / "beh").glob("*.csv"))
        if len(csvs) <= max(BEH_FILE_PRE, BEH_FILE_POST):
            entry["status"] = f"skipped: only {len(csvs)} csv file(s) in beh"; log.append(entry); continue
        try:
            sess = {}
            for time, idx in (("pre", BEH_FILE_PRE), ("post", BEH_FILE_POST)):
                df = pd.read_csv(csvs[idx])
                g = pd.to_numeric(df["condition"], errors="coerce").dropna()
                grp = int(g.iloc[0]) if len(g) else GROUP_TABLE.get(sid, np.nan)
                sess[time] = dict(group=grp, **score_vs(df), **score_gng(df))
                DIAG += gng_diag(df, sid, time)
            grp = GROUP_OVERRIDE.get(sid, sess["pre"]["group"])
            if pd.isna(grp):
                grp = GROUP_TABLE.get(sid, np.nan)
            if pd.isna(grp):
                raise ValueError("no group")
            for time, s in sess.items():
                s = dict(s); s.pop("group")
                rows.append(dict(subject=sid, group=int(grp), time=time, **s))
            entry.update(group=int(grp), status="ok")
        except Exception as e:
            entry["status"] = f"FAILED: {e}"
        log.append(entry)
    return pd.DataFrame(rows), pd.DataFrame(log)


# =============================================================================== helpers
def unit_label(m):
    return "Score (pooled pre-SD units;\nbaseline = 0)" if _STD else MEASURES[m][1]


def standardize_pre(part):
    """z = (x - pre mean of the participant's group) / pooled pre SD. Uses participants with complete pre AND post.
    Returns (standardised long table, table with the scaling constants)."""
    rows, consts = [], []
    z = part.copy()
    for m in MEASURES:
        w = part.dropna(subset=[m]).pivot_table(index=["subject", "group"], columns="time", values=m,
                                                aggfunc="first").reset_index().dropna(subset=["pre", "post"])
        grp = {g: x["pre"].values for g, x in w.groupby("group")}
        dfs = sum(len(v) - 1 for v in grp.values())
        sdp = np.sqrt(sum((len(v) - 1) * v.var(ddof=1) for v in grp.values()) / dfs)
        mu = {g: v.mean() for g, v in grp.items()}
        ok = set(w["subject"])
        mask = z["subject"].isin(ok)
        z[m] = np.where(mask, (part[m] - part["group"].map(mu)) / sdp, np.nan)
        for g in sorted(grp):
            consts.append(dict(measure=m, group=glabel(g), N=len(grp[g]), pre_mean_subtracted=mu[g],
                               pooled_pre_SD=sdp, group_pre_SD=grp[g].std(ddof=1)))
    return z, pd.DataFrame(consts)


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


def fmt_p(p):
    return "" if pd.isna(p) else ("<.001" if p < 0.001 else f"{p:.3f}".lstrip("0"))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def glabel(g):
    return GROUP_LABELS.get(g, str(g))


def palette():
    return {GROUP_LABELS[g]: group_colors[str(g)] for g in sorted(GROUP_LABELS)}


def sign_of(m):
    return 1.0 if MEASURES[m][2] else -1.0            # improvement = sign * (post - pre)


def wide_table(part, m):
    w = part.pivot_table(index=["subject", "group"], columns="time", values=m, aggfunc="first").reset_index()
    w = w.dropna(subset=["pre", "post"]).copy()
    w["change"] = w["post"] - w["pre"]
    w["improvement"] = sign_of(m) * w["change"]
    return w


# =============================================================================== analyses
def descriptives(part):
    rows = []
    for m in MEASURES:
        for (g, t), x in part.groupby(["group", "time"]):
            v = x[m].dropna()
            rows.append(dict(measure=m, group=glabel(g), time=t, N=len(v), mean=v.mean(), SD=v.std(),
                             median=v.median(), q25=v.quantile(.25), q75=v.quantile(.75)))
    d = pd.DataFrame(rows)
    d["time"] = pd.Categorical(d["time"], ["pre", "post"])
    order = {glabel(g): i for i, g in enumerate(sorted(GROUP_LABELS))}
    return d.sort_values(["measure", "group", "time"], key=lambda s: s.map(order) if s.name == "group" else s)


def within_group_change(part):
    rows = []
    for m in MEASURES:
        w = wide_table(part, m)
        for g in sorted(GROUP_LABELS):
            x = w[w["group"] == g]
            if len(x) < 3:
                continue
            ch = x["improvement"].values
            t, p = stats.ttest_1samp(ch, 0.0)
            se = ch.std(ddof=1) / np.sqrt(len(ch))
            ci = stats.t.ppf(.975, len(ch) - 1) * se
            try:
                pw = stats.wilcoxon(x["post"], x["pre"]).pvalue
            except ValueError:
                pw = np.nan
            try:
                sw = stats.shapiro(ch).pvalue                # normality of the pre-to-post differences
            except ValueError:
                sw = np.nan
            rows.append(dict(measure=m, group=glabel(g), N=len(x), pre_mean=x["pre"].mean(), post_mean=x["post"].mean(),
                             improvement_mean=ch.mean(), improvement_SD=ch.std(ddof=1), ci_low=ch.mean() - ci,
                             ci_high=ch.mean() + ci, t=t, df=len(ch) - 1, p=p, dz=ch.mean() / ch.std(ddof=1),
                             shapiro_diff_p=sw, p_wilcoxon=pw))
    d = pd.DataFrame(rows)
    d["p_holm"] = np.nan
    for m in MEASURES:                                   # Holm across the 4 groups within a measure
        k = d["measure"] == m
        d.loc[k, "p_holm"] = holm(d.loc[k, "p"].values)
        d.loc[k, "p_wilcoxon_holm"] = holm(d.loc[k, "p_wilcoxon"].fillna(1).values)
    return d


def baseline_table(part):
    rows = []
    for m in MEASURES:
        w = wide_table(part, m)
        samples = [x["pre"].values for _, x in w.groupby("group")]
        F, p = stats.f_oneway(*samples)
        rows.append(dict(measure=m, N=len(w), F=F, df1=len(samples) - 1, df2=len(w) - len(samples), p=p))
    return pd.DataFrame(rows)


def contrast_vector_lmm(names, weights):
    """Contrast on (post - pre) for the treatment-coded model time * group (reference: pre, group 1)."""
    v = np.zeros(len(names))
    sw = sum(weights.values())
    for i, n in enumerate(names):
        if n == "time[T.post]":
            v[i] = sw
        elif n.startswith("time[T.post]:group[T."):
            g = int(n.split("group[T.")[1].rstrip("]"))
            v[i] = weights.get(g, 0.0)
    return v


def p_contrast(stat_signed, dist="z", df=None):
    """p-value of a contrast statistic that is signed as IMPROVEMENT (positive = hypothesised direction)."""
    d = norm if dist == "z" else stats.t(df)
    return float(d.sf(stat_signed)) if ONE_SIDED else float(2 * d.sf(abs(stat_signed)))


def contrast_change_score(w, weights):
    """Equivalent analysis on the change scores: sum w_g * mean(change_g), pooled within-group variance."""
    gs = sorted(GROUP_LABELS)
    n = np.array([(w["group"] == g).sum() for g in gs], float)
    mean = np.array([w.loc[w["group"] == g, "change"].mean() for g in gs])
    ssw = sum(((w.loc[w["group"] == g, "change"] - w.loc[w["group"] == g, "change"].mean()) ** 2).sum() for g in gs)
    dfw = n.sum() - len(gs)
    mse = ssw / dfw
    ww = np.array([weights[g] for g in gs])
    est, se = ww @ mean, np.sqrt(mse * (ww ** 2 / n).sum())
    t = est / se
    return est, se, t, 2 * stats.t.sf(abs(t), dfw), np.sqrt(mse), dfw


def morris_d(w, weights, n_boot=N_BOOT, seed=SEED):
    """Morris (2008) d_ppc2 generalised to a weighted contrast of groups:
         d = c * sum_g w_g * (mean_post_g - mean_pre_g) / SD_pre_pooled
       SD_pre_pooled = pooled pre SD over the groups that enter the contrast (weight != 0), df = sum(n_g - 1),
       c = 1 - 3 / (4 df - 1)   (small-sample bias correction).
       For two groups this is exactly Morris' d_ppc2 (treatment vs control). CI (level CI_LEVEL): percentile bootstrap
       (participants resampled within group, pre and post kept together). Sign: raw (post - pre)."""
    gs = [g for g in sorted(weights) if weights[g] != 0]
    data = {g: (w.loc[w["group"] == g, "pre"].values, w.loc[w["group"] == g, "post"].values) for g in gs}
    wt = np.array([weights[g] for g in gs])

    def calc(d):
        df = sum(len(pre) - 1 for pre, _ in d)
        sdp = np.sqrt(sum((len(pre) - 1) * pre.var(ddof=1) for pre, _ in d) / df)
        delta = sum(wi * (post.mean() - pre.mean()) for wi, (pre, post) in zip(wt, d))
        c = 1 - 3 / (4 * df - 1)
        return c * delta / sdp, sdp, df, c
    d0, sdp, df, c = calc([data[g] for g in gs])
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        res = []
        for g in gs:
            pre, post = data[g]
            i = rng.integers(0, len(pre), len(pre))
            res.append((pre[i], post[i]))
        boot[b] = calc(res)[0]
    lo, hi = np.percentile(boot, [50 * (1 - CI_LEVEL), 100 - 50 * (1 - CI_LEVEL)])
    return d0, lo, hi, sdp, df, c


def contrast_ancova(w, weights):
    """post ~ pre + group; contrast on the adjusted post means (adjusted for the pre score)."""
    gs = sorted(GROUP_LABELS)
    X = np.column_stack([np.ones(len(w)), w["pre"].values] + [(w["group"] == g).astype(float).values for g in gs[1:]])
    y = w["post"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dfw = len(y) - X.shape[1]
    mse = (res ** 2).sum() / dfw
    cov = mse * np.linalg.inv(X.T @ X)
    v = np.zeros(X.shape[1])
    for k, g in enumerate(gs[1:]):
        v[2 + k] = weights[g]                           # weights sum to 0: intercept and covariate cancel
    est, se = v @ beta, np.sqrt(v @ cov @ v)
    t = est / se
    return est, se, t, 2 * stats.t.sf(abs(t), dfw)


_ASSUMP = []          # filled by lmm_analysis(): residual checks per measure
_RESID = {}           # measure -> residuals used for the Q-Q plot


def lmm_analysis(part, report):
    """Fit the LMM for every measure; return fixed-effects table and contrast table.
    Also stores model checks in _ASSUMP: Shapiro-Wilk on the LMM residuals (or, without statsmodels, on the residuals
    of the change-score model), Shapiro-Wilk on the change-score residuals and Levene (median-centred) on the change
    scores across the groups."""
    fixed_rows, con_rows = [], []
    _ASSUMP.clear(); _RESID.clear()
    for m in MEASURES:
        w = wide_table(part, m)
        sgn = sign_of(m)
        long = part[part["subject"].isin(w["subject"])][["subject", "group", "time", m]].dropna().rename(columns={m: "y"})
        long["time"] = pd.Categorical(long["time"], ["pre", "post"])
        long["group"] = pd.Categorical(long["group"].astype(str), [str(g) for g in sorted(GROUP_LABELS)])
        res, names = None, None
        if HAVE_SM:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = smf.mixedlm("y ~ time * group", data=long, groups=long["subject"]).fit(reml=True)
                    boundary = any("boundary" in str(c.message) for c in caught)
                names = list(res.model.exog_names)
                k = len(names)
                ci = res.conf_int().iloc[:k]
                for i, n in enumerate(names):
                    fixed_rows.append(dict(measure=m, term=n, estimate=res.fe_params.iloc[i], SE=res.bse.iloc[i],
                                           z=res.tvalues.iloc[i], p=res.pvalues.iloc[i],
                                           ci_low=ci.iloc[i, 0], ci_high=ci.iloc[i, 1]))
                fixed_rows.append(dict(measure=m, term="random intercept variance (participant)",
                                       estimate=float(res.cov_re.iloc[0, 0])))
                fixed_rows.append(dict(measure=m, term="residual variance", estimate=float(res.scale)))
                if boundary:
                    report.append(f"note: {m}: random-intercept variance estimated at the boundary (about 0); "
                                  f"the LMM then equals an OLS model, results are unaffected.")
            except Exception as e:
                report.append(f"LMM failed for {m}: {e}")
                res = None
        # ---- model checks
        cs_resid = (w["change"] - w.groupby("group")["change"].transform("mean")).values
        chk = dict(measure=m, N=len(w), lmm_resid_W=np.nan, lmm_resid_p=np.nan)
        if res is not None:
            r_lmm = np.asarray(res.resid, float)
            t_ = stats.shapiro(r_lmm); chk.update(lmm_resid_W=t_.statistic, lmm_resid_p=t_.pvalue)
            _RESID[m] = ("LMM residuals", r_lmm)
        else:
            _RESID[m] = ("change-score residuals", cs_resid)
        t_ = stats.shapiro(cs_resid); chk.update(changescore_resid_W=t_.statistic, changescore_resid_p=t_.pvalue)
        grp = [x["change"].values for _, x in w.groupby("group") if len(x) >= 3]
        t_ = stats.levene(*grp, center="median"); chk.update(levene_change_F=t_.statistic, levene_change_p=t_.pvalue)
        sd = w.groupby("group")["change"].std(ddof=1)
        chk["change_SD_ratio_max_min"] = float(sd.max() / sd.min())
        _ASSUMP.append(chk)

        for h, wts in HYPOTHESES.items():
            est_cs, se_cs, t_cs, p_cs, sd_resid, dfw = contrast_change_score(w, wts)
            md, md_lo, md_hi, md_sdp, md_df, md_c = morris_d(w, wts)
            est_an, se_an, t_an, p_an = (np.nan,) * 4 if _STD else contrast_ancova(w, wts)   # not meaningful on group-centred data
            row = dict(measure=m, hypothesis=h, N=len(w),
                       change_score_est=sgn * est_cs, change_score_SE=se_cs, change_score_t=sgn * t_cs,
                       change_score_p=p_contrast(sgn * t_cs, "t", dfw),
                       ancova_est=sgn * est_an, ancova_SE=se_an,
                       ancova_p=np.nan if _STD else p_contrast(sgn * t_an, "t", len(w) - (len(GROUP_LABELS) + 1)),
                       ci_level=CI_LEVEL, sidedness="one-sided" if ONE_SIDED else "two-sided")
            if res is not None:
                v = contrast_vector_lmm(names, wts)
                est = float(v @ res.fe_params.values)
                cov = res.cov_params().iloc[:len(names), :len(names)].values
                se = float(np.sqrt(v @ cov @ v))
                z = sgn * est / se                       # signed like the improvement estimate
                zc = norm.ppf(1 - (1 - CI_LEVEL) / 2)
                lo, hi = sorted([sgn * (est - zc * se), sgn * (est + zc * se)])
                row.update(estimate=sgn * est, SE=se, z=z, p=p_contrast(z), p_two_sided=2 * norm.sf(abs(z)),
                           p_one_sided=float(norm.sf(z)), ci_low=lo, ci_high=hi, std_estimate=sgn * est / sd_resid)
            else:                                        # no statsmodels: report the equivalent change-score test
                tc = stats.t.ppf(1 - (1 - CI_LEVEL) / 2, dfw)
                lo, hi = sorted([sgn * (est_cs - tc * se_cs), sgn * (est_cs + tc * se_cs)])
                row.update(estimate=sgn * est_cs, SE=se_cs, z=sgn * t_cs, p=p_contrast(sgn * t_cs, "t", dfw),
                           p_two_sided=p_cs, p_one_sided=float(stats.t.sf(sgn * t_cs, dfw)), ci_low=lo, ci_high=hi,
                           std_estimate=sgn * est_cs / sd_resid)
            lo_m, hi_m = sorted([sgn * md_lo, sgn * md_hi])
            row.update(morris_d=sgn * md, morris_ci_low=lo_m, morris_ci_high=hi_m, morris_pooled_pre_SD=md_sdp,
                       morris_df=md_df, morris_c=md_c)
            con_rows.append(row)
    con = pd.DataFrame(con_rows)
    con["family"] = con["measure"].map(lambda m: "primary" if MEASURES[m][3] else "secondary")
    con["p_holm"] = np.nan
    for h in HYPOTHESES:                                  # Holm across the measures of the same family within a hypothesis
        for fam in ("primary", "secondary"):
            k = (con["hypothesis"] == h) & (con["family"] == fam)
            con.loc[k, "p_holm"] = holm(con.loc[k, "p"].values)
    return pd.DataFrame(fixed_rows), con


# =============================================================================== figures
def fig_qq(out):
    """Q-Q plots of the residuals per measure (normality check of the model)."""
    if not _RESID:
        return
    ms = list(_RESID)
    fig, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 4.0), squeeze=False)
    for ax, m in zip(axs[0], ms):
        lab, r = _RESID[m]
        (osm, osr), (slope, icpt, _) = stats.probplot(r, dist="norm")
        ax.scatter(osm, osr, s=12, color="k", alpha=.6)
        ax.plot(osm, slope * np.asarray(osm) + icpt, color="C3", lw=1.2)
        ax.set_title(MEASURES[m][0], fontsize=10); ax.set_xlabel("Theoretical quantiles"); ax.set_ylabel(f"{lab}")
    fig.tight_layout(); fig.savefig(out / "fig_pp_qq_residuals.png", dpi=150); plt.close(fig)


def fig_prepost(part, m, within, out):
    pal, gs = palette(), sorted(GROUP_LABELS)
    w = wide_table(part, m)
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.4), sharey=True)
    for ax, g in zip(axes, gs):
        x = w[w["group"] == g]
        col = group_colors[str(g)]
        for _, r in x.iterrows():
            ax.plot([0, 1], [r["pre"], r["post"]], color="grey", alpha=.35, lw=.8)
        ax.scatter(np.zeros(len(x)), x["pre"], color=col, alpha=.5, s=14)
        ax.scatter(np.ones(len(x)), x["post"], color=col, alpha=.5, s=14)
        for t, vals in ((0, x["pre"]), (1, x["post"])):
            ci = stats.t.ppf(.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals))
            ax.errorbar(t, vals.mean(), yerr=ci, color=col, marker="o", ms=8, capsize=4, lw=2, zorder=5)
        ax.plot([0, 1], [x["pre"].mean(), x["post"].mean()], color=col, lw=2.5, zorder=4)
        k = within[(within["measure"] == m) & (within["group"] == glabel(g))]
        if len(k):
            ax.text(.5, 1.0, stars(k["p_holm"].iloc[0]), transform=ax.transAxes, ha="center", va="bottom", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pre", "post"]); ax.set_xlim(-.4, 1.4)
        ax.set_title(f"{glabel(g)}\n(n = {len(x)})", fontsize=9, pad=16)
        sns.despine(ax=ax)
    axes[0].set_ylabel(unit_label(m))
    fig.suptitle(MEASURES[m][0] + "  (mean and 95% CI; stars: paired t-test, Holm across groups)", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(out / f"fig_pp_{m}_prepost.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_box(part, m, within, out):
    """One box for pre and one for post in every group (same axis, directly comparable)."""
    w = wide_table(part, m)
    gs = sorted(GROUP_LABELS)
    fig, ax = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(1)
    for i, g in enumerate(gs):
        x = w[w["group"] == g]
        col = group_colors[str(g)]
        for off, t, alpha in ((-.19, "pre", .35), (.19, "post", .9)):
            pos = i + off
            bp = ax.boxplot(x[t].values, positions=[pos], widths=.32, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1.5), whiskerprops=dict(color="k", lw=.8),
                            capprops=dict(color="k", lw=.8), boxprops=dict(edgecolor="k", lw=.8))
            bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(alpha)
            ax.scatter(pos + rng.uniform(-.07, .07, len(x)), x[t], s=10, color="k", alpha=.45, zorder=3)
    lo, hi = w[["pre", "post"]].values.min(), w[["pre", "post"]].values.max()
    span = hi - lo
    ax.set_ylim(lo - 0.05 * span, hi + 0.16 * span)
    for i, g in enumerate(gs):                            # all stars on ONE line, above the data
        k = within[(within["measure"] == m) & (within["group"] == glabel(g))]
        if len(k):
            ax.text(i, hi + 0.06 * span, stars(k["p_holm"].iloc[0]), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels([f"{glabel(g)}\n(n = {(w['group'] == g).sum()})" for g in gs], fontsize=9)
    ax.set_ylabel(unit_label(m))
    ax.set_title(MEASURES[m][0] + "\nlight box = pre, dark box = post; stars: paired t-test, Holm across groups", fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out / f"fig_pp_{m}_boxplot.png", dpi=200)
    plt.close(fig)


def fig_change(part, m, out):
    pal = palette()
    w = wide_table(part, m)
    w["Group"] = w["group"].map(glabel)
    order = [glabel(g) for g in sorted(GROUP_LABELS)]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=w, x="Group", y="improvement", hue="Group", order=order, hue_order=order, palette=pal,
                legend=False, ax=ax, width=.55, fliersize=0)
    sns.stripplot(data=w, x="Group", y="improvement", hue="Group", order=order, hue_order=order, palette=pal,
                  legend=False, ax=ax, dodge=False, alpha=.6, edgecolor="k", linewidth=.4, size=4)
    ax.axhline(0, color="k", lw=.8, ls="--")
    direction = "post - pre" if MEASURES[m][2] else "pre - post"
    ax.set_ylabel(f"Improvement ({direction}; positive = better)\n{unit_label(m)}")
    ax.set_xlabel("")
    ax.set_title(MEASURES[m][0], fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out / f"fig_pp_{m}_change.png", dpi=200)
    plt.close(fig)


def fig_contrasts(con, out):
    prim = con[con["family"] == "primary"]
    hyps = list(HYPOTHESES)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    ms = [m for m in MEASURES if MEASURES[m][3]]
    for ax, h in zip(axes, hyps):
        for i, m in enumerate(ms):
            r = prim[(prim["measure"] == m) & (prim["hypothesis"] == h)].iloc[0]
            lo, hi, e = r["morris_ci_low"], r["morris_ci_high"], r["morris_d"]      # Morris (2008) d, bootstrap CI
            ax.errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", color="k", capsize=4)
            ax.text(hi, i + .18, stars(r["p"]) if r["p"] < ALPHA else "", ha="left", fontsize=10)
        ax.axvline(0, color="k", lw=.8, ls="--")
        ax.set_yticks(range(len(ms))); ax.set_yticklabels([MEASURES[m][0] for m in ms], fontsize=8)
        ax.set_title(h, fontsize=9)
        ax.set_xlabel(f"Morris d: difference in improvement\n(pooled pre-SD units, {CI_LEVEL:.0%} bootstrap CI)")
        sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out / "fig_pp_contrasts.png", dpi=200)
    plt.close(fig)


# =============================================================================== main
def analyse(part, out, hit_note, standardized=False, baseline_part=None):
    global _STD
    _STD = standardized
    report = ["PRE/POST ANALYSES - visual search and Go/NoGo", "=" * 60,
              f"statsmodels available: {HAVE_SM}  (LMM {'fitted' if HAVE_SM else 'NOT fitted; change-score test reported instead'})",
              "Effects are IMPROVEMENTS (positive = better; reaction times: pre - post).",
              f"Planned contrasts: {'ONE-sided p-values (directed, preregistered hypotheses), ' if ONE_SIDED else 'two-sided p-values, '}"
              f"{CI_LEVEL:.0%} confidence intervals" + (" (two-sided 90% CI = same critical value as the one-sided test at alpha = .05)" if ONE_SIDED else "") + ".", ""]
    if standardized:
        report += ["STANDARDISED ANALYSIS: every measure = (x - pre mean of own group) / pooled pre SD  ->  all groups start at 0,",
                   "estimates are in pre-SD units (see table_pp_standardization.csv). The baseline test below uses the RAW pre scores.",
                   "ANCOVA columns are empty here (not meaningful on group-centred data).", ""]

    d = descriptives(part)
    d.to_csv(out / "table_pp_descriptives.csv", index=False, float_format="%.4g")
    within = within_group_change(part)
    within.to_csv(out / "table_pp_within_group_change.csv", index=False, float_format="%.4g")
    base = baseline_table(baseline_part if baseline_part is not None else part)
    base.to_csv(out / "table_pp_baseline_group_differences.csv", index=False, float_format="%.4g")
    fixed, con = lmm_analysis(part, report)
    if len(fixed):
        fixed.to_csv(out / "table_pp_lmm_fixed_effects.csv", index=False, float_format="%.4g")
    con.to_csv(out / "table_pp_contrasts.csv", index=False, float_format="%.4g")
    assump = pd.DataFrame(_ASSUMP)
    assump.to_csv(out / "table_pp_assumptions.csv", index=False, float_format="%.4g")
    fig_qq(out)

    n = part.drop_duplicates("subject").groupby("group").size()
    report.append(hit_note)
    report.append("Participants per group: " + ", ".join(f"{glabel(g)} {c}" for g, c in n.items()))
    report.append("")
    for m in MEASURES:
        report.append(f"--- {MEASURES[m][0]} ({'primary' if MEASURES[m][3] else 'secondary'}) ---")
        b = base[base["measure"] == m].iloc[0]
        report.append(f"baseline group difference (pre): F({int(b.df1)},{int(b.df2)}) = {b.F:.2f}, p = {fmt_p(b.p)}")
        for _, r in within[within["measure"] == m].iterrows():
            report.append(f"  {r['group']:<22} n={int(r['N'])}  improvement {r['improvement_mean']:+.3f} "
                          f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  t({int(r['df'])})={r['t']:.2f}, p={fmt_p(r['p'])}, "
                          f"p_Holm={fmt_p(r['p_holm'])}, dz={r['dz']:.2f}")
        for _, r in con[con["measure"] == m].iterrows():
            report.append(f"  {r['hypothesis']:<34} diff = {r['estimate']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], "
                          f"z/t = {r['z']:.2f}, p{'(1-sided)' if ONE_SIDED else ''} = {fmt_p(r['p'])}, p_Holm(family) = {fmt_p(r['p_holm'])}, "
                          f"Morris d = {r['morris_d']:+.2f} [{r['morris_ci_low']:+.2f}, {r['morris_ci_high']:+.2f}] "
                          f"| ANCOVA p = {fmt_p(r['ancova_p'])}")
        report.append("")
    report += ["=" * 60, "MODEL CHECKS (see table_pp_assumptions.csv, fig_pp_qq_residuals.png)", "=" * 60,
               "Contrasts: Shapiro-Wilk on the LMM residuals (lmm_resid_p) and on the change-score residuals; Levene",
               "(median-centred) on the pre-to-post changes across the four groups; ratio of the largest to the smallest",
               "group SD of the changes (rule of thumb: < 2 is unproblematic). The change-score and ANCOVA columns of the",
               "contrast table are the robustness checks for the contrasts.", ""]
    for c in _ASSUMP:
        report.append(f"  {MEASURES[c['measure']][0]:<32} LMM residuals: p = {fmt_p(c['lmm_resid_p']) or 'n/a (LMM not fitted)'}; "
                      f"change-score residuals: p = {fmt_p(c['changescore_resid_p'])}; Levene on changes: "
                      f"p = {fmt_p(c['levene_change_p'])}; SD ratio = {c['change_SD_ratio_max_min']:.2f}")
    report += ["", "Within-group tests: Shapiro-Wilk on the pre-to-post differences per group (p < .05 = non-normal) and",
               "Wilcoxon signed-rank tests (Holm across the four groups) as robustness checks for the paired t-tests.", ""]
    for _, r in within.iterrows():
        report.append(f"  {MEASURES[r['measure']][0]:<32} {r['group']:<22} Shapiro p = {fmt_p(r['shapiro_diff_p'])}; "
                      f"t-test p_Holm = {fmt_p(r['p_holm'])}; Wilcoxon p_Holm = {fmt_p(r['p_wilcoxon_holm'])}")
    (out / "stats_report_prepost.txt").write_text("\n".join(report), encoding="utf-8")

    for m in MEASURES:
        fig_prepost(part, m, within, out)
        fig_box(part, m, within, out)
        fig_change(part, m, out)
    fig_contrasts(con, out)
    print("\n".join(report))
    print(f"\nall files in {out}")
    _STD = False


def main(root=PATHBEH, out=OUTDIR):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    part, log = load_all(Path(root))
    log.to_csv(out / "prepost_loading_log.csv", index=False)
    print(log["status"].str.replace(r"\d+ csv", "n csv", regex=True).value_counts().to_string())
    if part.empty:
        print("no data loaded - check PATHBEH"); return
    cols_low = ["subject", "group", "time", "gng_hit", "gng_acc", "gng_fa", "gng_dprime"]
    low_hit = part[part["gng_hit"] < HIT_FLAG]
    low_acc = part[part["gng_acc"] < ACC_FLAG]
    low = part[(part["gng_hit"] < HIT_FLAG) | (part["gng_acc"] < ACC_FLAG)][cols_low]
    low.assign(group=low["group"].map(glabel)).to_csv(out / "table_pp_low_hit_rate.csv", index=False, float_format="%.4g")
    hit_note = (f"Go/NoGo hit rate < {HIT_FLAG:.0%}: {low_hit['subject'].nunique()} participant(s) "
                f"({', '.join(sorted(low_hit['subject'].unique()))})\n"
                f"Go/NoGo accuracy < {ACC_FLAG:.0%}: {low_acc['subject'].nunique()} participant(s) "
                f"({', '.join(sorted(low_acc['subject'].unique()))}); see table_pp_low_hit_rate.csv")
    bad_mask = pd.Series(False, index=part.index)
    crit = []
    if MIN_HIT_RATE is not None:
        bad_mask |= part["gng_hit"] < MIN_HIT_RATE; crit.append(f"hit rate < {MIN_HIT_RATE:.0%}")
    if MIN_ACCURACY is not None:
        bad_mask |= part["gng_acc"] < MIN_ACCURACY; crit.append(f"accuracy < {MIN_ACCURACY:.0%}")
    if crit:
        bad = part.loc[bad_mask, "subject"].unique()
        gcols = [c for c in part.columns if c.startswith("gng_")]
        part.loc[part["subject"].isin(bad), gcols] = np.nan
        hit_note += f"\nREMOVED from the Go/NoGo measures ({' or '.join(crit)} in pre or post): {len(bad)} participant(s)"
    else:
        hit_note += "\nNobody removed (MIN_HIT_RATE = MIN_ACCURACY = None)"
    # ---- RT outliers
    rt_col = {"vs": "vs_rt", "gng": "gng_rt"}
    flags = []
    for task, col in rt_col.items():
        for t, x in part.groupby("time"):
            v = x[col]
            logv = np.log(v.where(v > 0))
            med = logv.median(); mad = 1.4826 * (logv - med).abs().median()
            zr = (logv - med) / mad if mad > 0 else logv * np.nan
            fx = OUTLIER_FIXED_MAX.get(task)
            for idx in x.index:
                flags.append(dict(task=task, subject=part.at[idx, "subject"], group=glabel(part.at[idx, "group"]), time=t,
                                  rt=part.at[idx, col], robust_z=zr[idx],
                                  over_fixed_max=bool(fx is not None and part.at[idx, col] > fx),
                                  beyond_mad=bool(abs(zr[idx]) > OUTLIER_MAD_K)))
    fl = pd.DataFrame(flags)
    fl[fl["over_fixed_max"] | fl["beyond_mad"]].to_csv(out / "table_pp_outliers.csv", index=False, float_format="%.4g")
    out_note = []
    for task, col in rt_col.items():
        k = fl[fl["task"] == task]
        fixed_ids = sorted(k.loc[k["over_fixed_max"], "subject"].unique())
        mad_ids = sorted(k.loc[k["beyond_mad"], "subject"].unique())
        out_note.append(f"RT outliers {task}: fixed limit {OUTLIER_FIXED_MAX.get(task)} s flags {len(fixed_ids)} "
                        f"({', '.join(fixed_ids)}); MAD rule (k={OUTLIER_MAD_K}) flags {len(mad_ids)} ({', '.join(mad_ids)})")
        chosen = fixed_ids if OUTLIER_METHOD == "fixed" else mad_ids if OUTLIER_METHOD == "mad" else []
        if chosen and task not in OUTLIER_TASKS:
            out_note.append(f"  {task}: {len(chosen)} flagged by '{OUTLIER_METHOD}' but NOT removed (OUTLIER_TASKS = {OUTLIER_TASKS})")
            chosen = []
        if chosen:
            cols = [c for c in part.columns if c.startswith(task + "_")]
            part.loc[part["subject"].isin(chosen), cols] = np.nan
            out_note.append(f"  REMOVED from the {task} measures (method '{OUTLIER_METHOD}'): {len(chosen)} participant(s)")
    hit_note += "\n" + "\n".join(out_note) + ("" if OUTLIER_METHOD else "\nNo outlier removal (OUTLIER_METHOD = None)")
    part.to_csv(out / "prepost_participants.csv", index=False, float_format="%.5g")
    dg = pd.DataFrame(DIAG)
    dg.to_csv(out / "table_pp_gng_diagnostic.csv", index=False, float_format="%.4g")
    pooled = dg.groupby(["by", "value"]).agg(participants=("subject", "nunique"), trials=("n_trials", "sum"),
                                             mean_response_rate=("response_rate", "mean")).reset_index()
    pooled.to_csv(out / "table_pp_gng_diagnostic_pooled.csv", index=False, float_format="%.4g")
    print("\nGo/NoGo diagnostic: response rate by tone value and by reconstructed trial type\n" + pooled.to_string(index=False))

    analyse(part, out, hit_note)
    if STANDARDIZE_PRE:
        zpart, consts = standardize_pre(part)
        zout = out / "standardized"; zout.mkdir(exist_ok=True)
        zpart.to_csv(zout / "prepost_participants.csv", index=False, float_format="%.5g")
        consts.to_csv(zout / "table_pp_standardization.csv", index=False, float_format="%.5g")
        (zout / "standardized.flag").write_text("pooled pre-SD standardisation", encoding="utf-8")
        analyse(zpart, zout, hit_note, standardized=True, baseline_part=part)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if Path(a).is_dir()]      # Jupyter/VS Code pass --f=... which is ignored
    main(args[0] if args else PATHBEH)