# MoCo: analysis code for a cognitive-motor dual-task study

Code for the gait (step/stride) detection and the statistical analysis of an acute cognitive-motor dual-task (CM-DT)
study in young healthy adults. Participants walked an obstacle course with or without a concurrent listening task
(dual-speaker paradigm), or sat and did the listening task only. Visual search and an auditory Go/NoGo task were
measured before and after the intervention.

> **Data are not part of this repository.** [Add a data availability statement or a link to the data repository.]
> All paths in the scripts (`Q:/Neuro/...`) are examples and have to be adapted (see *Configuration*).

## Design in brief

| Group | Label | Condition |
|---|---|---|
| 1 | STC | single task cognitive (seated listening task) |
| 2 | STM | single task motor (obstacle course) |
| 3 | DT-E (CM-DT1) | dual task, easy |
| 4 | DT-D (CM-DT2) | dual task, difficult |

About 22 participants per group, random allocation, one acute session.

Preregistered, directed contrasts on the pre-to-post change (implemented in `07_prepost_stats.py`):

- **H1:** movement groups [STM, DT-E, DT-D] vs STC, weights (-1, 1/3, 1/3, 1/3)
- **H2:** dual-task groups [DT-E, DT-D] vs single-task groups [STC, STM], weights (-1/2, -1/2, 1/2, 1/2)
- **H3:** DT-D vs DT-E, weights (0, 0, -1, 1)

Primary outcomes: visual search RT, Go/NoGo hit RT, Go/NoGo d'. Gait, story-question accuracy and heart rate serve as
manipulation checks.

## Repository content

### Gait: trigger correction and step detection (MATLAB)

Run in this order:

| Script | Purpose |
|---|---|
| `mek_01_correct_triggers.m` | two-stage trigger correction: stage 1 lap triggers (`mek_lap_gui`), stage 2 A/S element triggers (`mek_trigger_gui`) |
| `mek_02_extract_gait.m` | step/stride detection from the ear and foot IMUs per lap and element (`mek_gait_analysis`); QC plots per participant |
| `mek_03_group_table.m` | collects all participants into the long tables `gait_lap_level.csv`, `gait_participant_element.csv`, `gait_whole_lap.csv` |

Helpers: `mek_load_motion.m`, `mek_elements_from_triggers.m`, `mek_laps_from_triggers.m`, `mek_lap_issues.m`,
`mek_lap_stops.m`, `mek_assign_laps.m`, `mek_propose_laps.m`, `mek_gait_qc_plot.m`, `load_subject_h5.m`.
Requires the Signal Processing Toolbox and `load_xdf` on the MATLAB path.

### Gait: Python route (HDF5 files)

| Script | Purpose |
|---|---|
| `00_inspect_hdf5.py` | prints the structure of one HDF5 file |
| `01_explore_xdf.py` | first look at one XDF recording (streams, sampling rates, markers) |
| `02_build_events.py` + `gait_tools.py` | clean event, lap and element tables per participant with automatic checks and manual corrections |
| `03_extract_gait.py` + `gait_features.py` | gait metrics per lap and element from the two Movella DOT sensors |

Both routes produce per-lap and per-element gait tables. [State here which route produced the results in the paper.]

### Statistics and figures (Python)

Run `05` first, then the others. Each script prints its output folder and writes tables (CSV), a text report and figures.

| Script | Purpose |
|---|---|
| `00_sample_desc.py` | sample description, subjective load ratings, type of sport per group |
| `04_group_stats.py` | gait per obstacle element (group effect, Tukey HSD, development over laps, dual-task cost) |
| `04b_obstacle_stats.py` | cadence and stride time restricted to the obstacle elements; combined figure (A lap time, B cadence, C stride time) |
| `05_accuracy_stats.py` | accuracy of the story questions; participants below `MIN_STORY_ACC` are excluded here |
| `06_hr_stats.py` | heart rate per group and block (pre, intervention, post) |
| `06b_hr_pre_individual.py` | pre-block heart rate for each participant, one plot per group |
| `07_prepost_stats.py` | pre/post analysis of the cognitive outcomes with planned contrasts H1 to H3 |
| `08_publication_figures.py` | publication figures from the output of 07 (and of 04, 06, 05) |
| `09_individual_effects.py` | individual-effects correlations (accuracy and obstacle-corrected stride time with the outcomes) |

Typical order: `05`, `04`, `04b`, `06`, `07`, `08`, `09`.

## Requirements

- Python 3 with `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`; `statsmodels` (mixed model in `07`); `h5py`, `pyxdf` for the
  Python gait route. Without `statsmodels`, `07` still runs the change-score and ANCOVA cross-checks but not the mixed model.
- MATLAB with the Signal Processing Toolbox for the MATLAB gait route.

## Configuration

Paths and analysis settings sit at the top of each script (`PATHBEH`, `OUTDIR`, `PATHGAIT`, `PATHHR`, ...).
Most scripts also accept a folder on the command line, for example:

```
python 07_prepost_stats.py path/to/sourcedata
python 08_publication_figures.py path/to/07-output gait=path/to/gait hr=path/to/hr acc=path/to/accuracy
python 09_individual_effects.py path/to/07-output acc=path/to/accuracy_participants.csv obst=path/to/obstacle_values.csv
python 04b_obstacle_stats.py path/to/gait-folder
python 00_sample_desc.py path/to/DualTask_SampleDesc.csv
```

Settings that matter for the results (in `07_prepost_stats.py` unless stated otherwise):

| Setting | Meaning |
|---|---|
| `ONE_SIDED`, `CI_LEVEL` | directed contrast tests (one-sided p) with 90% CIs; set `ONE_SIDED = False` for two-sided tests with 95% CIs |
| `OUTLIER_METHOD`, `OUTLIER_TASKS` | RT outlier rule (`None`, `"fixed"`, `"mad"`) and the tasks it is applied to (default: visual search only) |
| `MIN_HIT_RATE`, `MIN_ACCURACY` | optional Go/NoGo exclusion criteria (off by default) |
| `GNG_RULE` | Go/NoGo trial classification (`"after_change"`: the NoGo trial is the trial after a tone change) |
| `EXCLUDE` | participants to leave out |
| `MIN_STORY_ACC` (`05_accuracy_stats.py`) | accuracy cutoff (default 0.30) for the story-question analysis and the accuracy correlations |

## Analysis in brief

- **Pre/post model:** `outcome ~ time * group + (1 | participant)` (REML), contrasts on the pre-to-post change, effects expressed as
  improvement (positive = hypothesised direction; for RTs the sign is flipped). Holm correction across the three primary
  outcomes within each hypothesis.
- **Effect sizes:** Morris (2008) d_ppc2 generalised to weighted contrasts, with percentile bootstrap CIs.
- **Cross-checks:** change-score analysis and ANCOVA on the post score.
- **Standardised data:** outcomes can also be expressed in units of the pooled pre-SD (with the group pre means as baseline).
- **Gait:** group effects with ANOVA and Tukey HSD; obstacle-only analysis from the per-participant mean of the obstacle elements.
- **Individual effects:** group-centred Spearman correlations (pooled and per group) with bootstrap CIs and partial correlations
  controlling for baseline.


