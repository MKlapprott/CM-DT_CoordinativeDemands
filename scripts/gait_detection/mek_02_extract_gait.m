% mek_02_extract_gait.m
% Step 2: gait metrics per participant, per lap and per element, from the CORRECTED triggers
% (<id>_triggers.mat from mek_01_correct_triggers.m, stage 2) and the IMU data.
%
% Output in PATHGAIT, per participant:
%   <id>_gait.mat           metrics, peaks, laps, cfg, ...
%   <id>_gait_metrics.csv   one row per lap x element
%   <id>_qc_whole.png / <id>_qc_lap.png   detected steps/strides -> LOOK AT THESE
% and participant_gait_summary.csv.
%
% Needs in the workspace: sub_names, subs_info (column 3 = group), n_subs.
% Needs on the path: load_xdf and the mek_*.m files. Signal Processing Toolbox.

%% Settings

close all; clear all; clc; 

PATHOUT = 'MAINPATH\derivatives\triggers_matlab\';
MAINPATH = 'MAINPATH\mek_MoCo\';                                                       % adjust this path to your local environment!!!
cd(MAINPATH)

PATHIN = [MAINPATH, 'sourcedata\'];  

PATHTRIG = 'MAINPATH\derivatives\triggers_matlab\';
PATHGAIT = 'MAINPATH\derivatives\gait_matlab\';
ONLY     = {};          % e.g. {'sub-023'}; empty = everybody with a *_triggers.mat

cfg.nElem     = 9;
cfg.elemNames = {'outdoor_walking','balancing','indoor_walking_1','gait_adaptation','indoor_walking_2', ...
                 'coordination_ladder','hand_eye_coordination','slalom','indoor_walking_3'};
% Ear IMU (steps; optional cross-check)
cfg.useEar      = false;      % false = foot IMU only: no ear detection, no ear panel in the QC plot,
                              % ear columns stay NaN. true = also detect ear steps (cross-check)
cfg.earAxis     = 3;         % acceleration channel used (3 = z; check in the QC plots)
cfg.earBand     = [0.7 4];    % Hz band-pass
cfg.earMinDist  = 0.30;       % s, minimum time between two steps
cfg.earPromFrac = 0.5;        % peak prominence >= this * SD of the element signal
% Foot IMU (strides of the right foot)
cfg.footLow      = 6;         % Hz low-pass of the gyro norm
cfg.footMinDist  = 0.50;      % s
cfg.footMinPeak  = 50;        % deg/s: absolute minimum peak height (rate derived from the Euler angles)
cfg.footPeakFrac = 0.30;      % peak height >= this * 75th percentile of the candidate peak heights (keep LOW)
cfg.footDistFrac = 0.70;      % min spacing of foot peaks = this * stride time (2 ear steps) of the element;
                              % this is what suppresses the small secondary peak (raise to 0.8 if it still shows)
% Plausible intervals (outside = ignored for mean/SD/CV, e.g. pauses or missed steps)
cfg.stepRange   = [0.25 2.5]; % s
cfg.strideRange = [0.50 4.0]; % s
cfg.pad         = 1.5;        % s context around an element for filtering/peak search
cfg.useReviewLaps = false;    % true = also analyse laps that were still flagged REVIEW
% Length of each element in metres, for gait speed (NaN = unknown -> speed stays NaN). FILL IN.
cfg.elemLength  = nan(1, 9);

if ~exist(PATHGAIT, 'dir'), mkdir(PATHGAIT); end
rows = {};

subs_info = readtable([PATHIN, 'DualTask_SampleDesc.xlsx']);
n_subs = size(subs_info, 1);

sub_names = table2cell(subs_info(:,2));
sub_names = replace(sub_names, "sub-", "sub-0");

%% Loop
for sub = 1:n_subs
    cond = subs_info{sub, 3};
    if cond == 1, continue; end
    id = sub_names{sub};
    if ~isempty(ONLY) && ~ismember(id, ONLY), continue; end
    info = struct('subject', id, 'condition', cond, 'status', 'not_processed', 'note', '', ...
                  'n_laps_ok', NaN, 'n_elements', NaN, 'median_ear_steps_per_elem', NaN, ...
                  'median_foot_strides_per_elem', NaN);
    try
        trigFile = fullfile(PATHTRIG, [id '_triggers.mat']);
        if ~exist(trigFile, 'file')
            info.status = 'skipped';  info.note = 'no _triggers.mat (run mek_01 stage 2)';
        else
            fprintf('%s ...\n', id);
            S = load(trigFile, 'elements', 'lap_qc', 'lapStart', 'lapStop', 'T0', 'xdf_file');
            D = mek_load_motion(S.xdf_file);
            if abs(D.T0 - S.T0) > 1e-6
                error('T0 of the XDF differs from the one stored with the triggers');
            end
            [met, pk, sig] = mek_gait_analysis(D, S.elements, cfg);
            laps = lap_table(S.elements, S.lapStart, S.lapStop);

            save(fullfile(PATHGAIT, [id '_gait.mat']), 'met', 'pk', 'laps', 'cfg', ...
                 'id', 'cond', '-v7');
            writetable(met, fullfile(PATHGAIT, [id '_gait_metrics.csv']));
            mek_gait_qc_plot(sig, S.elements, pk, fullfile(PATHGAIT, [id '_qc']), id);

            ok = met.lap_ok;
            info.n_laps_ok = sum(S.lap_qc.status == "OK");
            info.n_elements = sum(ok);
            info.median_ear_steps_per_elem = median(met.ear_n_peaks(ok), 'omitnan');
            info.median_foot_strides_per_elem = median(met.foot_n_strides(ok), 'omitnan');
            info.status = 'processed';
        end
    catch err
        info.status = 'FAILED';  info.note = err.message;
        fprintf(2, '%s FAILED: %s\n', id, err.message);
    end
    rows{end+1} = info; %#ok<SAGROW>
    writetable(struct2table([rows{:}], 'AsArray', true), fullfile(PATHGAIT, 'participant_gait_summary.csv'));
end
disp(struct2table([rows{:}], 'AsArray', true));

% ========================================================================
function laps = lap_table(el, lapStart, lapStop)
% duration of every lap, two ways:
%   lap_dur_psy  = lap_stop - lap_start (lap triggers)
%   lap_dur_trig = last element stop - first element start (A/S triggers; only if lap_ok)
nL = numel(lapStart);
lap = (1:nL)';  dpsy = lapStop(:) - lapStart(:);  dtrig = nan(nL, 1);  ok = false(nL, 1);
for i = 1:nL
    m = el.lap == i;
    if any(m)
        ok(i) = all(el.lap_ok(m));
        if ok(i), dtrig(i) = max(el.t_stop(m)) - min(el.t_start(m)); end
    end
end
laps = table(lap, lapStart(:), lapStop(:), dpsy, dtrig, ok, ...
    'VariableNames', {'lap','lap_start','lap_stop','lap_dur_psy','lap_dur_trig','lap_ok'});
end

%%

