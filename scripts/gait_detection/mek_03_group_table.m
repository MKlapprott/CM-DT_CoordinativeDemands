% mek_03_group_table.m
% Step 3: collect all <id>_gait.mat into long tables for the group analysis.
%   gait_lap_level.csv            subject, group, lap, element, metrics (one row per lap x element)
%   gait_participant_element.csv  mean across laps per participant and element (the main analysis table)
%   gait_participant_lap.csv      lap durations: mean across laps per participant
% Only laps with lap_ok = true are used (laps still flagged REVIEW are left out).
% Means ignore NaN; n_laps = number of laps that contributed a non-NaN stride_time_mean (foot IMU).
% Primary gait metrics = FOOT IMU (right-foot strides): stride_time_mean/sd/cv, foot_cadence.
% The ear columns (step_time_*, cadence) are optional and only present when the ear IMU was usable.

close all; clear all; clc; 

PATHOUT = 'Q:\Neuro\data\projects\mek_MoCo\derivatives\triggers_matlab\';
MAINPATH = 'Q:\Neuro\data\projects\mek_MoCo\';                                                       % adjust this path to your local environment!!!
cd(MAINPATH)

PATHIN = [MAINPATH, 'sourcedata\'];  

PATHGAIT = 'Q:\Neuro\data\projects\mek_MoCo\derivatives\gait_matlab\';

files = dir(fullfile(PATHGAIT, '*_gait.mat'));
M = [];  L = [];  W = [];
for f = 1:numel(files)
    S = load(fullfile(files(f).folder, files(f).name), 'met', 'laps', 'id', 'cond', 'pk');
    m = S.met;  n = height(m);
    m.subject = repmat(string(S.id), n, 1);  m.group = repmat(S.cond, n, 1);
    l = S.laps;  nl = height(l);
    l.subject = repmat(string(S.id), nl, 1);  l.group = repmat(S.cond, nl, 1);
    M = [M; m];  L = [L; l]; %#ok<AGROW>

    % ---- whole laps: all valid foot stride intervals of a lap pooled (all 9 elements)
    fp = S.pk(S.pk.source == "foot" & ~isnan(S.pk.dur), :);
    nStr = zeros(nl, 1);  stMean = nan(nl, 1);
    for i = 1:nl
        d = fp.dur(fp.lap == l.lap(i));
        nStr(i) = numel(d);
        if ~isempty(d), stMean(i) = mean(d); end
    end
    w = table(l.subject, l.group, l.lap, l.lap_ok, l.lap_dur_trig, l.lap_dur_psy, nStr, stMean, 120 ./ stMean, ...
        'VariableNames', {'subject','group','lap','lap_ok','dur','lap_dur_psy','n_strides','stride_time_mean','foot_cadence'});
    W = [W; w]; %#ok<AGROW>
end
% dur = first element start to last element stop (A/S triggers). lap_dur_psy (lap_start -> lap_stop) is NOT a
% performance measure in the single-task condition, where lap_stop is a fixed timer (~120 s).
writetable(W, fullfile(PATHGAIT, 'gait_whole_lap.csv'));
M = movevars(M, {'subject','group'}, 'Before', 1);
L = movevars(L, {'subject','group'}, 'Before', 1);
writetable(M, fullfile(PATHGAIT, 'gait_lap_level.csv'));

% ---- participant x element (mean across laps)
Mk = M(M.lap_ok, :);
vars = setdiff(Mk.Properties.VariableNames, {'subject','group','lap','elem','name','lap_ok','n_manual'}, 'stable');
[g, subj, grp, elem] = findgroups(Mk.subject, Mk.group, Mk.elem);
P = table(subj, grp, elem, splitapply(@(x) x(1), Mk.name, g), ...
    splitapply(@(x) sum(~isnan(x)), Mk.stride_time_mean, g), ...
    'VariableNames', {'subject','group','elem','name','n_laps'});
for v = 1:numel(vars)
    P.(vars{v}) = splitapply(@(x) mean(x, 'omitnan'), Mk.(vars{v}), g);
end
writetable(P, fullfile(PATHGAIT, 'gait_participant_element.csv'));

% ---- participant lap durations
Lk = L(L.lap_ok, :);
[g, subj, grp] = findgroups(Lk.subject, Lk.group);
Q = table(subj, grp, splitapply(@numel, Lk.lap, g), ...
    splitapply(@(x) mean(x, 'omitnan'), Lk.lap_dur_psy, g), ...
    splitapply(@(x) mean(x, 'omitnan'), Lk.lap_dur_trig, g), ...
    'VariableNames', {'subject','group','n_laps','lap_dur_psy','lap_dur_trig'});
writetable(Q, fullfile(PATHGAIT, 'gait_participant_lap.csv'));

fprintf('%d participants, %d lap x element rows, %d participant x element rows\n', ...
    numel(files), height(M), height(P));
