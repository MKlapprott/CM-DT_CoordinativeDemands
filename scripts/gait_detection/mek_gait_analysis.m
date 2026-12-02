function [met, pk, sig] = mek_gait_analysis(D, el, cfg)
% MEK_GAIT_ANALYSIS  Step / stride metrics per lap x element for ONE participant.
%
%   [met, pk, sig] = mek_gait_analysis(D, el, cfg)
%
%   D    output of mek_load_motion (same XDF the triggers were corrected on)
%   el   `elements` table from <id>_triggers.mat (lap, elem, name, t_start, t_stop, dur, n_manual, lap_ok)
%   cfg  see mek_02_extract_gait.m (earAxis, earBand, earMinDist, earPromFrac, footLow, footMinDist,
%        footMinPeak, footPeakFrac, stepRange, strideRange, elemLength, useReviewLaps, pad, elemNames)
%
%   met  one row per lap x element: durations and metrics
%          ear (= STEPS, left+right foot):  ear_n_peaks, ear_n_steps, step_time_mean/sd/cv, cadence
%          foot (= STRIDES, right foot):    foot_n_strides, stride_time_mean/sd/cv, foot_cadence
%          speed = elem_length / dur  (NaN unless cfg.elemLength is filled in)
%   pk   every detected peak: lap, elem, source ("ear"/"foot"), t, dur (interval to the previous peak
%        in the same element; NaN for the first peak or if outside the plausible range)
%   sig  filtered signals used for detection (for plotting)
%
% Method
%   ear : band-pass (cfg.earBand) of free acceleration along cfg.earAxis; one peak = one step.
%   foot: norm of the angular rate (derivative of the unwrapped Euler angles; axis independent),
%         low-pass cfg.footLow; the swing phase gives one large peak per stride of the right foot
%         (stance ~ 0 deg/s).
%   Peaks are searched in each element (+/- cfg.pad s so filter edges do not matter) and kept only
%   if inside [t_start, t_stop]. SD/CV need >= 3 valid intervals.

sig = make_signals(D, cfg);
nR  = height(el);
tmpl = struct('lap', NaN, 'elem', NaN, 'name', "", 'lap_ok', false, 'n_manual', NaN, 'dur', NaN, ...
    'ear_n_peaks', NaN, 'ear_n_steps', NaN, 'step_time_mean', NaN, 'step_time_sd', NaN, ...
    'step_time_cv', NaN, 'cadence', NaN, ...
    'foot_n_peaks', NaN, 'steps_per_stride', NaN, ...
    'foot_n_strides', NaN, 'stride_time_mean', NaN, 'stride_time_sd', NaN, ...
    'stride_time_cv', NaN, 'foot_cadence', NaN, 'elem_length', NaN, 'speed', NaN);
rows = repmat(tmpl, max(nR, 1), 1);
parts = {};

for q = 1:nR
    r = tmpl;
    r.lap = el.lap(q);  r.elem = el.elem(q);  r.lap_ok = logical(el.lap_ok(q));
    r.n_manual = el.n_manual(q);  r.dur = el.dur(q);
    nm = string(el.name(q));
    if nm == "" && r.elem <= numel(cfg.elemNames), nm = string(cfg.elemNames{r.elem}); end
    r.name = nm;
    if r.elem <= numel(cfg.elemLength), r.elem_length = cfg.elemLength(r.elem); end
    r.speed = r.elem_length / r.dur;

    if r.lap_ok || cfg.useReviewLaps
        t0 = el.t_start(q);  t1 = el.t_stop(q);
        medStep = NaN;                                   % median ear step time of this element
        if ~isempty(sig.ear)
            tp = find_peaks_ear(sig.ear, t0, t1, cfg);
            [d, dv] = intervals(tp, cfg.stepRange);
            [m, sd, cv] = summ(dv);
            r.ear_n_peaks = numel(tp);  r.ear_n_steps = numel(dv);
            r.step_time_mean = m;  r.step_time_sd = sd;  r.step_time_cv = cv;
            r.cadence = 60 / m;
            if ~isempty(dv), medStep = median(dv); end
            parts{end+1} = peakTable(r, "ear", tp, d); %#ok<AGROW>
        end
        if ~isempty(sig.foot)
            % minimum spacing of foot peaks: fraction of the stride time (= 2 ear steps) of this element,
            % so the small secondary peak within a stride is suppressed whatever its height
            % (stride period estimated from the foot signal itself -> no ear IMU needed)
            md = foot_min_dist(sig.foot, t0, t1, cfg);
            tp = find_peaks_foot(sig.foot, t0, t1, cfg, md);
            [d, dv] = intervals(tp, cfg.strideRange);
            [m, sd, cv] = summ(dv);
            r.foot_n_peaks = numel(tp);
            r.steps_per_stride = r.ear_n_peaks / numel(tp);   % should be ~2 (ear steps / right-foot strides)
            r.foot_n_strides = numel(dv);
            r.stride_time_mean = m;  r.stride_time_sd = sd;  r.stride_time_cv = cv;
            r.foot_cadence = 2 * 60 / m;                 % 2 steps per stride
            parts{end+1} = peakTable(r, "foot", tp, d); %#ok<AGROW>
        end
    end
    rows(q) = r;
end

if nR == 0
    met = struct2table(tmpl);  met(1, :) = [];
else
    met = struct2table(rows);
end
if isempty(parts)
    pk = table(zeros(0,1), zeros(0,1), strings(0,1), zeros(0,1), zeros(0,1), ...
        'VariableNames', {'lap','elem','source','t','dur'});
else
    pk = vertcat(parts{:});
end
end

% ------------------------------------------------------------------------
function sig = make_signals(D, cfg)
sig = struct('ear', [], 'foot', [], 'footAcc', []);
if ~isempty(D.ear) && (~isfield(cfg, 'useEar') || cfg.useEar)
    fs = D.ear.fs;
    [b, a] = butter(2, cfg.earBand / (fs/2), 'bandpass');
    x = D.ear.acc(:, cfg.earAxis);  x(~isfinite(x)) = 0;
    sig.ear = struct('t', D.ear.t, 'x', filtfilt(b, a, x), 'fs', fs);
end
if ~isempty(D.foot)
    fs = D.foot.fs;
    [b, a] = butter(2, cfg.footLow / (fs/2), 'low');
    % channels 4-6 are Euler ANGLES: unwrap (+-180 jumps), differentiate -> angular rate (deg/s), norm
    angDeg = rad2deg(unwrap(deg2rad(D.foot.ang)));
    angDeg(~isfinite(angDeg)) = 0;
    rate = diff(angDeg, 1, 1) * fs;  rate = [rate(1, :); rate];
    g = vecnorm(rate, 2, 2);  g(~isfinite(g)) = 0;
    sig.foot = struct('t', D.foot.t, 'x', filtfilt(b, a, g), 'fs', fs);
    acc = vecnorm(D.foot.acc, 2, 2);  acc(~isfinite(acc)) = 0;      % for the QC plot only
    sig.footAcc = struct('t', D.foot.t, 'x', acc, 'fs', fs);
end
end

function tp = find_peaks_ear(s, t0, t1, cfg)
m = s.t >= t0 - cfg.pad & s.t <= t1 + cfg.pad;
seg = s.x(m);  ts = s.t(m);
tp = zeros(0, 1);
if numel(seg) < 3 * s.fs, return; end
[~, loc] = findpeaks(seg, s.fs, 'MinPeakDistance', cfg.earMinDist, ...
    'MinPeakProminence', cfg.earPromFrac * std(seg));
tp = ts(1) + loc(:);
tp = tp(tp >= t0 & tp <= t1);
end

function md = foot_min_dist(s, t0, t1, cfg)
% Stride period of this element from the autocorrelation of the (spike-clipped) foot signal;
% minimum peak spacing = cfg.footDistFrac * period. Falls back to cfg.footMinDist if there is no
% clear periodicity (e.g. standing, balancing).
md = cfg.footMinDist;
m = s.t >= t0 & s.t <= t1;
x = s.x(m);
if numel(x) < 4 * s.fs, return; end
srt = sort(x);
x = min(x, srt(max(1, round(0.9 * numel(srt)))));     % clip artifact spikes
x = x - mean(x);
maxLag = min(round(2.5 * s.fs), numel(x) - 1);
[ac, lags] = xcorr(x, maxLag, 'coeff');
sel = lags >= round(0.6 * s.fs);
ac = ac(sel);  lg = lags(sel);
if numel(ac) < 3, return; end
[pks, loc] = findpeaks(ac);
if isempty(pks) || max(pks) < 0.2, return; end
first = find(pks >= 0.6 * max(pks), 1);               % first clear peak = stride period (not 2x)
P = lg(loc(first)) / s.fs;
md = max(md, cfg.footDistFrac * P);
end

function tp = find_peaks_foot(s, t0, t1, cfg, minDist)
m = s.t >= t0 - cfg.pad & s.t <= t1 + cfg.pad;
seg = s.x(m);  ts = s.t(m);
tp = zeros(0, 1);
if numel(seg) < 3 * s.fs, return; end
% all candidate peaks first; the threshold is relative to the 75th percentile of their heights, so a
% few artifact spikes (angle derivative) do not push it up
[pks, loc] = findpeaks(seg, s.fs, 'MinPeakDistance', minDist);
if isempty(pks), return; end
srt = sort(pks);
ref = srt(max(1, round(0.75 * numel(srt))));
keep = pks >= max(cfg.footMinPeak, cfg.footPeakFrac * ref);
loc = loc(keep);
tp = ts(1) + loc(:);
tp = tp(tp >= t0 & tp <= t1);
end

function [d, dv] = intervals(tp, rng)
d = nan(numel(tp), 1);
if numel(tp) >= 2
    d(2:end) = diff(tp);
end
d(d < rng(1) | d > rng(2)) = NaN;
dv = d(~isnan(d));
end

function [m, sd, cv] = summ(dv)
m = NaN;  sd = NaN;  cv = NaN;
if isempty(dv), return; end
m = mean(dv);
if numel(dv) >= 3
    sd = std(dv);  cv = 100 * sd / m;
end
end

function T = peakTable(r, src, tp, d)
n = numel(tp);
T = table(repmat(r.lap, n, 1), repmat(r.elem, n, 1), repmat(src, n, 1), tp, d, ...
    'VariableNames', {'lap','elem','source','t','dur'});
end
