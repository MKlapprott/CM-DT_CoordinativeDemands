function D = mek_load_motion(xdfFile)
% MEK_LOAD_MOTION  Load one XDF file (needs load_xdf from xdf-Matlab on the path).
% Everything is returned on ONE time axis: seconds since D.T0 (= earliest timestamp of all
% non-empty streams). The trigger correction and the later gait analysis must both use this
% function, so that trigger times and IMU times always match.
%
%   D.T0                 reference time (LSL seconds)
%   D.ear, D.foot        IMU structs (or [] if the stream is missing/empty):
%                        .t    regular 60 Hz time axis (rebuilt from the sensor clock)
%                        .acc  Nx3 free acceleration     (channels 1-3)
%                        .ang  Nx3 orientation, Euler angles in deg (channels 4-6; confirmed by plot,
%                              NOT angular velocity; wraps at +-180)
%                        .retime_resid_max_ms, .time_source
%   D.rawTrig            keyboard triggers, ONLY "pressed" events, as A / S (table:
%                        id, t, kind, source, t_orig, kind_orig)
%   D.lapStart, D.lapStop  PsychoPy lap_start / lap_stop (lapStop aligned to lapStart, NaN = missing)
%   D.missing, D.empty   expected streams that are absent / empty
%   D.warnings           cellstr

EXPECTED  = {'Qualisys','PsychoPy_LSL','PresentationDualSpeaker','CodeCell6_Light', ...
             'Movella DOT M5','Movella DOT M4','Accelerometer SM-S906B','Keyboard'};
NAME_EAR  = 'Movella DOT M5';
NAME_FOOT = 'Movella DOT M4';
IMU_FS    = 60;

D = struct('xdfFile', xdfFile, 'warnings', {{}});

streams = load_xdf(xdfFile);      % cell array; numeric time_series is CHANNELS x SAMPLES
names = cell(size(streams));
nSamp = zeros(size(streams));
for i = 1:numel(streams)
    names{i} = char(streams{i}.info.name);
    nSamp(i) = numel(streams{i}.time_stamps);
end

D.missing = EXPECTED(~ismember(EXPECTED, names));
D.empty = {};
for i = 1:numel(EXPECTED)
    k = find(strcmp(names, EXPECTED{i}), 1);
    if ~isempty(k) && nSamp(k) == 0, D.empty{end+1} = EXPECTED{i}; end %#ok<AGROW>
end

D.T0 = min(cellfun(@(s) double(s.time_stamps(1)), streams(nSamp > 0)));

% ---- IMUs
D.ear  = readImu(pick(streams, names, nSamp, NAME_EAR),  D.T0, IMU_FS);
D.foot = readImu(pick(streams, names, nSamp, NAME_FOOT), D.T0, IMU_FS);
for c = {'ear','foot'}
    imu = D.(c{1});
    if ~isempty(imu) && imu.retime_resid_max_ms > 250
        D.warnings{end+1} = sprintf('%s: LSL timestamps deviate up to %.0f ms from the regular axis (dropped samples?)', ...
                                    c{1}, imu.retime_resid_max_ms); %#ok<AGROW>
    end
end

% ---- keyboard: only "pressed", renamed to A / S
[kt, kl] = readMarkers(pick(streams, names, nSamp, 'Keyboard'), D.T0);
isP  = contains(kl, 'pressed', 'IgnoreCase', true);
t    = kt(isP);
kind = upper(strtrim(regexprep(kl(isP), '\s*pressed\s*$', '', 'ignorecase')));
keep = kind == "A" | kind == "S";
if any(~keep)
    D.warnings{end+1} = sprintf('%d keyboard "pressed" events were neither A nor S and were ignored', sum(~keep));
end
t = t(keep);  kind = kind(keep);
[t, o] = sort(t);  kind = kind(o);
n = numel(t);
D.rawTrig = table(compose("T%04d", (0:n-1)'), t, kind, repmat("original", n, 1), t, kind, ...
    'VariableNames', {'id','t','kind','source','t_orig','kind_orig'});

% ---- PsychoPy laps
[pt, pl] = readMarkers(pick(streams, names, nSamp, 'PsychoPy_LSL'), D.T0);
D.lapStart = sort(pt(pl == "lap_start"));
stops = sort(pt(pl == "lap_stop"));
D.psyStart = D.lapStart;      % raw PsychoPy lists (stage 1 of the trigger correction starts from these)
D.psyStop  = stops;
D.lapStop = nan(size(D.lapStart));
for i = 1:numel(D.lapStart)
    nxt = Inf;
    if i < numel(D.lapStart), nxt = D.lapStart(i+1); end
    c = stops(stops > D.lapStart(i) & stops < nxt);
    if ~isempty(c), D.lapStop(i) = c(1); end
end
end

% -------------------------------------------------------------------------
function s = pick(streams, names, nSamp, wanted)
k = find(strcmp(names, wanted) & nSamp > 0);
if isempty(k), s = []; else, s = streams{k(1)}; end
end

function [t, lbl] = readMarkers(s, T0)
if isempty(s), t = zeros(0,1); lbl = strings(0,1); return; end
t   = double(s.time_stamps(:)) - T0;
lbl = strtrim(string(s.time_series(:)));
end

function imu = readImu(s, T0, fs)
% Movella DOT: 7 channels = free acc x/y/z, Euler angles x/y/z (deg), sensor clock (microseconds, 32 bit)
if isempty(s), imu = []; return; end
x = double(s.time_series);
if size(x,1) < size(x,2), x = x'; end              % -> samples x channels
t = double(s.time_stamps(:)) - T0;

sens = x(:,7);
sens = sens + 2^32 * [0; cumsum(diff(sens) < -2^31)];   % undo wrap-around of the 32-bit counter
ts   = (sens - sens(1)) * 1e-6;
if all(isfinite(ts)) && all(diff(ts) > 0)
    src = 'sensor clock';
else
    ts  = (0:numel(t)-1)' / fs;
    src = 'sample index';
end
p = polyfit(ts, t, 1);                              % jittery LSL stamps -> regular axis
imu.t   = polyval(p, ts);
imu.acc = x(:,1:3);
imu.ang = x(:,4:6);
imu.fs  = 1 / median(diff(imu.t));
imu.time_source = src;
imu.retime_resid_max_ms = 1000 * max(abs(t - imu.t));
end
