function lapTrig = mek_propose_laps(D, cfg)
% MEK_PROPOSE_LAPS  First guess for the lap triggers (stage 1), to be checked in mek_lap_gui.
% Works on the RAW A/S triggers; nothing is final until you confirm it in the GUI.
%
%   1. start from the PsychoPy lap_start / lap_stop           (source "psychopy")
%   2. laps merged into one window: if a lap window holds exactly k*18 A/S triggers (k >= 2),
%      a lap_start is inserted before the first A of every further block of 18
%      = first A - median(first A - lap_start of the normal laps)    (source "inferred")
%   3. lap without lap_stop: lap_stop = last S + cfg.stopOffset (see mek_lap_stops) (source "inferred")
%
% cfg: .nElem .lead .maxDelay .stopMinGap .stopOffset
raw  = D.rawTrig;
nE2  = 2 * cfg.nElem;
nSt  = numel(D.psyStart);  nSp = numel(D.psyStop);
lapTrig = lapTable([D.psyStart(:); D.psyStop(:)], [repmat("start", nSt, 1); repmat("stop", nSp, 1)], ...
                   repmat("psychopy", nSt + nSp, 1));

% ---- 2. merged laps
[ls, ~] = mek_laps_from_triggers(lapTrig);
lapIdx = mek_assign_laps(raw.t, raw.kind, ls, cfg.lead, cfg.maxDelay);
offs = [];
for i = 1:numel(ls)
    tt = raw.t(lapIdx == i);
    if numel(tt) == nE2, offs(end+1) = tt(1) - ls(i); end %#ok<AGROW>
end
medOff = 2;
if ~isempty(offs), medOff = median(offs); end
newT = zeros(0, 1);
for i = 1:numel(ls)
    m = find(lapIdx == i);
    if numel(m) >= 2*nE2 && mod(numel(m), nE2) == 0
        for j = 1:(numel(m) / nE2 - 1)
            q = m(nE2*j + 1);
            if q > 1 && raw.kind(q) == "A"
                newT(end+1, 1) = max(raw.t(q) - medOff, (raw.t(q-1) + raw.t(q)) / 2); %#ok<AGROW>
            end
        end
    end
end
if ~isempty(newT)
    lapTrig = lapTable([lapTrig.t; newT], [lapTrig.kind; repmat("start", numel(newT), 1)], ...
                       [lapTrig.source; repmat("inferred", numel(newT), 1)]);
end

% ---- 3. missing lap_stop
[ls, lp] = mek_laps_from_triggers(lapTrig);
[lp2, inferred] = mek_lap_stops(ls, lp, raw, cfg);
if any(inferred)
    nI = sum(inferred);
    lapTrig = lapTable([lapTrig.t; lp2(inferred)], [lapTrig.kind; repmat("stop", nI, 1)], ...
                       [lapTrig.source; repmat("inferred", nI, 1)]);
end
end

function T = lapTable(t, kind, source)
[t, o] = sort(t);  kind = kind(o);  source = source(o);
n = numel(t);
tOrig = t;  tOrig(source ~= "psychopy") = NaN;
T = table(compose("L%04d", (0:n-1)'), t, kind, source, tOrig, 'VariableNames', {'id','t','kind','source','t_orig'});
end
