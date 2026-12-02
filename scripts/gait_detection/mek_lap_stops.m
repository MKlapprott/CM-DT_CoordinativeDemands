function [lapStop, inferred] = mek_lap_stops(lapStart, lapStopPsy, trig, cfg)
% MEK_LAP_STOPS  lap_stop per lap: the PsychoPy lap_stop if it exists, otherwise inferred
% from the (corrected) triggers as  last S + cfg.stopOffset  (default 1 s).
%
% "Last S" of a lap = the latest S after lap_start that lies at least cfg.stopMinGap seconds
% (default 10) before the NEXT lap_start. For the last lap there is no next lap_start, so the
% latest S after its lap_start is used.
% Because it works on the corrected triggers, the inferred lap_stop follows every edit in the GUI.
%
% inferred(i) = true marks laps whose lap_stop was reconstructed.
minGap = 10;  offset = 1;
if isfield(cfg, 'stopMinGap'), minGap = cfg.stopMinGap; end
if isfield(cfg, 'stopOffset'), offset = cfg.stopOffset; end

lapStop  = lapStopPsy(:);
inferred = false(size(lapStop));
if isfield(cfg, 'inferStops') && ~cfg.inferStops, return; end   % stage 2: laps are final, nothing is inferred
tS = trig.t(trig.kind == "S");
for i = find(isnan(lapStop))'
    nxt = Inf;
    if i < numel(lapStart), nxt = lapStart(i+1); end
    c = tS(tS > lapStart(i) & tS <= nxt - minGap);
    if ~isempty(c)
        lapStop(i)  = max(c) + offset;
        inferred(i) = true;
    end
end
end
