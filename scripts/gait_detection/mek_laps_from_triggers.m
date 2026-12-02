function [lapStart, lapStop] = mek_laps_from_triggers(lapTrig)
% MEK_LAPS_FROM_TRIGGERS  Lap trigger table (id, t, kind = "start"/"stop", source, t_orig)
% -> lapStart (sorted) and lapStop aligned to it (first stop between this start and the next
% start, NaN if none).
lt = sortrows(lapTrig, 't');
lapStart = lt.t(lt.kind == "start");
lapStop  = nan(size(lapStart));
tStop = lt.t(lt.kind == "stop");
for i = 1:numel(lapStart)
    nxt = Inf;
    if i < numel(lapStart), nxt = lapStart(i+1); end
    c = tStop(tStop > lapStart(i) & tStop < nxt);
    if ~isempty(c), lapStop(i) = c(1); end
end
end
