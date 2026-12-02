function lapIdx = mek_assign_laps(t, kind, lapStart, lead, maxDelay)
% MEK_ASSIGN_LAPS  Give EVERY trigger exactly one lap number (so nothing is ever invisible
% or uneditable in the GUI).
%
% A lap begins at the first 'A' within [lap_start - lead, lap_start + maxDelay]
% (the experimenter may press A slightly before PsychoPy's lap_start). If there is no such A,
% the lap begins at lap_start. Only A presses can open a lap: an 'S' just before the next
% lap_start (slow last element, timer already running) stays with the previous lap.
% Triggers before the first lap go to lap 1, triggers after the last start go to the last lap.
% lap_stop is NOT used (it is a timer / often missing).
%
% t must be sorted ascending.
t = t(:);  kind = string(kind(:));
nL = numel(lapStart);
lapIdx = zeros(size(t));
if nL == 0 || isempty(t), return; end

b = zeros(nL, 1);
for i = 1:nL
    c = find(kind == "A" & t >= lapStart(i) - lead & t <= lapStart(i) + maxDelay, 1, 'first');
    if isempty(c), b(i) = lapStart(i); else, b(i) = t(c); end
end
b = cummax(b);
for i = 1:nL
    lapIdx(t >= b(i)) = i;
end
lapIdx(lapIdx == 0) = 1;
end
