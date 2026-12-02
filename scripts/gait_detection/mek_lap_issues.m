function issues = mek_lap_issues(lapTrig, raw, cfg)
% MEK_LAP_ISSUES  What is still wrong with the lap triggers? (string column, empty = fine)
% cfg: .expectedLaps .nElem .lead .maxDelay
issues = strings(0, 1);
[ls, lp] = mek_laps_from_triggers(lapTrig);
nS = numel(ls);

if nS ~= cfg.expectedLaps
    issues(end+1, 1) = sprintf("%d lap_starts (expected %d)", nS, cfg.expectedLaps);
end
if nS > 1 && any(diff(ls) < 20)
    issues(end+1, 1) = "two lap_starts less than 20 s apart (double trigger?)";
end
nLoose = sum(lapTrig.kind == "stop") - sum(~isnan(lp));
if nLoose > 0
    issues(end+1, 1) = sprintf("%d lap_stop(s) outside any lap (before the first start, or a 2nd stop within a lap)", nLoose);
end

lapIdx = mek_assign_laps(raw.t, raw.kind, ls, cfg.lead, cfg.maxDelay);
nE2 = 2 * cfg.nElem;
for i = 1:nS
    if isnan(lp(i)), issues(end+1, 1) = sprintf("lap %d: no lap_stop", i); end %#ok<AGROW>
    n = sum(lapIdx == i);
    if n ~= nE2
        if n >= 2*nE2 && mod(n, nE2) == 0
            issues(end+1, 1) = sprintf("lap %d: %d A/S triggers = %d laps merged -> add a lap_start", i, n, n / nE2); %#ok<AGROW>
        else
            issues(end+1, 1) = sprintf("lap %d: %d A/S triggers (expected %d) -> fix later in the A/S editor", i, n, nE2); %#ok<AGROW>
        end
    end
end
end
