function [el, qc, lapIdx] = mek_elements_from_triggers(trig, lapStart, cfg)
% MEK_ELEMENTS_FROM_TRIGGERS  Corrected A/S triggers -> element table + QC per lap.
% This is the ONLY place where elements are derived, and it is used by the GUI (for its QC)
% and by the analysis. So the analysis always sees exactly what the GUI shows.
%
% cfg: .nElem (9), .elemNames (cellstr), .lead, .maxDelay, .minDur
%
% el  : lap, elem, name, t_start, t_stop, dur, n_manual (edited triggers among the 2), lap_ok
%       (name is only filled for laps with status OK)
% qc  : lap, n_triggers, status ("OK"/"REVIEW"), issues
trig = sortrows(trig, 't');
lapIdx = mek_assign_laps(trig.t, trig.kind, lapStart, cfg.lead, cfg.maxDelay);
nL = numel(lapStart);

qcN = zeros(nL,1);  qcStatus = strings(nL,1);  qcIssues = strings(nL,1);
L = zeros(0,1); E = zeros(0,1); T1 = zeros(0,1); T2 = zeros(0,1); NM = zeros(0,1);

for i = 1:nL
    m = lapIdx == i;
    k = trig.kind(m);  t = trig.t(m);  manual = trig.source(m) ~= "original";
    n = numel(k);
    issues = strings(0,1);
    if n ~= 2*cfg.nElem
        issues(end+1,1) = sprintf("%d triggers (expected %d)", n, 2*cfg.nElem);
    end

    want = "A";  tA = NaN;  mA = 0;  e = 0;  nBad = 0;  firstBad = "";
    for j = 1:n
        if k(j) == want
            if want == "A"
                tA = t(j);  mA = manual(j);  want = "S";
            else
                e = e + 1;
                L(end+1,1) = i;  E(end+1,1) = e;  T1(end+1,1) = tA;  T2(end+1,1) = t(j); %#ok<AGROW>
                NM(end+1,1) = mA + manual(j); %#ok<AGROW>
                if t(j) - tA < cfg.minDur
                    issues(end+1,1) = sprintf("element %d very short (%.2f s)", e, t(j) - tA);
                end
                want = "A";
            end
        else
            nBad = nBad + 1;      % trigger that does not fit the A,S,A,S order is ignored here
            if nBad == 1, firstBad = sprintf("expected %s, found %s at %.1f s", want, k(j), t(j)); end
        end
    end
    if nBad > 0
        issues(end+1,1) = sprintf("%d trigger(s) out of A/S order (first: %s)", nBad, firstBad);
    end
    if want == "S"
        issues(end+1,1) = "last A has no S";
    end

    qcN(i) = n;
    if isempty(issues)
        qcStatus(i) = "OK";  qcIssues(i) = "";
    else
        qcStatus(i) = "REVIEW";  qcIssues(i) = strjoin(issues, "; ");
    end
end

qc = table((1:nL)', qcN, qcStatus, qcIssues, 'VariableNames', {'lap','n_triggers','status','issues'});

lapOk = qcStatus == "OK";
lapOk = lapOk(L);
nm = strings(numel(L), 1);
for q = 1:numel(L)
    if lapOk(q) && E(q) <= numel(cfg.elemNames), nm(q) = string(cfg.elemNames{E(q)}); end
end
el = table(L, E, nm, T1, T2, T2 - T1, NM, lapOk, ...
    'VariableNames', {'lap','elem','name','t_start','t_stop','dur','n_manual','lap_ok'});
end
