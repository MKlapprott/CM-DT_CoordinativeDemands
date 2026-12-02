% mek_01_correct_triggers.m
% TWO-STAGE trigger correction. Run the whole script once with STAGE = 1 (lap_start / lap_stop for
% everybody), then once with STAGE = 2 (A/S triggers for everybody).
%
%   STAGE 1  lap editor (mek_lap_gui): sorts out the lap triggers over the whole recording.
%            Output PATHOUT/<id>_laps.mat   (lapTrig = final lap triggers, log, lapStart, lapStop)
%   STAGE 2  A/S editor (mek_trigger_gui): one lap per view, laps are FIXED (read from the stage-1
%            file; nothing is inferred any more). Output PATHOUT/<id>_triggers.mat:
%              corrected   the A/S table exactly as left in the GUI
%              elements    lap/element table derived from `corrected` (the gait analysis uses this)
%              lap_qc, log, raw, lapStart, lapStop, T0, cfg
%            plus <id>_elements.csv and <id>_triggers_corrected.csv
% The XDF file is never modified. Re-running resumes from the saved state (RESTART = true starts over
% for the chosen stage).
%
% Needs in the workspace (as in your own loop): PATHIN, sub_names, subs_info (column 3 = group), n_subs.
% Needs on the path: load_xdf (xdf-Matlab) and the mek_*.m files.

%% Settings
STAGE   = 1;             % 1 = lap_start / lap_stop, 2 = A/S triggers
PATHOUT = 'MAINPATH\derivatives\triggers_matlab\';
ONLY    = {};            % e.g. {'sub-023','sub-024'}; empty = everybody except group 1
RESTART = false;         % true = ignore saved work of this stage and start from the proposal / raw triggers

cfg.expectedLaps = 15;
cfg.nElem     = 9;
cfg.elemNames = {'outdoor_walking','balancing','indoor_walking_1','gait_adaptation','indoor_walking_2', ...
                 'coordination_ladder','hand_eye_coordination','slalom','indoor_walking_3'};
cfg.lead      = 3;       % s: an A up to this long BEFORE lap_start still opens that lap
cfg.maxDelay  = 15;      % s: the first A of a lap is searched up to this long AFTER lap_start
cfg.stopMinGap = 10;     % s: missing lap_stop -> last S that is >= this long before the next lap_start
cfg.stopOffset = 1;      % s: inferred lap_stop = last S + this
cfg.minDur    = 1;       % s: shorter elements are flagged
cfg.pad       = 3;       % s of context shown left/right of a lap in the A/S editor

if ~exist(PATHOUT, 'dir'), mkdir(PATHOUT); end
summaryFile = fullfile(PATHOUT, sprintf('participant_processing_summary_stage%d.csv', STAGE));
rows = {};

%% Loop
for sub = 1:n_subs
    cond = subs_info{sub, 3};
    if cond == 1, continue; end                       % sitting group: no motion data
    id = sub_names{sub};
    if ~isempty(ONLY) && ~ismember(id, ONLY), continue; end

    info = process_participant(id, cond, PATHIN, PATHOUT, cfg, RESTART, STAGE);
    rows{end+1} = info; %#ok<SAGROW>
    writetable(struct2table([rows{:}], 'AsArray', true), summaryFile);  % saved after EVERY participant
end
disp(struct2table([rows{:}], 'AsArray', true));

% ========================================================================
function info = process_participant(id, cond, PATHIN, PATHOUT, cfg, RESTART, STAGE)
info = struct('subject', id, 'condition', cond, 'stage', STAGE, 'xdf_file', '', 'status', 'not_processed', ...
    'note', '', 'n_laps', NaN, 'n_issues', NaN, 'n_added', 0, 'n_moved', 0, 'n_deleted', 0, ...
    'n_relabelled', 0, 'n_resets', 0);
try
    lst = dir(fullfile(PATHIN, id, 'motion', '*.xdf'));
    if isempty(lst), info.status = 'skipped'; info.note = 'no XDF file'; return; end
    [~, o] = sort({lst.name});  lst = lst(o);
    pick = 1;
    if numel(lst) >= 2
        pick = 2;                                      % same rule as the Python script: second file if there are two+
        fprintf('%s: %d XDF files, using the second: %s\n', id, numel(lst), lst(2).name);
    end
    xdfFile = fullfile(lst(pick).folder, lst(pick).name);
    info.xdf_file = lst(pick).name;
    fprintf('\n=== %s (group %d) stage %d ===\n', id, cond, STAGE);

    D = mek_load_motion(xdfFile);
    bad = intersect({'PsychoPy_LSL','Keyboard','Movella DOT M4'}, [D.missing D.empty]);
    if ~isempty(bad), info.status = 'skipped'; info.note = ['missing/empty: ' strjoin(bad, '; ')]; return; end
    for w = D.warnings, fprintf('  WARNING: %s\n', w{1}); end

    lapFile = fullfile(PATHOUT, [id '_laps.mat']);
    matFile = fullfile(PATHOUT, [id '_triggers.mat']);

    if STAGE == 1
        % ------------------------------------------------ stage 1: lap triggers
        if exist(lapFile, 'file') && ~RESTART
            S = load(lapFile, 'lapTrig', 'log');
            lapTrig = S.lapTrig;  elog = S.log;
            fprintf('  resuming saved lap triggers (%d edits so far)\n', height(elog));
        else
            lapTrig = mek_propose_laps(D, cfg);  elog = [];
        end
        guiCfg = cfg;  guiCfg.title = [id ' - lap triggers'];
        guiCfg.saveFcn = @(t, l) save_laps(lapFile, t, l, D, id, cond, xdfFile);
        [lapTrig, elog] = mek_lap_gui(D, lapTrig, elog, guiCfg);
        save_laps(lapFile, lapTrig, elog, D, id, cond, xdfFile);
        issues = mek_lap_issues(lapTrig, D.rawTrig, cfg);
        [ls, ~] = mek_laps_from_triggers(lapTrig);
        info.n_laps = numel(ls);  info.n_issues = numel(issues);
        info = count_edits(info, elog);
        if ~isempty(issues)
            info.note = char(strjoin(issues(1:min(3, end)), ' | '));
            fprintf('  %d issue(s) left, e.g. %s\n', numel(issues), info.note);
        end
        info.status = 'processed';
    else
        % ------------------------------------------------ stage 2: A/S triggers
        if ~exist(lapFile, 'file')
            info.status = 'skipped';  info.note = 'run stage 1 first (no laps file)';  return;
        end
        L = load(lapFile, 'lapTrig');
        [D.lapStart, D.lapStop] = mek_laps_from_triggers(L.lapTrig);   % laps are final from here on
        cfg.inferStops = false;

        if exist(matFile, 'file') && ~RESTART
            S = load(matFile, 'corrected', 'log');
            trig = S.corrected;  elog = S.log;
            fprintf('  resuming saved A/S corrections (%d edits so far)\n', height(elog));
        else
            trig = D.rawTrig;  elog = [];
        end
        guiCfg = cfg;  guiCfg.title = id;
        guiCfg.saveFcn = @(t, l) save_state(matFile, t, l, D, id, cond, xdfFile, cfg);
        [trig, elog] = mek_trigger_gui(D, trig, elog, guiCfg);

        save_state(matFile, trig, elog, D, id, cond, xdfFile, cfg);
        chk = load(matFile, 'corrected');              % verify: file == final GUI state
        if ~(isequal(chk.corrected.id, trig.id) && isequal(chk.corrected.t, trig.t) && isequal(chk.corrected.kind, trig.kind))
            error('saved triggers differ from the final GUI state');
        end
        [el, qc] = mek_elements_from_triggers(trig, D.lapStart, cfg);
        writetable(el,   fullfile(PATHOUT, [id '_elements.csv']));
        writetable(trig, fullfile(PATHOUT, [id '_triggers_corrected.csv']));
        info.n_laps = height(qc);  info.n_issues = sum(qc.status ~= "OK");
        info = count_edits(info, elog);
        info.status = 'processed';
        if info.n_issues > 0
            info.note = sprintf('%d lap(s) still flagged REVIEW', info.n_issues);
            fprintf('  %s\n', info.note);
        end
    end
catch err
    info.status = 'FAILED';  info.note = err.message;
    fprintf(2, '%s FAILED: %s\n', id, err.message);
end
end

function info = count_edits(info, elog)
if isempty(elog), return; end
a = elog.action;
info.n_added = sum(a == "add");  info.n_moved = sum(a == "move");  info.n_deleted = sum(a == "delete");
info.n_relabelled = sum(a == "relabel");  info.n_resets = sum(a == "reset_lap" | a == "repropose");
end

function save_laps(lapFile, lapTrig, elog, D, id, cond, xdfFile)
[lapStart, lapStop] = mek_laps_from_triggers(lapTrig);
S = struct('subject', id, 'condition', cond, 'xdf_file', xdfFile, 'T0', D.T0, 'lapTrig', lapTrig, 'log', elog, ...
    'lapStart', lapStart, 'lapStop', lapStop, 'psyStart', D.psyStart, 'psyStop', D.psyStop, ...
    'saved_at', char(datetime('now')));
save(lapFile, '-struct', 'S');
end

function save_state(matFile, trig, elog, D, id, cond, xdfFile, cfg)
[el, qc] = mek_elements_from_triggers(trig, D.lapStart, cfg);
S = struct('subject', id, 'condition', cond, 'xdf_file', xdfFile, 'T0', D.T0, ...
    'corrected', trig, 'log', elog, 'raw', D.rawTrig, 'lapStart', D.lapStart, 'lapStop', D.lapStop, ...
    'elements', el, 'lap_qc', qc, 'cfg', cfg, 'saved_at', char(datetime('now')));
save(matFile, '-struct', 'S');
end
