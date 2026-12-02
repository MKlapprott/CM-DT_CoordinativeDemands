function [trig, elog] = mek_trigger_gui(D, trig0, elog0, cfg)
% MEK_TRIGGER_GUI  Interactive A/S trigger editor, one lap per view.
%
%   [trig, elog] = mek_trigger_gui(D, trig0, elog0, cfg)
%
%   D      struct from mek_load_motion
%   trig0  trigger table (id, t, kind, source, t_orig, kind_orig); start with D.rawTrig
%   elog0  edit log (table) or []
%   cfg    .nElem .elemNames .lead .maxDelay .minDur  (see mek_elements_from_triggers)
%          .pad (s of context left/right of a lap), .title, .saveFcn = @(trig, elog) ...
%
% The table you SEE is the table that is saved: every edit calls cfg.saveFcn immediately, and
% the function returns the final table when you press "Done" / close the window.
%
% Mouse / keys (also on the buttons):
%   Select (esc)  click near a trigger to select it
%   Add A (a)     click anywhere in the plots to place an A            Add S (s)  same for S
%   Move (m)      select a trigger first, then click where it belongs
%   Delete (d)    delete the selected trigger       A<->S (r)  relabel (wrong key pressed)
%   Undo (u)      undo the last edit (also removes it from the log)
%   Reset lap     restore the raw keyboard triggers of this lap
%   <- ->  lap    n / p   next / previous lap with QC problems
% Note: while the zoom or pan tool of the figure toolbar is active, clicks do not reach the plot.

trig = sortrows(trig0, 't');
if isempty(elog0) || ~istable(elog0), elog = emptyLog(); else, elog = elog0; end
if ~isfield(cfg, 'title'), cfg.title = 'Trigger editor'; end

nL = numel(D.lapStart);
cur = 1;  sel = "";  uiMode = 'select';  undoStack = {};  msgTxt = '';
qc = [];  lapIdx = [];
nextM = 0;
if height(trig) > 0
    mm = trig.id(startsWith(trig.id, "M"));
    if ~isempty(mm), nextM = max(double(extractAfter(mm, "M"))) + 1; end
end

% ---------------------------------------------------------------- figure
fig = figure('Name', cfg.title, 'NumberTitle', 'off', 'Units', 'normalized', ...
    'Position', [0.05 0.07 0.9 0.85], 'CloseRequestFcn', @onClose, 'KeyPressFcn', @onKey);
bottoms = [0.63 0.49 0.35 0.21 0.10];
heights = [0.12 0.12 0.12 0.12 0.08];
ax = gobjects(1, 5);
for a = 1:5
    ax(a) = axes('Parent', fig, 'Position', [0.06 bottoms(a) 0.92 heights(a)], 'NextPlot', 'add', ...
        'Box', 'on', 'ButtonDownFcn', @onClick);
end
linkaxes(ax, 'x');
hTitle = uicontrol(fig, 'Style', 'text', 'Units', 'normalized', 'Position', [0.02 0.78 0.96 0.21], ...
    'HorizontalAlignment', 'left', 'FontSize', 10, 'BackgroundColor', get(fig, 'Color'));

B = {'< Problem',  @(~,~) gotoProblem(-1)
     'Problem >',  @(~,~) gotoProblem(+1)
     '< Lap',      @(~,~) gotoLap(cur - 1)
     'Lap >',      @(~,~) gotoLap(cur + 1)
     'Select',     @(~,~) setMode('select')
     'Add A',      @(~,~) setMode('addA')
     'Add S',      @(~,~) setMode('addS')
     'Move',       @(~,~) setMode('move')
     'Delete',     @(~,~) deleteSel()
     'A <-> S',    @(~,~) relabelSel()
     'Undo',       @(~,~) undo()
     'Reset lap',  @(~,~) resetLap()
     'Done',       @(~,~) onClose()};
for b = 1:size(B, 1)
    uicontrol(fig, 'Style', 'pushbutton', 'Units', 'normalized', 'String', B{b,1}, ...
        'Position', [0.02 + (b-1)*0.0735, 0.015, 0.07, 0.05], 'Callback', B{b,2}, 'KeyPressFcn', @onKey);
end

redraw();
uiwait(fig);

% ================================================================ drawing
    function redraw()
        [~, qc, lapIdx] = mek_elements_from_triggers(trig, D.lapStart, cfg);
        inLap = lapIdx == cur;
        tl    = trig.t(inLap);
        lapS  = D.lapStart(cur);
        [lapStops, lapInferred] = mek_lap_stops(D.lapStart, D.lapStop, trig, cfg);
        lapE  = lapStops(cur);
        lo = min([tl; lapS]) - cfg.pad;
        hi = max([tl; lapE; lapS + 10]) + cfg.pad;

        panels = {D.foot, 'acc', 'foot acc'; D.foot, 'ang', 'foot angles (deg)'; ...
                  D.ear,  'acc', 'ear acc';  D.ear,  'ang', 'ear angles (deg)'};
        for a = 1:4
            cla(ax(a));  set(ax(a), 'YLimMode', 'auto');
            imu = panels{a, 1};
            if ~isempty(imu)
                m = imu.t >= lo & imu.t <= hi;
                plot(ax(a), imu.t(m), imu.(panels{a, 2})(m, :), 'LineWidth', 0.6, 'PickableParts', 'none');
            end
            ylabel(ax(a), panels{a, 3});  grid(ax(a), 'on');
        end
        cla(ax(5));  set(ax(5), 'YLim', [0 1], 'YTick', []);  ylabel(ax(5), 'triggers');
        set(ax, 'XLim', [lo hi]);
        yl = cell(1, 5);
        for a = 1:5
            yl{a} = get(ax(a), 'YLim');  set(ax(a), 'YLimMode', 'manual');
        end

        % lap_start / lap_stop (information only)
        for a = 1:5
            if ~isnan(lapS)
                line([lapS lapS], yl{a}, 'Parent', ax(a), 'Color', [0.2 0.4 0.9], 'LineStyle', '--', 'PickableParts', 'none');
            end
            if ~isnan(lapE)
                sty = '--';  if lapInferred(cur), sty = ':'; end      % dotted = inferred from last S + 1 s
                line([lapE lapE], yl{a}, 'Parent', ax(a), 'Color', [0.2 0.4 0.9], 'LineStyle', sty, 'LineWidth', 1.5, ...
                    'PickableParts', 'none');
            end
        end

        % element shading (pairs A -> S of this lap, in order)
        k = trig.kind(inLap);  t = trig.t(inLap);
        want = "A";  tA = NaN;  e = 0;
        for j = 1:numel(k)
            if k(j) == want
                if want == "A"
                    tA = t(j);  want = "S";
                else
                    e = e + 1;  want = "A";
                    patch([tA t(j) t(j) tA], [0 0 1 1], [0.3 0.5 0.9], 'FaceAlpha', 0.15, 'EdgeColor', 'none', ...
                        'Parent', ax(5), 'PickableParts', 'none');
                    nm = '';
                    if e <= numel(cfg.elemNames), nm = sprintf('%d: %s', e, cfg.elemNames{e}); end
                    text((tA + t(j))/2, 0.2, nm, 'Parent', ax(5), 'HorizontalAlignment', 'center', ...
                        'FontSize', 7, 'Interpreter', 'none', 'PickableParts', 'none');
                end
            end
        end

        % triggers (current lap solid, neighbouring laps grey dotted)
        for q = find(trig.t >= lo & trig.t <= hi)'
            isCur = lapIdx(q) == cur;
            isSel = trig.id(q) == sel;
            if trig.kind(q) == "A", c = [0.1 0.6 0.1]; else, c = [0.8 0.1 0.1]; end
            lsty = '-';
            if ~isCur, c = [0.6 0.6 0.6]; lsty = ':'; end
            for a = 1:5
                line([trig.t(q) trig.t(q)], yl{a}, 'Parent', ax(a), 'Color', c, 'LineStyle', lsty, ...
                    'LineWidth', 0.8 + 2.5*isSel, 'PickableParts', 'none');
            end
            lbl = char(trig.kind(q));
            if trig.source(q) ~= "original", lbl = [lbl '*']; end %#ok<AGROW>
            fw = 'normal';  if isSel, fw = 'bold'; end
            text(trig.t(q), 0.72, lbl, 'Parent', ax(5), 'HorizontalAlignment', 'center', 'FontSize', 11, ...
                'FontWeight', fw, 'Color', c, 'PickableParts', 'none');
        end

        selTxt = '';
        i = find(trig.id == sel, 1);
        if ~isempty(i)
            selTxt = sprintf(' | selected: %s at %.3f s (%s)', trig.kind(i), trig.t(i), trig.source(i));
        end
        stopTxt = '';
        if lapInferred(cur), stopTxt = ' | lap_stop inferred (dotted)'; end
        if isnan(lapE), stopTxt = ' | no lap_stop'; end
        l1 = sprintf('%s | lap %d/%d | QC: %s | mode: %s%s%s | laps to review: %d', ...
            cfg.title, cur, nL, qc.status(cur), uiMode, selTxt, stopTxt, sum(qc.status ~= "OK"));
        l3 = ['click = select / place | Move: select a trigger, then click the new time | ' ...
              'keys: <- -> lap, n/p problem, a/s add A/S, m move, d delete, r relabel, u undo, esc select | * = edited'];
        set(hTitle, 'String', {char(l1); char(qc.issues(cur)); l3; msgTxt});
        drawnow limitrate;
    end

% ================================================================ editing
    function onClick(src, ~)
        cp = get(src, 'CurrentPoint');  t = cp(1, 1);
        switch uiMode
            case 'addA', addTrigger(t, "A");
            case 'addS', addTrigger(t, "S");
            case 'move'
                if sel == ""
                    selectNearest(t);  say('Selected. Now click the new time.');
                else
                    moveSel(t);
                end
            otherwise,   selectNearest(t);
        end
    end

    function selectNearest(t)
        xl = get(ax(5), 'XLim');
        vis = find(trig.t >= xl(1) & trig.t <= xl(2));
        if isempty(vis), return; end
        [~, j] = min(abs(trig.t(vis) - t));
        sel = trig.id(vis(j));
        redraw();
    end

    function addTrigger(t, kind)
        pushUndo();
        id = sprintf('M%04d', nextM);  nextM = nextM + 1;
        row = table(string(id), t, string(kind), "added", NaN, "", 'VariableNames', trig.Properties.VariableNames);
        trig = sortrows([trig; row], 't');
        writeLog('add', id, NaN, t, "", kind);
        sel = string(id);
        afterEdit();
    end

    function deleteSel()
        i = find(trig.id == sel, 1);
        if isempty(i), say('Select a trigger first.'); return; end
        pushUndo();
        writeLog('delete', sel, trig.t(i), NaN, trig.kind(i), "");
        trig(i, :) = [];
        sel = "";
        afterEdit();
    end

    function moveSel(t)
        i = find(trig.id == sel, 1);
        if isempty(i), say('Select a trigger first.'); return; end
        pushUndo();
        writeLog('move', sel, trig.t(i), t, trig.kind(i), trig.kind(i));
        trig.t(i) = t;
        if trig.source(i) == "original", trig.source(i) = "moved"; end
        trig = sortrows(trig, 't');
        afterEdit();
    end

    function relabelSel()
        i = find(trig.id == sel, 1);
        if isempty(i), say('Select a trigger first.'); return; end
        pushUndo();
        old = trig.kind(i);
        if old == "A", new = "S"; else, new = "A"; end
        writeLog('relabel', sel, trig.t(i), trig.t(i), old, new);
        trig.kind(i) = new;
        if trig.source(i) == "original", trig.source(i) = "relabelled"; end
        afterEdit();
    end

    function resetLap()
        pushUndo();
        rawLap  = mek_assign_laps(D.rawTrig.t, D.rawTrig.kind, D.lapStart, cfg.lead, cfg.maxDelay);
        restore = D.rawTrig(rawLap == cur, :);
        keep    = lapIdx ~= cur & ~ismember(trig.id, restore.id);
        writeLog('reset_lap', "", NaN, NaN, "", "");
        trig = sortrows([trig(keep, :); restore], 't');
        sel = "";
        afterEdit();
    end

    function undo()
        if isempty(undoStack), say('Nothing to undo.'); return; end
        h = undoStack{end};  undoStack(end) = [];
        trig = h{1};  elog = h{2};  sel = "";
        afterEdit();
    end

    function pushUndo()
        undoStack{end+1} = {trig, elog};
        if numel(undoStack) > 200, undoStack(1) = []; end
    end

    function writeLog(action, id, oldT, newT, oldK, newK)
        elog = [elog; table(string(action), string(id), oldT, newT, string(oldK), string(newK), cur, ...
            'VariableNames', {'action','id','old_t','new_t','old_kind','new_kind','lap'})];
    end

    function afterEdit()
        msgTxt = '';  uiMode = 'select';
        cfg.saveFcn(trig, elog);          % what you see is what is on disk
        redraw();
    end

% ================================================================ navigation
    function gotoLap(n)
        cur = min(max(n, 1), nL);  sel = "";  msgTxt = '';  redraw();
    end

    function gotoProblem(dir)
        bad = find(qc.status ~= "OK");
        if isempty(bad), say('No laps to review.'); return; end
        if dir > 0
            nx = bad(bad > cur);  if isempty(nx), nx = bad(1); end;  nx = nx(1);
        else
            pv = bad(bad < cur);  if isempty(pv), nx = bad(end); else, nx = pv(end); end
        end
        gotoLap(nx);
    end

    function setMode(m)
        uiMode = m;  msgTxt = '';  redraw();
    end

    function say(txt)
        msgTxt = txt;  redraw();
    end

    function onKey(~, e)
        switch e.Key
            case 'rightarrow', gotoLap(cur + 1);
            case 'leftarrow',  gotoLap(cur - 1);
            case 'n', gotoProblem(+1);
            case 'p', gotoProblem(-1);
            case 'a', setMode('addA');
            case 's', setMode('addS');
            case 'm', setMode('move');
            case {'d', 'delete', 'backspace'}, deleteSel();
            case 'r', relabelSel();
            case 'u', undo();
            case 'escape', setMode('select');
        end
    end

    function onClose(~, ~)
        cfg.saveFcn(trig, elog);
        delete(fig);
    end
end

% ---------------------------------------------------------------------------
function t = emptyLog()
t = table(strings(0,1), strings(0,1), zeros(0,1), zeros(0,1), strings(0,1), strings(0,1), zeros(0,1), ...
    'VariableNames', {'action','id','old_t','new_t','old_kind','new_kind','lap'});
end
