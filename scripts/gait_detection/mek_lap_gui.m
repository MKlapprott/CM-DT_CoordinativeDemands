function [lapTrig, elog] = mek_lap_gui(D, lapTrig0, elog0, cfg)
% MEK_LAP_GUI  Stage 1: sort out the lap_start / lap_stop triggers over the WHOLE recording,
% before any A/S trigger is touched.
%
%   [lapTrig, elog] = mek_lap_gui(D, lapTrig0, elog0, cfg)
%
% Top: foot acceleration norm. Bottom: raw keyboard A (green) / S (red) ticks and the lap triggers
% (blue solid = lap_start, orange dashed = lap_stop; dotted = inferred, * = edited/added).
% The title lists what is still wrong (see mek_lap_issues). A/S triggers are NOT edited here.
%
% Buttons / keys:  < View, View > (arrows)   Whole (w)   Select (esc)
%   Add start (b)   Add stop (e)   Move (m: select first, then click the new time)
%   Delete (d)   Undo (u)   Re-propose (resets to the automatic proposal)   Done
% Every edit is saved immediately through cfg.saveFcn(lapTrig, elog).
% cfg: .expectedLaps .nElem .lead .maxDelay .stopMinGap .stopOffset .title .saveFcn

lapTrig = sortrows(lapTrig0, 't');
if isempty(elog0) || ~istable(elog0), elog = emptyLog(); else, elog = elog0; end
if ~isfield(cfg, 'title'), cfg.title = 'Lap editor'; end
raw  = D.rawTrig;
tEnd = D.foot.t(end);
wlen = 300;  whole = false;  viewLo = 0;
if height(lapTrig) > 0, viewLo = max(0, min(lapTrig.t) - 20); end
sel = "";  uiMode = 'select';  undoStack = {};  msgTxt = '';  nextM = 0;
mm = lapTrig.id(startsWith(lapTrig.id, "M"));
if ~isempty(mm), nextM = max(double(extractAfter(mm, "M"))) + 1; end

fig = figure('Name', cfg.title, 'NumberTitle', 'off', 'Units', 'normalized', ...
    'Position', [0.05 0.1 0.9 0.8], 'CloseRequestFcn', @onClose, 'KeyPressFcn', @onKey);
ax(1) = axes('Parent', fig, 'Position', [0.06 0.40 0.92 0.36], 'NextPlot', 'add', 'Box', 'on', 'ButtonDownFcn', @onClick);
ax(2) = axes('Parent', fig, 'Position', [0.06 0.10 0.92 0.26], 'NextPlot', 'add', 'Box', 'on', 'ButtonDownFcn', @onClick);
linkaxes(ax, 'x');
hTitle = uicontrol(fig, 'Style', 'text', 'Units', 'normalized', 'Position', [0.02 0.78 0.96 0.21], ...
    'HorizontalAlignment', 'left', 'FontSize', 10, 'BackgroundColor', get(fig, 'Color'));
B = {'< View',      @(~,~) navView(-1)
     'View >',      @(~,~) navView(+1)
     'Whole',       @(~,~) toggleWhole()
     'Select',      @(~,~) setMode('select')
     'Add start',   @(~,~) setMode('addStart')
     'Add stop',    @(~,~) setMode('addStop')
     'Move',        @(~,~) setMode('move')
     'Delete',      @(~,~) deleteSel()
     'Undo',        @(~,~) undo()
     'Re-propose',  @(~,~) repropose()
     'Done',        @(~,~) onClose()};
for b = 1:size(B, 1)
    uicontrol(fig, 'Style', 'pushbutton', 'Units', 'normalized', 'String', B{b,1}, ...
        'Position', [0.02 + (b-1)*0.086, 0.015, 0.08, 0.05], 'Callback', B{b,2}, 'KeyPressFcn', @onKey);
end
redraw();
uiwait(fig);

% ================================================================ drawing
    function redraw()
        if whole, lo = 0; hi = tEnd; else, lo = viewLo; hi = viewLo + wlen; end
        idx = find(D.foot.t >= lo & D.foot.t <= hi);
        idx = idx(1:max(1, ceil(numel(idx) / 20000)):end);
        cla(ax(1));  set(ax(1), 'YLimMode', 'auto');
        plot(ax(1), D.foot.t(idx), vecnorm(D.foot.acc(idx, :), 2, 2), 'LineWidth', 0.5, 'PickableParts', 'none');
        ylabel(ax(1), 'foot |acc|');  grid(ax(1), 'on');
        cla(ax(2));  set(ax(2), 'YLim', [0 1], 'YTick', []);  ylabel(ax(2), 'A/S + laps');
        set(ax, 'XLim', [lo hi]);
        yl = {get(ax(1), 'YLim'), [0 1]};
        set(ax(1), 'YLimMode', 'manual');

        v = raw.t >= lo & raw.t <= hi;
        plot(ax(2), raw.t(v & raw.kind == "A"), 0.30*ones(sum(v & raw.kind == "A"), 1), '|', ...
            'Color', [0.1 0.6 0.1], 'MarkerSize', 12, 'PickableParts', 'none');
        plot(ax(2), raw.t(v & raw.kind == "S"), 0.30*ones(sum(v & raw.kind == "S"), 1), '|', ...
            'Color', [0.8 0.1 0.1], 'MarkerSize', 12, 'PickableParts', 'none');

        sn = cumsum(lapTrig.kind == "start");
        for q = find(lapTrig.t >= lo & lapTrig.t <= hi)'
            isSel = lapTrig.id(q) == sel;
            if lapTrig.kind(q) == "start"
                c = [0.1 0.3 0.9];  sty = '-';   lbl = sprintf('start %d', sn(q));
            else
                c = [0.9 0.4 0.1];  sty = '--';  lbl = sprintf('stop %d', sn(q));
            end
            if lapTrig.source(q) == "inferred", sty = ':'; end
            if lapTrig.source(q) ~= "psychopy", lbl = [lbl '*']; end %#ok<AGROW>
            for a = 1:2
                line([lapTrig.t(q) lapTrig.t(q)], yl{a}, 'Parent', ax(a), 'Color', c, 'LineStyle', sty, ...
                    'LineWidth', 1 + 2.5*isSel, 'PickableParts', 'none');
            end
            text(lapTrig.t(q), 0.85, lbl, 'Parent', ax(2), 'Color', c, 'FontSize', 9, 'FontWeight', 'bold', ...
                'HorizontalAlignment', 'center', 'PickableParts', 'none');
        end

        issues = mek_lap_issues(lapTrig, raw, cfg);
        nS = sum(lapTrig.kind == "start");  nP = sum(lapTrig.kind == "stop");
        selTxt = '';
        i = find(lapTrig.id == sel, 1);
        if ~isempty(i)
            selTxt = sprintf(' | selected: %s at %.2f s (%s)', lapTrig.kind(i), lapTrig.t(i), lapTrig.source(i));
        end
        l1 = sprintf('%s | %d lap_start / %d lap_stop (expected %d laps) | mode: %s%s | %d issue(s)', ...
            cfg.title, nS, nP, cfg.expectedLaps, uiMode, selTxt, numel(issues));
        shown = issues(1:min(numel(issues), 5));
        l2 = char(strjoin(shown, ' || '));
        if numel(issues) > 5, l2 = [l2 sprintf(' || ... +%d more', numel(issues) - 5)]; end
        if isempty(issues), l2 = 'No issues. Press Done.'; end
        l3 = 'keys: <- -> view, w whole, b add start, e add stop, m move (select first), d delete, u undo, esc select | * = edited/inferred, dotted = inferred';
        set(hTitle, 'String', {l1; l2; l3; msgTxt});
        drawnow limitrate;
    end

% ================================================================ editing
    function onClick(src, ~)
        cp = get(src, 'CurrentPoint');  t = cp(1, 1);
        switch uiMode
            case 'addStart', addLap(t, "start");
            case 'addStop',  addLap(t, "stop");
            case 'move'
                if sel == ""
                    selectNearest(t);  say('Selected. Now click the new time.');
                else
                    moveSel(t);
                end
            otherwise, selectNearest(t);
        end
    end

    function selectNearest(t)
        xl = get(ax(2), 'XLim');
        vis = find(lapTrig.t >= xl(1) & lapTrig.t <= xl(2));
        if isempty(vis), return; end
        [~, j] = min(abs(lapTrig.t(vis) - t));
        sel = lapTrig.id(vis(j));
        redraw();
    end

    function addLap(t, kind)
        pushUndo();
        id = sprintf('M%04d', nextM);  nextM = nextM + 1;
        row = table(string(id), t, kind, "added", NaN, 'VariableNames', lapTrig.Properties.VariableNames);
        lapTrig = sortrows([lapTrig; row], 't');
        writeLog('add', id, NaN, t, kind);
        sel = string(id);
        afterEdit();
    end

    function deleteSel()
        i = find(lapTrig.id == sel, 1);
        if isempty(i), say('Select a trigger first.'); return; end
        pushUndo();
        writeLog('delete', sel, lapTrig.t(i), NaN, lapTrig.kind(i));
        lapTrig(i, :) = [];  sel = "";
        afterEdit();
    end

    function moveSel(t)
        i = find(lapTrig.id == sel, 1);
        if isempty(i), say('Select a trigger first.'); return; end
        pushUndo();
        writeLog('move', sel, lapTrig.t(i), t, lapTrig.kind(i));
        lapTrig.t(i) = t;
        if lapTrig.source(i) == "psychopy", lapTrig.source(i) = "moved"; end
        lapTrig = sortrows(lapTrig, 't');
        afterEdit();
    end

    function repropose()
        pushUndo();
        lapTrig = mek_propose_laps(D, cfg);
        writeLog('repropose', "", NaN, NaN, "");
        sel = "";  nextM = 0;
        afterEdit();
    end

    function undo()
        if isempty(undoStack), say('Nothing to undo.'); return; end
        h = undoStack{end};  undoStack(end) = [];
        lapTrig = h{1};  elog = h{2};  sel = "";
        afterEdit();
    end

    function pushUndo()
        undoStack{end+1} = {lapTrig, elog};
    end

    function writeLog(action, id, oldT, newT, kind)
        elog = [elog; table(string(action), string(id), oldT, newT, string(kind), ...
            'VariableNames', {'action','id','old_t','new_t','kind'})];
    end

    function afterEdit()
        msgTxt = '';  uiMode = 'select';
        cfg.saveFcn(lapTrig, elog);
        redraw();
    end

% ================================================================ navigation
    function navView(dir)
        whole = false;
        viewLo = min(max(viewLo + dir * wlen / 2, 0), max(tEnd - wlen, 0));
        redraw();
    end

    function toggleWhole()
        whole = ~whole;  redraw();
    end

    function setMode(m)
        uiMode = m;  msgTxt = '';  redraw();
    end

    function say(txt)
        msgTxt = txt;  redraw();
    end

    function onKey(~, e)
        switch e.Key
            case 'rightarrow', navView(+1);
            case 'leftarrow',  navView(-1);
            case 'w', toggleWhole();
            case 'b', setMode('addStart');
            case 'e', setMode('addStop');
            case 'm', setMode('move');
            case {'d', 'delete', 'backspace'}, deleteSel();
            case 'u', undo();
            case 'escape', setMode('select');
        end
    end

    function onClose(~, ~)
        cfg.saveFcn(lapTrig, elog);
        delete(fig);
    end
end

function t = emptyLog()
t = table(strings(0,1), strings(0,1), zeros(0,1), zeros(0,1), strings(0,1), ...
    'VariableNames', {'action','id','old_t','new_t','kind'});
end
