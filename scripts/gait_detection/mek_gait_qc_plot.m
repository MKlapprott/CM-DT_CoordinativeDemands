function mek_gait_qc_plot(sig, el, pk, outBase, id)
% MEK_GAIT_QC_PLOT  Two PNGs per participant to LOOK at the step detection:
%   <outBase>_whole.png  whole recording
%   <outBase>_lap.png    zoom on the 3rd valid lap (or the last one if fewer)
% Panels (only those with a signal): ear acc (steps, if cfg.useEar), foot angular rate norm with the
% detected strides, foot acceleration norm (same stride markers, for comparison).
% Shaded blocks = elements (number printed on top); only laps with lap_ok are shaded.
panels = {};   % {signal, peak source, title}
if ~isempty(sig.ear),     panels(end+1, :) = {sig.ear,     'ear',  'ear: steps (band-passed acc)'}; end
if ~isempty(sig.foot),    panels(end+1, :) = {sig.foot,    'foot', 'foot: strides (angular rate norm, deg/s)'}; end
if ~isempty(sig.footAcc), panels(end+1, :) = {sig.footAcc, 'foot', 'foot: free acceleration norm (strides from the rate signal)'}; end
tmax = 0;
for a = 1:size(panels, 1), tmax = max(tmax, panels{a, 1}.t(end)); end
ranges = {[0 tmax], 'whole'};
laps = unique(el.lap(el.lap_ok));
if ~isempty(laps)
    lz = laps(min(3, numel(laps)));
    mz = el.lap == lz & el.lap_ok;
    ranges(end+1, :) = {[min(el.t_start(mz)) - 3, max(el.t_stop(mz)) + 3], 'lap'};
end
nP = size(panels, 1);
for k = 1:size(ranges, 1)
    rg = ranges{k, 1};
    fig = figure('Visible', 'off', 'Position', [50 50 1600 300 * nP + 100]);
    for a = 1:nP
        ax = subplot(nP, 1, a);  hold(ax, 'on');
        s = panels{a, 1};
        idx = find(s.t >= rg(1) & s.t <= rg(2));
        idx = idx(1:max(1, ceil(numel(idx) / 30000)):end);
        plot(ax, s.t(idx), s.x(idx), 'k', 'LineWidth', 0.5);
        yl = ylim(ax);
        for q = find(el.lap_ok & el.t_stop >= rg(1) & el.t_start <= rg(2))'
            c = [0.2 0.5 0.9];  if mod(el.elem(q), 2) == 0, c = [0.9 0.6 0.1]; end
            patch(ax, [el.t_start(q) el.t_stop(q) el.t_stop(q) el.t_start(q)], ...
                [yl(1) yl(1) yl(2) yl(2)], c, 'FaceAlpha', 0.15, 'EdgeColor', 'none');
            text(ax, (el.t_start(q) + el.t_stop(q)) / 2, yl(2), num2str(el.elem(q)), ...
                'VerticalAlignment', 'top', 'HorizontalAlignment', 'center', 'FontSize', 8);
        end
        v = pk.source == panels{a, 2} & pk.t >= rg(1) & pk.t <= rg(2);
        plot(ax, pk.t(v), interp1(s.t, s.x, pk.t(v)), 'rv', 'MarkerFaceColor', 'r', 'MarkerSize', 4);
        xlim(ax, rg);  title(ax, sprintf('%s - %s', id, panels{a, 3}), 'Interpreter', 'none');
        xlabel(ax, 's since T0');
    end
    print(fig, [outBase '_' ranges{k, 2} '.png'], '-dpng', '-r110');
    close(fig);
end
end
