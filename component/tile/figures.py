from pathlib import Path

import numpy as np
import solara
from matplotlib.figure import Figure

from component.message import msg
from component.model.state_manager import app_state
from component.scripts import figures
from component.scripts.pipeline import TOP_HEIGHT

LOCAL, L4A = '#1b9e77', '#d95f02'
PAIRED, UNPAIRED = '#e31a1c', '#636363'
DPI = 200


@solara.component
def FiguresView():
    calibration = app_state.calibration.value
    footprints = app_state.footprints.value
    saved, set_saved = solara.use_state(None)
    drawn = solara.use_memo(
        lambda: None if calibration is None else _figures(calibration, footprints, app_state.region.value),
        [id(calibration), id(footprints)])
    if drawn is None:
        solara.Markdown(msg('figures.empty'))
        return

    def save():
        folder = Path(app_state.output_dir.value) / 'figures'
        folder.mkdir(parents=True, exist_ok=True)
        for name, figure in drawn.items():
            figure.savefig(folder / f'{name}.png', dpi=DPI)
        set_saved(str(folder))

    with solara.Column(gap='16px'):
        solara.Markdown(msg('figures.intro'))
        for name, figure in drawn.items():
            solara.Markdown(f"#### {msg(f'figures.{name}.title')}\n\n{msg(f'figures.{name}.caption')}")
            solara.FigureMatplotlib(figure, dependencies=[id(calibration), id(footprints), name])
        if footprints is None:
            solara.Markdown(msg('figures.needs_footprints'))
        solara.Button(msg('figures.save'), icon_name='mdi-content-save-outline', small=True, on_click=save,
                      style='align-self: flex-start')
        if saved:
            solara.Markdown(msg('figures.saved', folder=saved))


def _figures(calibration, footprints, region):
    drawn = {'validation': _validation(calibration)}
    if footprints is not None and len(footprints):
        drawn['distribution'] = _distribution(footprints)
        drawn['map'] = _map(calibration, footprints, region)
        if TOP_HEIGHT in calibration.pairs and TOP_HEIGHT in footprints:
            drawn['representativeness'] = _representativeness(calibration.pairs, footprints)
    return drawn


def _validation(calibration):
    frame, rmse = figures.validation(calibration.pairs, calibration.fit)
    figure = Figure(figsize=(5, 5), tight_layout=True)
    axes = figure.subplots()
    for name, colour in (('local', LOCAL), ('l4a', L4A)):
        if name in rmse:
            axes.scatter(frame['observed'], frame[name], s=14, alpha=0.65, color=colour,
                         label=msg(f'figures.validation.{name}', rmse=f'{rmse[name]:.1f}'))
    top = float(np.nanmax(frame.to_numpy(dtype=float)))
    axes.plot([0, top], [0, top], color='grey', lw=1)
    axes.set(xlabel=msg('figures.observed'), ylabel=msg('figures.predicted'), xlim=(0, top * 1.03),
             ylim=(0, top * 1.03), aspect='equal')
    axes.legend(frameon=False, loc='upper left')
    return figure


def _distribution(footprints):
    figure = Figure(figsize=(6, 3.6), tight_layout=True)
    axes = figure.subplots()
    series = [('local', footprints['value'], LOCAL)]
    if 'agbd' in footprints and footprints['agbd'].notna().any():
        series.append(('l4a', footprints['agbd'], L4A))
    top = max(float(np.nanpercentile(values, 99.5)) for _, values, _ in series)
    bins = np.linspace(0, top, 40)
    for name, values, colour in series:
        axes.hist(values.dropna().clip(upper=top), bins=bins, alpha=0.55, color=colour,
                  label=msg(f'figures.distribution.{name}', mean=f'{values.mean():.1f}'))
    axes.set(xlabel=msg('figures.predicted'), ylabel=msg('figures.distribution.count'))
    axes.legend(frameon=False)
    return figure


def _map(calibration, footprints, region):
    figure = Figure(figsize=(6.4, 5.4), tight_layout=True)
    axes = figure.subplots()
    lon_edges, lat_edges, means = figures.gridded_means(footprints)
    mesh = axes.pcolormesh(lon_edges, lat_edges, means, cmap='YlGn', shading='flat')
    figure.colorbar(mesh, ax=axes, shrink=0.8, label=msg('figures.map.colour', km=figures.GRID_KM))
    for line in _outlines(region):
        axes.plot(*line, color='black', lw=0.6)
    plots = calibration.request.plots
    paired = plots['plot_id'].isin(calibration.pairs['plot_id'])
    axes.scatter(plots.loc[~paired, 'longitude'], plots.loc[~paired, 'latitude'], s=12, facecolors='none',
                 edgecolors=UNPAIRED, lw=0.8, label=msg('figures.map.unpaired', count=int((~paired).sum())))
    axes.scatter(plots.loc[paired, 'longitude'], plots.loc[paired, 'latitude'], s=12, color=PAIRED,
                 label=msg('figures.map.paired', count=int(paired.sum())))
    axes.set(xlabel=msg('figures.longitude'), ylabel=msg('figures.latitude'), aspect='equal')
    axes.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize='small')
    return figure


def _representativeness(pairs, footprints):
    statistic, p = figures.representativeness(pairs[TOP_HEIGHT], footprints[TOP_HEIGHT])
    figure = Figure(figsize=(5.4, 3.8), tight_layout=True)
    axes = figure.subplots()
    for values, colour, label in ((pairs[TOP_HEIGHT], PAIRED, msg('figures.representativeness.paired', count=len(pairs))),
                                  (footprints[TOP_HEIGHT], LOCAL,
                                   msg('figures.representativeness.region', count=len(footprints)))):
        axes.step(*figures.ecdf(values), where='post', color=colour, label=label)
    axes.set(xlabel=msg('figures.representativeness.height', band=TOP_HEIGHT), ylabel=msg('figures.representativeness.share'),
             ylim=(0, 1))
    axes.legend(frameon=False, loc='lower right')
    axes.set_title(msg('figures.representativeness.ks', d=f'{statistic:.3f}', p=f'{p:.3g}'), fontsize='medium')
    return figure


def _outlines(region):
    if region is None:
        return []
    boundary = region.boundary
    lines = getattr(boundary, 'geoms', [boundary])
    return [line.xy for line in lines]
