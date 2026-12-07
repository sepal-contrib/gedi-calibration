import asyncio
import threading
from dataclasses import replace
from pathlib import Path

import pandas as pd
import solara
from pysepal.scripts.filesystem import LocalFileSystem
from pysepal.solara.components.inputs.file_input import FileInputComponent
from pysepal.solara.components.task_button import TaskButtonComponent
from pysepal.solara.notifications import use_notifications

from component.message import msg
from component.model.state_manager import app_state
from component.parameter import WORK_DIR
from component.scripts import geostatistics, overlay
from component.scripts.covariates import CCI_YEARS, Source
from component.widget import layers
from component.widget.tables import markdown_table
from component.widget.task import use_step_task

NONE = '—'
NAME_COLUMNS = ('name', 'nombre', 'nom', 'province', 'district', 'admin', 'id')


@solara.component
def GeostatisticsSection(sepal_map):
    with solara.Column(gap='8px'):
        RPackages()
        ModelForm()
        Fit()
        FitSummary()
        AreaForm()
        Estimate(sepal_map)
        EstimateSummary()


@solara.component
def RPackages():
    notifications = use_notifications()
    missing = app_state.r_packages_missing.value

    async def check():
        app_state.r_packages_missing.value = await asyncio.to_thread(geostatistics.missing_r_packages)

    solara.lab.use_task(check, dependencies=[], raise_error=False, prefer_threaded=False)

    async def install(packages):
        with notifications.track(msg('geostatistics.installing', packages=', '.join(packages))):
            await _stoppable(geostatistics.install_r_packages, packages, WORK_DIR / 'r_install.log')
        notifications.success(msg('geostatistics.installed'))
        return await asyncio.to_thread(geostatistics.missing_r_packages)

    _, button = use_step_task(install, app_state.r_packages_missing.set, lambda task: task(missing))
    if missing is None:
        solara.Warning(msg('geostatistics.no_r'), dense=True)
    elif missing:
        solara.Warning(msg('geostatistics.missing_packages', packages=', '.join(missing)), dense=True)
        TaskButtonComponent(label=msg('geostatistics.install'), **button, small=True, block=True)


@solara.component
def ModelForm():
    settings = app_state.model_settings.value
    filesystem = solara.use_memo(LocalFileSystem, [])

    def update(**changes):
        app_state.model_settings.value = replace(app_state.model_settings.value, **changes)
        app_state.set_geostatistical_fit(None)

    def set_source(name, kind, value):
        if kind == 'file':
            default = geostatistics.DEFAULT_BIOMASS if name == 'biomass' else geostatistics.DEFAULT_HEIGHT
            source = Source('file', path=value) if value else default
        else:
            source = value
        update(**{name: source})

    maps = {Source('l4b').describe(): Source('l4b'), **{(s := Source('cci', year=y)).describe(): s for y in CCI_YEARS}}
    solara.Markdown(msg('geostatistics.covariates_note'))
    solara.Select(msg('geostatistics.biomass_map'), values=list(maps), disabled=settings.biomass.kind == 'file',
                  value=settings.biomass.describe() if settings.biomass.kind != 'file' else None,
                  on_value=lambda v: set_source('biomass', 'map', maps[v]))
    solara.Markdown(msg('geostatistics.sources', biomass=settings.biomass.describe(),
                        height=settings.height.describe()))
    for name in ('biomass', 'height'):
        source = getattr(settings, name)
        solara.Text(msg(f'geostatistics.{name}_file'), style='font-size: 0.8rem; opacity: 0.7')
        FileInputComponent(label=msg(f'geostatistics.{name}_file'), extensions=['.tif', '.tiff', '.vrt'],
                           value=source.path or '', on_value=lambda v, n=name: set_source(n, 'file', v),
                           filesystem=filesystem, initial_folder=str(Path.home()))
    with solara.Row(gap='8px', style='flex-wrap: wrap; align-items: center'):
        solara.InputFloat(msg('geostatistics.max_edge'), value=settings.max_edge_km,
                          on_value=lambda v: update(max_edge_km=v), style='max-width: 120px')
        solara.InputFloat(msg('geostatistics.prior_range'), value=settings.prior_range_km,
                          on_value=lambda v: update(prior_range_km=v), style='max-width: 120px')
        solara.InputInt(msg('geostatistics.holdout'), value=round(settings.holdout * 100),
                        on_value=lambda v: update(holdout=max(0, min(v, 50)) / 100), style='max-width: 110px')
    solara.Checkbox(label=msg('geostatistics.varying'), value=settings.varying, on_value=lambda v: update(varying=v))


@solara.component
def Fit():
    notifications = use_notifications()

    async def run(request):
        with notifications.track(msg('geostatistics.fitting')) as task:
            task.step(msg('geostatistics.reading_covariates'))
            try:
                fitted = await _stoppable(geostatistics.fit, request)
            except FileNotFoundError as error:
                raise RuntimeError(msg('geostatistics.unreadable', detail=str(error)))
            except RuntimeError as error:
                raise RuntimeError(msg('geostatistics.r_failed', log=str(error)))
        notifications.success(msg('geostatistics.fitted', plots=fitted.summary['training']))
        return fitted

    def start(task):
        task(geostatistics.FitRequest(app_state.plots.value, app_state.region.value, app_state.model_settings.value,
                                      WORK_DIR))

    _, button = use_step_task(run, app_state.set_geostatistical_fit, start)
    blocked = app_state.plots.value is None or app_state.r_packages_missing.value != []
    TaskButtonComponent(label=msg('geostatistics.fit'), **button, external_busy=blocked, small=True, block=True)


@solara.component
def FitSummary():
    fitted = app_state.geostatistical_fit.value
    if fitted is None:
        return
    summary = fitted.summary
    solara.Markdown(msg('geostatistics.fit_summary', training=summary['training'], held=summary['holdout_plots'],
                        dropped=fitted.dropped, nodes=summary['mesh_nodes'], dic=f"{summary['dic']:.0f}",
                        waic=f"{summary['waic']:.0f}"))
    holdout = summary.get('holdout')
    if holdout:
        solara.Markdown(msg('geostatistics.holdout_scores', r2=f"{holdout['r2']:.2f}", rmse=f"{holdout['rmse']:.1f}",
                            bias=f"{holdout['bias']:+.1f}", coverage=f"{100 * holdout['coverage']:.0f}"))
    solara.Markdown(markdown_table(effects_table(summary['fixed'])))
    solara.Markdown(markdown_table(effects_table(summary['hyperparameters'])))
    solara.Markdown(msg('geostatistics.effects_note'))


@solara.component
def AreaForm():
    filesystem = solara.use_memo(LocalFileSystem, [])
    path = app_state.areas_path.value

    async def read_columns():
        return await asyncio.to_thread(geostatistics.area_columns, path) if path else []

    columns_task = solara.lab.use_task(read_columns, dependencies=[path], raise_error=False, prefer_threaded=False)
    columns = columns_task.value if columns_task.finished and columns_task.value else []

    def guess():
        lowered = {c.lower(): c for c in columns}
        app_state.area_column.value = next((lowered[n] for n in NAME_COLUMNS if n in lowered), None)

    solara.use_effect(guess, [tuple(columns)])

    solara.Text(msg('geostatistics.areas'), style='font-size: 0.8rem; opacity: 0.7')
    FileInputComponent(label=msg('geostatistics.areas'), extensions=['.gpkg', '.geojson', '.shp'],
                       value=app_state.areas_path, filesystem=filesystem, initial_folder=str(Path.home()))
    with solara.Row(gap='8px', style='align-items: center'):
        if columns:
            solara.Select(msg('geostatistics.area_column'), values=[NONE, *columns],
                          value=app_state.area_column.value or NONE,
                          on_value=lambda v: app_state.area_column.set(None if v == NONE else v), style='flex: 1')
        solara.InputFloat(msg('geostatistics.cell'), value=app_state.cell_km, style='max-width: 120px')
    solara.Text(msg('geostatistics.forest_mask'), style='font-size: 0.8rem; opacity: 0.7')
    FileInputComponent(label=msg('geostatistics.forest_mask'), extensions=['.tif', '.tiff', '.vrt'],
                       value=app_state.area_forest_mask, filesystem=filesystem, initial_folder=str(Path.home()))


@solara.component
def Estimate(sepal_map):
    notifications = use_notifications()

    async def run(snapshot):
        fitted, request = snapshot
        with notifications.track(msg('geostatistics.estimating')) as task:
            task.step(msg('geostatistics.predicting'))
            try:
                result = await _stoppable(geostatistics.estimate, fitted, request)
            except geostatistics.TooManyPoints as error:
                raise RuntimeError(msg('geostatistics.too_many_points', points=f'{error.points:,}',
                                       limit=f'{geostatistics.MAX_GRID_POINTS:,}'))
            except FileNotFoundError:
                raise RuntimeError(msg('geostatistics.no_points'))
            except RuntimeError as error:
                raise RuntimeError(msg('geostatistics.r_failed', log=str(error)))
            task.step(msg('map.drawing'))
            image = await asyncio.to_thread(overlay.png_overlay, result.mean_path)
        notifications.success(msg('geostatistics.estimated', areas=int(result.areas['mean'].notna().sum())))
        return result, image

    def estimated(outcome):
        result, (url, bounds, (vmin, vmax)) = outcome
        app_state.area_estimate.value = {'result': result, 'range': (vmin, vmax)}
        layers.show_image(sepal_map, layers.GEOSTATISTICAL, msg('layers.geostatistical'), url, bounds)

    def start(task):
        task((app_state.geostatistical_fit.value, geostatistics.AreaRequest(
            areas_path=app_state.areas_path.value or None, name_column=app_state.area_column.value,
            cell_km=app_state.cell_km.value, forest_mask=app_state.area_forest_mask.value or None,
            output_dir=Path(app_state.output_dir.value))))

    _, button = use_step_task(run, estimated, start)
    TaskButtonComponent(label=msg('geostatistics.estimate'), **button,
                        external_busy=app_state.geostatistical_fit.value is None, small=True, block=True)


@solara.component
def EstimateSummary():
    estimate = app_state.area_estimate.value
    if estimate is None:
        return
    result = estimate['result']
    low, high = estimate['range']
    solara.Markdown(msg('geostatistics.estimate_summary', points=f'{result.points:,}',
                        without=f'{result.without_covariates:,}'))
    table = result.areas.set_index('name')[['area_km2', 'grid_points', 'mean', 'sd', 'q025', 'q975']]
    solara.Markdown(markdown_table(table, digits=1))
    solara.Markdown(msg('geostatistics.legend', low=f'{low:.0f}', high=f'{high:.0f}', folder=str(result.mean_path.parent)))


def effects_table(rows):
    """INLA's summary rows, ranges shown in km."""
    table = pd.DataFrame(rows).set_index('name')
    ranges = table.index.str.startswith('Range for')
    table.loc[ranges] = table.loc[ranges] / 1000
    table.index = [f'{name} (km)' if is_range else name for name, is_range in zip(table.index, ranges)]
    return table


async def _stoppable(function, *arguments):
    """Run `function(*arguments, stop=event)` in a thread, setting the event when the step is cancelled."""
    stop = threading.Event()
    try:
        return await asyncio.to_thread(function, *arguments, stop=stop)
    except asyncio.CancelledError:
        stop.set()
        raise
