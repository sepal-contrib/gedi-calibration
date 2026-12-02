import asyncio
from dataclasses import replace
from pathlib import Path

import solara
from pysepal.scripts.filesystem import LocalFileSystem
from pysepal.solara.components.inputs.file_input import FileInputComponent
from pysepal.solara.components.task_button import TaskButtonComponent
from pysepal.solara.notifications import use_notifications

from component.message import msg
from component.model.state_manager import app_state
from component.parameter import EXAMPLE_COUNTRY, EXAMPLE_PLOTS
from component.scripts import pipeline
from component.widget import layers
from component.widget.task import use_step_task

OPTIONAL = ('plot_id', 'year')
NONE = '—'


@solara.component
def PlotsSection(sepal_map):
    notifications = use_notifications()
    filesystem = solara.use_memo(LocalFileSystem, [])
    path = app_state.plots_path.value
    columns = app_state.plot_columns.value

    async def read_names():
        return await asyncio.to_thread(pipeline.read_columns, path) if path else []

    names_task = solara.lab.use_task(read_names, dependencies=[path], raise_error=False, prefer_threaded=False)
    names = names_task.value if names_task.finished and names_task.value else []

    def guess():
        if names:
            app_state.plot_columns.value = pipeline.guess_columns(names)

    solara.use_effect(guess, [tuple(names)])

    async def load(request):
        path, columns, country, region_path = request
        with notifications.track(msg('plots.loading')) as task:
            task.step(msg('plots.reading'))
            plots = await asyncio.to_thread(pipeline.read_plots, path, columns)
            task.step(msg('plots.region'))
            try:
                region = await asyncio.to_thread(pipeline.read_region, country, region_path or None)
            except ValueError:
                raise RuntimeError(msg('plots.unknown_country', country=country))
        notifications.success(msg('plots.loaded', count=len(plots)))
        return plots, region

    def loaded(outcome):
        plots, region = outcome
        app_state.set_plots(plots, region)
        layers.remove(sepal_map, layers.PAIRS, layers.FOOTPRINTS, layers.AGBD)
        layers.show_points(sepal_map, layers.PLOTS, msg('layers.plots'), plots, '#ff7f00', fit=True)

    def start(task):
        task((path, columns, app_state.country.value.strip(), app_state.region_path.value))

    _, button = use_step_task(load, loaded, start)
    ready = bool(path) and columns is not None and all(
        getattr(columns, name) for name in ('longitude', 'latitude', 'value'))

    with solara.Column(gap='8px'):
        solara.Text(msg('plots.file'), style='font-size: 0.8rem; opacity: 0.7')
        FileInputComponent(label=msg('plots.file'), extensions=['.csv'], value=app_state.plots_path,
                           filesystem=filesystem, initial_folder=str(Path.home()))
        solara.Button(msg('plots.example'), icon_name='mdi-table-arrow-down', text=True, small=True,
                      on_click=use_example, style='align-self: flex-start')
        with solara.Row(gap='8px', style='flex-wrap: wrap'):
            if names and columns is not None:
                for name in ('longitude', 'latitude', 'value', 'year', 'plot_id'):
                    ColumnSelect(name, names, columns)
        solara.InputText(msg('plots.country'), value=app_state.country)
        solara.Text(msg('plots.region_file'), style='font-size: 0.8rem; opacity: 0.7')
        FileInputComponent(label=msg('plots.region_file'), extensions=['.gpkg', '.geojson', '.shp'],
                           value=app_state.region_path, filesystem=filesystem, initial_folder=str(Path.home()))
        TaskButtonComponent(label=msg('plots.load'), **button, external_busy=not ready, small=True, block=True)
        plots = app_state.plots.value
        with solara.Column():
            if plots is not None:
                solara.Markdown(msg('plots.summary', count=len(plots), zero=int((plots['value'] == 0).sum()),
                                    mean=f"{plots['value'].mean():.1f}"))


def use_example():
    app_state.plots_path.value = str(EXAMPLE_PLOTS)
    app_state.country.value = EXAMPLE_COUNTRY
    app_state.region_path.value = ''


@solara.component
def ColumnSelect(name, names, columns):
    optional = name in OPTIONAL
    values = ([NONE] if optional else []) + names

    def set_column(value):
        app_state.plot_columns.value = replace(columns, **{name: None if value == NONE else value})

    solara.Select(msg(f'plots.columns.{name}'), values=values, value=getattr(columns, name) or (NONE if optional else None),
                  on_value=set_column, style='min-width: 120px; flex: 1')
