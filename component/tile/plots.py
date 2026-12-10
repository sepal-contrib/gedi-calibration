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
from component.parameter import EXAMPLE_COUNTRY, EXAMPLE_PLOTS, WORK_DIR
from component.scripts import boundaries, pipeline, storage
from component.widget import layers
from component.widget.task import use_step_task
from component.widget.upload import UploadButton

OPTIONAL = ('plot_id', 'year', 'group')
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
        path, columns, country, admin1, region_path = request
        with notifications.track(msg('plots.loading')) as task:
            task.step(msg('plots.reading'))
            plots = await asyncio.to_thread(pipeline.read_plots, path, columns)
            task.step(msg('plots.region'))
            try:
                region = await asyncio.to_thread(pipeline.read_region, country, region_path or None, admin1 or None)
            except ValueError:
                raise RuntimeError(msg('plots.unknown_country', country=admin1 or country))
        notifications.success(msg('plots.loaded', count=len(plots)))
        return plots, region

    def loaded(outcome):
        plots, region = outcome
        app_state.set_plots(plots, region)
        layers.remove(sepal_map, layers.PAIRS, layers.FOOTPRINTS, layers.AGBD)
        layers.show_points(sepal_map, layers.PLOTS, msg('layers.plots'), plots, '#ff7f00', fit=True)

    def start(task):
        task((path, columns, app_state.country.value, app_state.admin1.value, app_state.region_path.value))

    load_task, button = use_step_task(load, loaded, start)

    def load_test_data():
        select_example()
        load_task((str(EXAMPLE_PLOTS), pipeline.guess_columns(pipeline.read_columns(EXAMPLE_PLOTS)), EXAMPLE_COUNTRY,
                   '', ''))
    ready = bool(path) and columns is not None and all(
        getattr(columns, name) for name in ('longitude', 'latitude', 'value'))

    with solara.Column(gap='8px'):
        solara.Text(msg('plots.file'), style='font-size: 0.8rem; opacity: 0.7')
        FileInputComponent(label=msg('plots.file'), extensions=['.csv'], value=app_state.plots_path,
                           filesystem=filesystem, initial_folder=str(Path.home()))
        with solara.Row(gap='8px', style='flex-wrap: wrap; align-items: center'):
            PlotUpload()
            solara.Button(msg('plots.example'), icon_name='mdi-table-arrow-down', small=True, outlined=True,
                          color='primary', on_click=load_test_data, disabled=load_task.pending)
        with solara.Row(gap='8px', style='flex-wrap: wrap'):
            if names and columns is not None:
                for name in ('longitude', 'latitude', 'value', 'year', 'plot_id', 'group'):
                    ColumnSelect(name, names, columns)
        AdminUnits()
        solara.Text(msg('plots.region_file'), style='font-size: 0.8rem; opacity: 0.7')
        FileInputComponent(label=msg('plots.region_file'), extensions=['.gpkg', '.geojson', '.shp'],
                           value=app_state.region_path, filesystem=filesystem, initial_folder=str(Path.home()))
        TaskButtonComponent(label=msg('plots.load'), **button, external_busy=not ready, small=True, block=True)
        plots = app_state.plots.value
        with solara.Column():
            if plots is not None:
                solara.Markdown(msg('plots.summary', count=len(plots), zero=int((plots['value'] == 0).sum()),
                                    mean=f"{plots['value'].mean():.1f}"))


@solara.component
def PlotUpload():
    """Uploads a plot table from the user's computer into the work folder and selects it."""
    notifications = use_notifications()
    picker = solara.use_memo(lambda: UploadButton(WORK_DIR / storage.UPLOAD_FOLDER, accept='.csv',
                                                  label=msg('plots.upload')), [])
    uploaded, set_uploaded = solara.use_state('')

    def watch():
        def changed(change):
            if change['new']:
                set_uploaded(change['new'])
        picker.observe(changed, 'uploaded')
        return lambda: picker.unobserve(changed, 'uploaded')

    solara.use_effect(watch, [])

    def select():
        if uploaded:
            app_state.plots_path.value = uploaded
            notifications.success(msg('plots.uploaded', name=Path(uploaded).name))

    solara.use_effect(select, [uploaded])
    solara.Column(children=[picker])


@solara.component
def AdminUnits():
    """Country and, optionally, one of its first-level units, from Natural Earth."""
    country = app_state.country.value
    countries = solara.lab.use_task(lambda: boundaries.countries(), dependencies=[], raise_error=False)
    units = solara.lab.use_task(lambda: boundaries.admin1_units(country), dependencies=[country], raise_error=False)
    country_items = [{'text': name, 'value': code} for code, name in countries.value or []]
    unit_items = [{'text': msg('plots.whole_country'), 'value': ''}] + [
        {'text': name, 'value': code} for code, name in (units.value or [] if units.finished else [])]

    def set_country(code):
        if code and code != app_state.country.value:
            app_state.country.value = code
            app_state.admin1.value = ''

    def set_unit(code):
        app_state.admin1.value = code or ''

    with solara.Row(gap='8px', style='flex-wrap: wrap'):
        solara.v.Autocomplete(label=msg('plots.country'), items=country_items, v_model=country,
                              on_v_model=set_country, style_='min-width: 180px; flex: 1')
        solara.v.Autocomplete(label=msg('plots.admin1'), items=unit_items, v_model=app_state.admin1.value,
                              on_v_model=set_unit, style_='min-width: 180px; flex: 1')
    if countries.error:
        solara.Markdown(msg('plots.boundaries_failed'))


def select_example():
    app_state.plots_path.value = str(EXAMPLE_PLOTS)
    app_state.country.value = EXAMPLE_COUNTRY
    app_state.admin1.value = ''
    app_state.region_path.value = ''


@solara.component
def ColumnSelect(name, names, columns):
    optional = name in OPTIONAL
    values = ([NONE] if optional else []) + names

    def set_column(value):
        app_state.plot_columns.value = replace(columns, **{name: None if value == NONE else value})

    solara.Select(msg(f'plots.columns.{name}'), values=values, value=getattr(columns, name) or (NONE if optional else None),
                  on_value=set_column, style='min-width: 120px; flex: 1')
