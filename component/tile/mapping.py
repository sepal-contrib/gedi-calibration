import asyncio
from pathlib import Path

import solara
from pysepal.solara.components.task_button import TaskButtonComponent
from pysepal.solara.notifications import use_notifications

from component.message import msg
from component.model.state_manager import app_state
from component.parameter import EMBEDDING_BANDS, EMBEDDING_YEARS
from component.scripts import overlay, pipeline
from component.widget import layers
from component.widget.tables import markdown_table
from component.widget.task import use_step_task


@solara.component
def MapSection(sepal_map):
    notifications = use_notifications()
    trained = app_state.trained.value

    async def train(snapshot):
        values, bands = snapshot
        with notifications.track(msg('map.training')) as task:
            task.step(msg('map.embeddings', count=len(values)))
            result = await asyncio.to_thread(pipeline.train_map, values, bands)
        notifications.success(msg('map.trained', count=len(result['training'])))
        return result

    _, train_button = use_step_task(
        train, app_state.set_trained,
        lambda task: task((app_state.footprints.value, app_state.embedding_bands.value)))

    async def predict(snapshot):
        regressor, request = snapshot
        with notifications.track(msg('map.predicting')) as task:
            task.step(msg('map.reading'))
            path = await asyncio.to_thread(pipeline.predict_map, regressor, request)
            task.step(msg('map.drawing'))
            image = await asyncio.to_thread(overlay.png_overlay, path)
        notifications.success(msg('map.done', path=str(path)))
        return path, image

    def predicted(outcome):
        path, (url, bounds, (vmin, vmax)) = outcome
        app_state.map_path.value = path
        layers.show_image(sepal_map, layers.AGBD, msg('layers.agbd'), url, bounds)
        app_state.map_range.value = (vmin, vmax)

    def start_prediction(task):
        year = app_state.map_year.value
        task((app_state.trained.value['regressor'], pipeline.MapRequest(
            bounds=tuple(app_state.map_bounds.value), year=year, bands=app_state.trained.value['bands'],
            path=Path(app_state.output_dir.value) / f'agbd_{year}.tif')))

    _, predict_button = use_step_task(predict, predicted, start_prediction)

    with solara.Column(gap='8px'):
        solara.Markdown(msg('map.description'))
        solara.Select(msg('map.bands'), values=EMBEDDING_BANDS, value=app_state.embedding_bands)
        TaskButtonComponent(label=msg('map.train'), **train_button,
                            external_busy=app_state.footprints.value is None or not len(app_state.footprints.value),
                            small=True, block=True)
        with solara.Column(gap='0'):
            if trained is not None:
                solara.Markdown(msg('map.scores'))
                solara.Markdown(markdown_table(trained['scores'].set_index('fold')))
        MapBounds(sepal_map)
        solara.Select(msg('map.year'), values=EMBEDDING_YEARS, value=app_state.map_year)
        area = pipeline.area_km2(app_state.map_bounds.value)
        too_large = area > pipeline.MAX_MAP_AREA_KM2
        TaskButtonComponent(label=msg('map.predict'), **predict_button,
                            external_busy=trained is None or too_large, small=True, block=True)
        with solara.Column(gap='0'):
            if too_large:
                solara.Warning(msg('map.too_large', area=f'{area:,.0f}', limit=f'{pipeline.MAX_MAP_AREA_KM2:,}'),
                               dense=True)
        with solara.Column(gap='0'):
            if app_state.map_path.value:
                low, high = app_state.map_range.value
                solara.Markdown(msg('map.legend', low=f'{low:.0f}', high=f'{high:.0f}',
                                    path=str(app_state.map_path.value)))


@solara.component
def MapBounds(sepal_map):
    bounds = app_state.map_bounds.value

    def set_bound(index, value):
        updated = list(app_state.map_bounds.value)
        updated[index] = value
        app_state.map_bounds.value = tuple(updated)

    def from_view():
        view = layers.view_bounds(sepal_map)
        if view:
            app_state.map_bounds.value = tuple(round(v, 4) for v in view)

    with solara.Row(gap='4px'):
        for index, name in enumerate(('west', 'south', 'east', 'north')):
            solara.InputFloat(msg(f'map.{name}'), value=bounds[index], on_value=lambda v, i=index: set_bound(i, v))
    with solara.Row(gap='8px', style='align-items: center'):
        solara.Button(msg('map.from_view'), icon_name='mdi-crop-free', small=True, text=True, on_click=from_view)
        solara.Text(msg('map.area', area=f'{pipeline.area_km2(bounds):,.0f}'))
