import asyncio
from dataclasses import replace

import solara
from pysepal.solara.components.task_button import TaskButtonComponent
from pysepal.solara.notifications import use_notifications

from component.message import msg
from component.model.state_manager import app_state
from component.parameter import EXTRAPOLATIONS
from component.scripts import pipeline
from component.widget import layers
from component.widget.granules import run_granules
from component.widget.task import use_step_task


@solara.component
def FootprintsSection(sepal_map):
    notifications = use_notifications()
    request = app_state.footprint_request.value

    def update(**changes):
        app_state.footprint_request.value = replace(app_state.footprint_request.value, **changes)
        app_state.set_footprints(None, 0)

    async def sample(snapshot):
        calibration, footprint_request, gedi_request = snapshot
        with notifications.track(msg('footprints.running')) as task:
            task.step(msg('footprints.sampling'))
            try:
                drawn = await asyncio.to_thread(pipeline.draw_footprints, calibration, footprint_request,
                                                gedi_request.sample_dir)
            except FileNotFoundError:
                raise RuntimeError(msg('footprints.no_sample'))
            tasks = pipeline.height_tasks(drawn, gedi_request.sample_dir, gedi_request.read_l2b, gedi_request.read_l4a)
            task.step(msg('footprints.reading', count=len(drawn), granules=len(tasks)))
            heights, failed = await run_granules(task, tasks, gedi_request.workers)
            task.step(msg('footprints.valuing'))
            try:
                values, extrapolated = await asyncio.to_thread(pipeline.value_footprints, calibration,
                                                               footprint_request, drawn, heights)
            except FileNotFoundError:
                raise RuntimeError(msg('footprints.no_heights', failed=len(failed)))
        if failed:
            notifications.warning(msg('footprints.failed', count=len(failed)))
        notifications.success(msg('footprints.done', count=len(values)))
        return values, extrapolated

    def sampled(outcome):
        app_state.set_footprints(*outcome)
        layers.remove(sepal_map, layers.AGBD)
        layers.show_points(sepal_map, layers.FOOTPRINTS, msg('layers.footprints'), outcome[0], '#1f78b4', radius=3)

    _, button = use_step_task(sample, sampled,
                              lambda task: task((app_state.calibration.value, app_state.footprint_request.value,
                                                  app_state.gedi_request())))

    with solara.Column(gap='8px'):
        with solara.Row(gap='8px'):
            solara.InputInt(msg('footprints.count'), value=request.count, on_value=lambda v: update(count=v))
            solara.InputInt(msg('footprints.per_cluster'), value=request.per_cluster,
                            on_value=lambda v: update(per_cluster=v))
        solara.Select(msg('footprints.extrapolation'), values=EXTRAPOLATIONS, value=request.extrapolation,
                      on_value=lambda v: update(extrapolation=v))
        solara.Markdown(msg(f'footprints.extrapolation_help.{request.extrapolation}'))
        TaskButtonComponent(label=msg('footprints.sample'), **button,
                            external_busy=app_state.calibration.value is None, small=True, block=True)
        values = app_state.footprints.value
        with solara.Column(gap='0'):
            if values is not None and len(values):
                FootprintSummary(values)


@solara.component
def FootprintSummary(values):
    with solara.Column(gap='0'):
        solara.Markdown(msg('footprints.summary', count=len(values), clusters=values['cluster'].nunique(),
                            blocks=values['block'].nunique(), extrapolated=app_state.extrapolated.value,
                            mean=f"{values['value'].mean():.1f}", max=f"{values['value'].max():.1f}"))
        if 'agbd' in values and (values['agbd'] >= 0).any():
            both = values[values['agbd'] >= 0]
            solara.Markdown(msg('footprints.l4a', mean=f"{both['agbd'].mean():.1f}", count=len(both)))
