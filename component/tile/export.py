import asyncio

import solara
from pysepal.solara.components.task_button import TaskButtonComponent
from pysepal.solara.notifications import use_notifications

from component.message import msg
from component.model.state_manager import app_state
from component.scripts import pipeline
from component.widget.task import use_step_task


@solara.component
def ExportSection():
    notifications = use_notifications()

    async def export(snapshot):
        directory, calibration, footprint_values, trained, settings = snapshot
        with notifications.track(msg('export.running')):
            written = await asyncio.to_thread(pipeline.export, directory, calibration, footprint_values, trained,
                                              settings)
        notifications.success(msg('export.done', count=len(written), folder=directory))
        return [str(path) for path in written]

    def start(task):
        settings = pipeline.settings_record(app_state.gedi_request(), app_state.rules.value, app_state.spec.value,
                                            app_state.footprint_request.value)
        task((app_state.output_dir.value, app_state.calibration.value, app_state.footprints.value,
              app_state.trained.value, settings))

    _, button = use_step_task(export, app_state.exported.set, start)

    with solara.Column(gap='8px'):
        solara.Markdown(msg('export.description'))
        solara.InputText(msg('export.folder'), value=app_state.output_dir)
        TaskButtonComponent(label=msg('export.export'), **button,
                            external_busy=app_state.calibration.value is None, small=True, block=True)
        if app_state.exported.value or app_state.map_path.value:
            files = [*app_state.exported.value, *([str(app_state.map_path.value)] if app_state.map_path.value else [])]
            solara.Markdown('\n'.join(f'- `{path}`' for path in dict.fromkeys(files)))
