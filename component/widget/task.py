import solara
from pysepal.solara.components.task_button import use_task_button


def use_step_task(run, on_result, start):
    """A use_task whose result is handed to `on_result` once it finishes, and the props of its TaskButtonComponent.

    `start` receives the task to call with the request snapshot. Failures are reported by the notification tracker
    the task body opens, so nothing is reported here."""
    task = solara.lab.use_task(run, dependencies=None, raise_error=False, prefer_threaded=False)
    cancel_reason = solara.use_ref(None)

    def mirror():
        if task.finished and not task.error and not task.cancelled and task.value is not None:
            on_result(task.value)

    solara.use_effect(mirror, [task.pending, task.finished, task.error, task.cancelled])

    def on_start():
        cancel_reason.current = None
        start(task)

    return task, use_task_button(task, on_start=on_start, cancel_reason_ref=cancel_reason)
