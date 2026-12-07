import asyncio
from dataclasses import replace

import solara
from pysepal.solara.components.task_button import TaskButtonComponent
from pysepal.solara.notifications import use_notifications

from component.message import msg
from component.model.state_manager import app_state
from component.parameter import QUALITY_FLAGS, WORK_DIR
from component.scripts import pipeline, shot_store
from component.widget.granules import run_granules
from component.widget.task import use_step_task


@solara.component
def GediSection():
    with solara.Column(gap='8px'):
        with solara.Column(gap='8px'):
            if not app_state.earthdata_login.value:
                EarthdataLogin()
        ShotFilterForm()
        ShotStore()
        Extraction()


@solara.component
def EarthdataLogin():
    notifications = use_notifications()
    username = solara.use_reactive('')
    password = solara.use_reactive('')

    async def save(request):
        with notifications.track(msg('gedi.login.checking')):
            try:
                await asyncio.to_thread(pipeline.save_earthdata_login, *request)
            except PermissionError:
                raise RuntimeError(msg('gedi.login.rejected'))
        notifications.success(msg('gedi.login.saved'))
        return True

    def saved(_):
        app_state.earthdata_login.value = True

    _, button = use_step_task(save, saved, lambda task: task((username.value.strip(), password.value)))
    solara.Markdown(msg('gedi.login.description'))
    solara.InputText(msg('gedi.login.username'), value=username)
    solara.InputText(msg('gedi.login.password'), value=password, password=True)
    TaskButtonComponent(label=msg('gedi.login.save'), **button,
                        external_busy=not (username.value and password.value), small=True, block=True)


@solara.component
def ShotFilterForm():
    f = app_state.shot_filter.value

    def update(**changes):
        app_state.shot_filter.value = replace(app_state.shot_filter.value, **changes)
        app_state.set_calibration(None)

    with solara.Row(gap='8px'):
        solara.InputText(msg('gedi.from_date'), value=f.from_date, on_value=lambda v: update(from_date=v.strip()))
        solara.InputText(msg('gedi.to_date'), value=f.to_date or '',
                         on_value=lambda v: update(to_date=v.strip() or None))
    with solara.Row(gap='8px', style='align-items: center'):
        solara.Select(msg('gedi.quality_flag'), values=QUALITY_FLAGS, value=f.quality_flag,
                      on_value=lambda v: update(quality_flag=v), style='flex: 1')
        solara.Checkbox(label=msg('gedi.sensitivity_filter'), value=f.min_sensitivity is not None,
                        on_value=lambda on: update(min_sensitivity=0.95 if on else None))
        if f.min_sensitivity is not None:
            solara.InputFloat(msg('gedi.min_sensitivity'), value=f.min_sensitivity,
                              on_value=lambda v: update(min_sensitivity=v), style='max-width: 110px')
    with solara.Row(gap='0 16px', style='flex-wrap: wrap'):
        solara.Checkbox(label=msg('gedi.leaf_on'), value=f.leaf_on_only, on_value=lambda v: update(leaf_on_only=v))
        solara.Checkbox(label=msg('gedi.power_beams'), value=f.power_beams_only,
                        on_value=lambda v: update(power_beams_only=v))
        solara.Checkbox(label=msg('gedi.night'), value=f.night_only, on_value=lambda v: update(night_only=v))
    solara.Markdown(msg('gedi.filter_note'))


@solara.component
def ShotStore():
    notifications = use_notifications()
    store = app_state.shot_store.value.strip()

    async def pull(request):
        remote, anonymous = request
        with notifications.track(msg('gedi.store.pulling', store=remote)):
            try:
                copied = await asyncio.to_thread(shot_store.pull, remote, WORK_DIR / 'shots', anonymous)
            except Exception as error:
                raise RuntimeError(msg('gedi.store.failed', error=error)) from error
        notifications.success(msg('gedi.store.pulled', count=copied))
        return copied

    def pulled(_):
        app_state.pulled.value += 1
        app_state.set_calibration(None)

    _, button = use_step_task(pull, pulled, lambda task: task((store, app_state.shot_store_public.value)))
    solara.Markdown(msg('gedi.store.description'))
    with solara.Row(gap='8px', style='align-items: center'):
        solara.InputText(msg('gedi.store.url'), value=app_state.shot_store, style='flex: 1')
        solara.Checkbox(label=msg('gedi.store.public'), value=app_state.shot_store_public)
    TaskButtonComponent(label=msg('gedi.store.pull'), **button, external_busy='://' not in store,
                        small=True, block=True)


@solara.component
def Extraction():
    notifications = use_notifications()
    plots = app_state.plots.value
    near_dir, sample_dir = app_state.near_dir, app_state.sample_dir
    cached = solara.use_memo(lambda: (pipeline.cached_granules(near_dir) if near_dir else 0,
                                      pipeline.cached_granules(sample_dir) if sample_dir else 0),
                             [str(near_dir), str(sample_dir), app_state.extraction.value, app_state.pulled.value,
                              app_state.disk_changed.value])

    async def extract(request):
        with notifications.track(msg('gedi.extracting')) as task:
            task.step(msg('gedi.searching'))
            plan = await asyncio.to_thread(pipeline.plan_extraction, request)
            task.step(msg('gedi.found', near=plan.near, region=plan.region, sampled=plan.sampled,
                          todo=len(plan.tasks)))
            _, failed = await run_granules(task, plan.tasks, request.workers)
        outcome = {'near': plan.near, 'region': plan.region, 'sampled': plan.sampled,
                   'extracted': len(plan.tasks) - len(failed), 'failed': failed}
        if failed:
            notifications.warning(msg('gedi.failed', count=len(failed)))
        else:
            notifications.success(msg('gedi.done', count=outcome['extracted']))
        return outcome

    def extracted(outcome):
        app_state.extraction.value = outcome
        app_state.set_calibration(None)

    _, button = use_step_task(extract, extracted, lambda task: task(app_state.gedi_request()))

    with solara.Row(gap='0 16px', style='flex-wrap: wrap; align-items: center'):
        solara.Checkbox(label=msg('gedi.read_l2b'), value=app_state.read_l2b)
        solara.Checkbox(label=msg('gedi.read_l4a'), value=app_state.read_l4a)
    with solara.Row(gap='8px'):
        solara.InputInt(msg('gedi.sample_granules'), value=app_state.sample_granules)
        solara.InputInt(msg('gedi.workers'), value=app_state.workers, style='max-width: 90px')
    solara.Markdown(msg('gedi.extraction_note'))
    TaskButtonComponent(label=msg('gedi.extract'), **button,
                        external_busy=plots is None or not app_state.earthdata_login.value, small=True, block=True)
    solara.Markdown(msg('gedi.needs_plots') if plots is None else '')
    solara.Markdown(msg('gedi.cached', near=cached[0], sampled=cached[1],
                        folder=str(near_dir.parent.parent) if near_dir else ''))
    outcome = app_state.extraction.value
    if outcome:
        solara.Markdown(msg('gedi.summary', near=outcome['near'], region=outcome['region'],
                            sampled=outcome['sampled'], extracted=outcome['extracted'],
                            failed=len(outcome['failed'])))
