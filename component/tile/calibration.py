import asyncio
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
from component.parameter import TRANSFORMS
from component.scripts import model_search, pipeline, shots
from component.scripts.model import Predictor, TooFewPairs
from component.widget import layers
from component.widget.task import use_step_task

SHOWN_FORMS = 8


@solara.component
def CalibrationSection(sepal_map):
    notifications = use_notifications()

    async def calibrate(request):
        with notifications.track(msg('calibration.running')) as task:
            task.step(msg('calibration.pairing'))
            try:
                result = await asyncio.to_thread(pipeline.calibrate, request)
            except TooFewPairs as error:
                raise RuntimeError(msg('calibration.too_few', detail=str(error)))
            except pipeline.NoShots as error:
                raise RuntimeError(msg(f'calibration.no_shots.{error.reason}', **error.counts))
            except ValueError:
                raise RuntimeError(msg('calibration.beyond_extraction', radius=shots.NEAR_PLOT_RADIUS))
        notifications.success(msg('calibration.done', pairs=result.fit.pairs, plots=len(request.plots)))
        return result

    def calibrated(result):
        app_state.set_calibration(result)
        layers.remove(sepal_map, layers.FOOTPRINTS, layers.AGBD)
        layers.show_points(sepal_map, layers.PAIRS, msg('layers.pairs'), result.pairs, '#e31a1c', radius=5)

    def start(task):
        task(pipeline.CalibrationRequest(
            plots=app_state.plots.value, region=app_state.region.value, near_dir=app_state.near_dir,
            shot_filter=app_state.shot_filter.value, rules=app_state.rules.value, spec=app_state.spec.value))

    _, button = use_step_task(calibrate, calibrated, start)

    with solara.Column(gap='8px'):
        MatchingForm()
        ModelForm()
        TaskButtonComponent(label=msg('calibration.calibrate'), **button,
                            external_busy=app_state.plots.value is None, small=True, block=True)
        CalibrationSummary()
        ModelSearch()


@solara.component
def MatchingForm():
    rules = app_state.rules.value
    filesystem = solara.use_memo(LocalFileSystem, [])

    def update(**changes):
        app_state.rules.value = replace(app_state.rules.value, **changes)
        app_state.set_calibration(None)

    with solara.Row(gap='8px', style='align-items: center; flex-wrap: wrap'):
        solara.InputFloat(msg('calibration.max_distance'), value=rules.max_distance,
                          on_value=lambda v: update(max_distance=v), style='max-width: 120px')
        solara.Checkbox(label=msg('calibration.elevation_rule'), value=rules.max_elevation_difference is not None,
                        on_value=lambda on: update(max_elevation_difference=2.0 if on else None))
        if rules.max_elevation_difference is not None:
            solara.InputFloat(msg('calibration.max_elevation'), value=rules.max_elevation_difference,
                              on_value=lambda v: update(max_elevation_difference=v), style='max-width: 110px')
    solara.Checkbox(label=msg('calibration.undisturbed'), value=rules.undisturbed,
                    on_value=lambda v: update(undisturbed=v))
    solara.Checkbox(label=msg('calibration.one_to_one'), value=rules.one_to_one,
                    on_value=lambda v: update(one_to_one=v))
    solara.Text(msg('calibration.forest_mask'), style='font-size: 0.8rem; opacity: 0.7')
    FileInputComponent(label=msg('calibration.forest_mask'), extensions=['.tif', '.tiff', '.vrt'],
                       value=rules.forest_mask or '', on_value=lambda v: update(forest_mask=v or None),
                       filesystem=filesystem, initial_folder=str(Path.home()))
    with solara.Row(gap='8px', style='align-items: center; flex-wrap: wrap'):
        solara.Checkbox(label=msg('calibration.same_patch'), value=rules.same_patch,
                        on_value=lambda v: update(same_patch=v))
        if rules.same_patch and not rules.forest_mask:
            solara.InputFloat(msg('calibration.patch_cover'), value=rules.patch_cover,
                              on_value=lambda v: update(patch_cover=v), style='max-width: 170px')
    if rules.same_patch:
        solara.Markdown(msg('calibration.patch_note'))


@solara.component
def ModelForm():
    spec = app_state.spec.value
    bands = solara.use_memo(pipeline.predictor_bands, [])

    def set_spec(**changes):
        app_state.spec.value = replace(app_state.spec.value, **changes)
        app_state.set_calibration(None)

    def set_predictors(predictors):
        set_spec(predictors=tuple(predictors))

    def set_predictor(index, **changes):
        predictors = list(spec.predictors)
        predictors[index] = replace(predictors[index], **changes)
        set_predictors(predictors)

    solara.Select(msg('calibration.response'), values=TRANSFORMS, value=spec.response,
                  on_value=lambda v: set_spec(response=v))
    with solara.Column(gap='0'):
        for index, predictor in enumerate(spec.predictors):
            PredictorRow(index, predictor, bands, spec, set_predictor, set_predictors)
    solara.Button(msg('calibration.add_predictor'), icon_name='mdi-plus', small=True, text=True,
                  on_click=lambda: set_predictors([*spec.predictors, Predictor('rh98', 'SQRT')]))


@solara.component
def PredictorRow(index, predictor, bands, spec, set_predictor, set_predictors):
    with solara.Row(gap='8px', style='align-items: center'):
        solara.Select(msg('calibration.predictor'), values=bands, value=predictor.band,
                      on_value=lambda v: set_predictor(index, band=v), style='flex: 1')
        solara.Select(msg('calibration.transform'), values=TRANSFORMS, value=predictor.transform,
                      on_value=lambda v: set_predictor(index, transform=v), style='flex: 1')
        solara.Button(icon_name='mdi-delete', icon=True, small=True, disabled=len(spec.predictors) == 1,
                      on_click=lambda: set_predictors(spec.predictors[:index] + spec.predictors[index + 1:]))


@solara.component
def CalibrationSummary():
    calibration = app_state.calibration.value
    if calibration is None:
        return
    fit = calibration.fit
    screening = fit.screening()
    solara.Markdown(msg('calibration.summary', pairs=fit.pairs, plots=len(calibration.request.plots),
                        r2=f'{fit.r2:.2f}', rmse=f'{fit.rmse:.1f}', cv_rmse=f'{fit.cv_rmse:.1f}'))
    if screening['collinear_pairs']:
        solara.Warning(msg('calibration.collinear', pairs=', '.join(' / '.join(p) for p in screening['collinear_pairs'])),
                       dense=True)
    if screening['weak_coefficients']:
        solara.Warning(msg('calibration.weak', names=', '.join(screening['weak_coefficients'])), dense=True)
    solara.Markdown(msg('calibration.see_diagnostics'))


@solara.component
def ModelSearch():
    calibration = app_state.calibration.value
    notifications = use_notifications()

    async def run(searched):
        with notifications.track(msg('calibration.search.running')) as task:
            task.step(msg('calibration.search.step'))
            try:
                result = await asyncio.to_thread(pipeline.search_model, searched)
            except TooFewPairs as error:
                raise RuntimeError(msg('calibration.too_few', detail=str(error)))
        notifications.success(msg('calibration.search.done', forms=len(result.search.candidates)))
        return result

    def searched(result):
        if app_state.calibration.value is not None and app_state.calibration.value.fit is result.fit:
            app_state.calibration.value = result

    _, button = use_step_task(run, searched, lambda task: task(app_state.calibration.value))
    if calibration is None:
        return
    with solara.Column(gap='4px'):
        TaskButtonComponent(label=msg('calibration.search.button'), **button, small=True, block=True)
        if calibration.search is None:
            solara.Markdown(msg('calibration.search.intro'))
        else:
            SearchResults(calibration)


@solara.component
def SearchResults(calibration):
    search = calibration.search
    in_use = calibration.fit.spec

    def use(spec):
        app_state.spec.value = spec
        app_state.set_calibration(pipeline.refitted(calibration, spec))

    shown = search.candidates[search.candidates['qualifies']].head(SHOWN_FORMS)
    extra = search.candidates[search.candidates['spec'].isin([search.chosen, in_use]) & ~search.candidates.index.isin(shown.index)]
    solara.Markdown(msg('calibration.search.summary', forms=len(search.candidates), pairs=search.pairs,
                        chosen=model_search.describe(search.chosen), nested=f'{search.nested_cv_rmse:.1f}'))
    for row in pd.concat([shown, extra]).itertuples():
        tags = [msg('calibration.search.chosen')] * (row.spec == search.chosen)
        tags += [msg('calibration.search.in_use')] * (row.spec == in_use)
        tags += [msg('calibration.search.fails')] * (not row.qualifies)
        with solara.Row(gap='8px', style='align-items: center; border-top: 1px solid rgba(128,128,128,0.25); '
                                         'padding-top: 4px'):
            with solara.Column(gap='0', style='flex: 1'):
                solara.Text(row.formula, style='font-family: monospace; font-size: 0.85rem')
                solara.Text(msg('calibration.search.scores', rank=row.Index + 1, cv_rmse=f'{row.cv_rmse:.1f}',
                                se=f'{row.cv_se:.1f}', r2=f'{row.r2:.2f}') + ''.join(f' · {t}' for t in tags),
                            style='font-size: 0.75rem; opacity: 0.75')
            solara.Button(msg('calibration.search.use'), small=True, text=True, disabled=row.spec == in_use,
                          on_click=lambda spec=row.spec: use(spec))
    solara.Markdown(msg('calibration.search.note'))
