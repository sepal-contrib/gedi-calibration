import numpy as np
import pandas as pd
import solara
from matplotlib.figure import Figure

from component.message import msg
from component.model.state_manager import app_state
from component.scripts.model import BULLOCK_COEFFICIENTS, BULLOCK_MODEL, BULLOCK_STANDARD_ERRORS
from component.widget.tables import markdown_table


@solara.component
def DiagnosticsView():
    calibration = app_state.calibration.value
    if calibration is None:
        solara.Markdown(msg('diagnostics.empty'))
        return
    fit = calibration.fit

    coefficients = pd.DataFrame({
        msg('diagnostics.coefficient'): fit.coefficients,
        msg('diagnostics.standard_error'): fit.standard_errors,
        't': fit.t_values,
        '|t| < 2': np.abs(fit.t_values) < 2,
    }, index=fit.spec.columns)
    if fit.spec == BULLOCK_MODEL:
        coefficients[msg('diagnostics.bullock')] = BULLOCK_COEFFICIENTS
        coefficients[msg('diagnostics.bullock_se')] = BULLOCK_STANDARD_ERRORS
    summary = pd.DataFrame({msg('diagnostics.value'): {
        msg('diagnostics.pairs'): str(fit.pairs),
        msg('diagnostics.correction'): f'{fit.correction_factor:.3f}',
        msg('diagnostics.r2_transformed', response=fit.spec.response.lower()): f'{fit.r2_transformed:.3f}',
        msg('diagnostics.r2'): f'{fit.r2:.3f}',
        msg('diagnostics.rmse'): f'{fit.rmse:.1f}',
        msg('diagnostics.cv_rmse'): f'{fit.cv_rmse:.1f}',
        msg('diagnostics.cv_groups'): str(fit.cv_groups),
    }})
    correlations = pd.DataFrame(
        {'r': [c['r'] for c in fit.correlations], '|r| > 0.9': [abs(c['r']) > 0.9 for c in fit.correlations]},
        index=[' / '.join(c['predictors']) for c in fit.correlations])
    screening = fit.screening()

    with solara.Column(gap='12px'):
        solara.Markdown(msg('diagnostics.intro', filters='; '.join(calibration.request.shot_filter.describe())))
        solara.Markdown(markdown_table(coefficients))
        with solara.Row(gap='24px', style='flex-wrap: wrap; align-items: flex-start'):
            with solara.Column(style='min-width: 280px'):
                solara.Markdown(markdown_table(summary))
                solara.Markdown(markdown_table(correlations) if len(correlations) else '')
                for rule in ('spacing', 'collinearity', 'significance'):
                    solara.Markdown(('✓ ' if screening[rule] else '✗ ') + msg(f'diagnostics.rules.{rule}'))
                solara.Markdown(msg('diagnostics.r2_note'))
            solara.FigureMatplotlib(_scatter(calibration), dependencies=[id(calibration)])


def _scatter(calibration):
    figure = Figure(figsize=(4.2, 4.2), tight_layout=True)
    axes = figure.subplots()
    observed = calibration.pairs['value']
    predicted = calibration.fit.predict(calibration.pairs)
    top = max(observed.max(), predicted.max())
    axes.scatter(observed, predicted, s=10, alpha=0.6)
    axes.plot([0, top], [0, top], color='grey', lw=1)
    axes.set(xlabel=msg('diagnostics.observed'), ylabel=msg('diagnostics.predicted'))
    return figure

