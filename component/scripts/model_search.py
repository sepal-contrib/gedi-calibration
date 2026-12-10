"""Choosing the model's form from the pairs: every combination of one to three GEDI metrics, each untransformed, square
rooted or logged, with each response transform, scored by grouped cross-validation as `model.fit` scores one model.

A form qualifies when it passes Bullock's screening rules (relative heights at least 20 percentiles apart, no two
predictors correlated beyond MAX_CORRELATION, every predictor's |t| at least MIN_T). Among the qualifying forms the
simplest whose CV-RMSE lies within one standard error of the best is chosen, so a form that won by chance over many
does not displace a simpler one. Picking the best of many makes its own CV-RMSE optimistic, so the whole search is
also repeated inside each outer fold: that nested CV-RMSE is the error to expect from the chosen form on new plots.
"""
from dataclasses import dataclass
from itertools import combinations, pairwise, product

import numpy as np
import pandas as pd

from .model import (
    FOLDS,
    MAX_CORRELATION,
    MIN_T,
    SEED,
    TRANSFORMS,
    ModelSpec,
    Predictor,
    TooFewPairs,
    back_transformed,
    fold_numbers,
    transformed,
)

HEIGHT_BANDS = ('rh5', 'rh10', 'rh20', 'rh30', 'rh40', 'rh50', 'rh60', 'rh70', 'rh80', 'rh90', 'rh98')
L2B_BANDS = ('cover', 'pai', 'fhd_normal')
MAX_PREDICTORS = 3
MIN_SPACING = 20
BATCH = 2000


@dataclass
class Search:
    """The scored forms best first (spec, predictors, cv_rmse, cv_se, r2, qualifies), the chosen one, and the
    chosen form's error under nested cross-validation."""
    candidates: pd.DataFrame
    chosen: ModelSpec
    nested_cv_rmse: float
    pairs: int


def candidate_bands(pairs, spec=None):
    """The search's bands the pairs carry: the height grid, the L2B fields where read, and the current form's."""
    wanted = [*HEIGHT_BANDS, *L2B_BANDS, *(p.band for p in spec.predictors)] if spec else [*HEIGHT_BANDS, *L2B_BANDS]
    present = [b for b in dict.fromkeys(wanted) if b in pairs and pd.to_numeric(pairs[b], errors='coerce').notna().any()]
    return sorted(present, key=lambda b: (0, int(b[2:])) if b.startswith('rh') else (1, L2B_BANDS.index(b)))


def search(pairs, spec=None, value_column='value', max_predictors=MAX_PREDICTORS, folds=FOLDS, seed=SEED):
    """Every form over the pairs' candidate bands scored, the qualifying one chosen, and the search validated by
    nested cross-validation. `spec`, the form in use, is always among the candidates."""
    bands = candidate_bands(pairs, spec)
    values = np.asarray(pairs[value_column], dtype=float)
    complete = np.isfinite(values) & pairs[bands].notna().all(axis=1).to_numpy()
    pairs, values = pairs[complete].reset_index(drop=True), values[complete]
    if len(values) < MAX_PREDICTORS + 3:
        raise TooFewPairs(f'{len(values)} pairs with every candidate metric, too few to compare models')
    groups = pairs['group'].to_numpy() if 'group' in pairs else np.arange(len(pairs))
    columns, matrix = _transformed_columns(pairs, bands)
    forms = _forms(columns, values, max_predictors)
    if spec is not None and _indices(spec, columns) is not None and spec not in [f[0] for f in forms]:
        forms.append((spec, _indices(spec, columns)))

    scored = _scored(forms, matrix, values, fold_numbers(groups, folds, seed))
    chosen = _chosen(scored)
    return Search(
        candidates=scored,
        chosen=chosen,
        nested_cv_rmse=_nested_cv_rmse(forms, matrix, values, groups, folds, seed),
        pairs=len(values),
    )


def describe(spec):
    """The form as a formula, e.g. √AGBD ~ rh5 + √rh45 + √rh91."""
    signs = {'NONE': '', 'SQRT': '√', 'LOG': 'log '}
    return f"{signs[spec.response]}AGBD ~ " + ' + '.join(signs[p.transform] + p.band for p in spec.predictors)


def _transformed_columns(pairs, bands):
    """Each band under each transform that stays finite on every pair, as (band, transform) keys and a matrix."""
    columns, values = [], []
    for band, transform in product(bands, TRANSFORMS):
        predictor = Predictor(band, transform)
        column = transformed(np.asarray(pairs[band], dtype=float), transform, predictor.offset)
        if np.isfinite(column).all() and np.ptp(column) > 0:
            columns.append((band, transform))
            values.append(column)
    return columns, np.column_stack([np.ones(len(pairs)), *values]) if values else np.ones((len(pairs), 1))


def _forms(columns, values, max_predictors):
    """Each form as (spec, column indices with the constant's 0 first): distinct bands, relative heights spaced."""
    by_band = {}
    for index, (band, transform) in enumerate(columns, start=1):
        by_band.setdefault(band, []).append((transform, index))
    responses = [r for r in TRANSFORMS if r != 'LOG' or (values > 0).all()]
    forms = []
    for size in range(1, max_predictors + 1):
        for chosen_bands in combinations(by_band, size):
            if not _spaced(chosen_bands):
                continue
            for picks in product(*(by_band[b] for b in chosen_bands)):
                predictors = tuple(Predictor(b, t) for b, (t, _) in zip(chosen_bands, picks))
                indices = (0, *(i for _, i in picks))
                forms += [(ModelSpec(response, predictors), indices) for response in responses]
    return forms


def _spaced(bands):
    percentiles = sorted(int(b[2:]) for b in bands if b.startswith('rh'))
    return all(b - a >= MIN_SPACING for a, b in pairwise(percentiles))


def _indices(spec, columns):
    lookup = {key: i for i, key in enumerate(columns, start=1)}
    keys = [(p.band, p.transform) for p in spec.predictors]
    return (0, *(lookup[k] for k in keys)) if all(k in lookup for k in keys) else None


def _scored(forms, matrix, values, fold_of):
    """The forms' cross-validated and full fits, best CV-RMSE first."""
    rows = []
    shapes = sorted({(f[0].response, len(f[1])) for f in forms})
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for response, size in shapes:
            group = [f for f in forms if f[0].response == response and len(f[1]) == size]
            for start in range(0, len(group), BATCH):
                batch = group[start:start + BATCH]
                rows += _scored_batch(batch, np.array([f[1] for f in batch]), matrix, values, fold_of, response)
    scored = pd.DataFrame(rows)
    scored['cv_rmse'] = scored['cv_rmse'].fillna(np.inf)
    return scored.sort_values('cv_rmse', kind='stable').reset_index(drop=True)


def _scored_batch(batch, indices, matrix, values, fold_of, response):
    y = transformed(values, response, 0.0)
    fold_rmse = []
    for fold in np.unique(fold_of):
        withheld = fold_of == fold
        coefficients = _solved(matrix[~withheld], y[~withheld], indices)
        factor = _factor(matrix[~withheld], coefficients, indices, values[~withheld], response)
        predicted = _predicted(matrix[withheld], coefficients, indices, response) * factor[:, None]
        fold_rmse.append(np.sqrt(np.mean((predicted - values[withheld]) ** 2, axis=1)))
    fold_rmse = np.array(fold_rmse)
    full = _full_fit(matrix, y, values, indices, response)
    correlated = _max_correlation(matrix, indices)
    return [{
        'spec': spec,
        'formula': describe(spec),
        'predictors': len(spec.predictors),
        'cv_rmse': float(fold_rmse[:, i].mean()),
        'cv_se': float(fold_rmse[:, i].std(ddof=1) / np.sqrt(len(fold_rmse))),
        'r2': full['r2'][i],
        'min_t': full['min_t'][i],
        'max_r': correlated[i],
        'qualifies': bool(full['min_t'][i] >= MIN_T and correlated[i] <= MAX_CORRELATION),
    } for i, (spec, _) in enumerate(batch)]


def _solved(matrix, y, indices):
    """Least-squares coefficients of each form (rows of `indices`) on the rows of `matrix`, batched."""
    gram, moment = matrix.T @ matrix, matrix.T @ y
    sub = gram[indices[:, :, None], indices[:, None, :]]
    return np.einsum('fij,fj->fi', np.linalg.pinv(sub), moment[indices])


def _predicted(matrix, coefficients, indices, response):
    return back_transformed(np.einsum('nfk,fk->fn', matrix[:, indices], coefficients), response)


def _factor(matrix, coefficients, indices, values, response):
    if response == 'NONE':
        return np.ones(len(indices))
    return values.sum() / _predicted(matrix, coefficients, indices, response).sum(axis=1)


def _full_fit(matrix, y, values, indices, response):
    n, k = len(y), indices.shape[1]
    coefficients = _solved(matrix, y, indices)
    residuals = y - np.einsum('nfk,fk->fn', matrix[:, indices], coefficients)
    variance = (residuals ** 2).sum(axis=1) / (n - k)
    sub = matrix.T @ matrix
    inverse = np.linalg.pinv(sub[indices[:, :, None], indices[:, None, :]])
    errors = np.sqrt(np.einsum('fii->fi', inverse) * variance[:, None])
    t = np.abs(coefficients / errors)[:, 1:]
    predicted = _predicted(matrix, coefficients, indices, response)
    predicted *= _factor(matrix, coefficients, indices, values, response)[:, None]
    total = np.sum((values - values.mean()) ** 2)
    return {'r2': (1 - ((predicted - values) ** 2).sum(axis=1) / total).tolist(), 'min_t': t.min(axis=1).tolist()}


def _max_correlation(matrix, indices):
    if indices.shape[1] < 3:
        return [0.0] * len(indices)
    r = np.abs(np.corrcoef(matrix[:, 1:], rowvar=False))
    predictors = indices[:, 1:] - 1
    pairs = [(a, b) for a in range(predictors.shape[1]) for b in range(a + 1, predictors.shape[1])]
    return np.max([r[predictors[:, a], predictors[:, b]] for a, b in pairs], axis=0).tolist()


def _chosen(scored):
    """The simplest qualifying form within one standard error of the best qualifying; the best overall without one."""
    qualifying = scored[scored['qualifies']]
    if qualifying.empty:
        return scored['spec'].iloc[0]
    best = qualifying.iloc[0]
    close = qualifying[qualifying['cv_rmse'] <= best['cv_rmse'] + best['cv_se']]
    return close.sort_values(['predictors', 'cv_rmse'], kind='stable')['spec'].iloc[0]


def _nested_cv_rmse(forms, matrix, values, groups, folds, seed):
    """Mean per-fold RMSE of the chosen form, the search rerun without each outer fold to choose and fit it."""
    outer = fold_numbers(groups, folds, seed)
    rmse = []
    for fold in np.unique(outer):
        withheld = outer == fold
        inner = fold_numbers(groups[~withheld], folds, seed)
        chosen = _chosen(_scored(forms, matrix[~withheld], values[~withheld], inner))
        indices = np.array([next(f[1] for f in forms if f[0] == chosen)])
        y = transformed(values[~withheld], chosen.response, 0.0)
        coefficients = _solved(matrix[~withheld], y, indices)
        factor = _factor(matrix[~withheld], coefficients, indices, values[~withheld], chosen.response)
        predicted = _predicted(matrix[withheld], coefficients, indices, chosen.response)[0] * factor[0]
        rmse.append(np.sqrt(np.mean((predicted - values[withheld]) ** 2)))
    return float(np.mean(rmse))
