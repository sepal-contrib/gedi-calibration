"""Bullock's biomass model: ordinary least squares of a transformed plot value on transformed GEDI metrics.

Relative heights are offset by 100 m whatever their transform, as Bullock and GEDI L4A offset them, so published
coefficients apply as they stand. A square-root response is back-transformed by clamping at 0 and squaring, then
multiplied by Snowdon's ratio correction, sum(observed) / sum(back-transformed prediction) over the pairs.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRANSFORMS = ('NONE', 'SQRT', 'LOG')
RH_OFFSET = 100.0
FOLDS = 10
SEED = 1
MAX_CORRELATION = 0.9
MIN_T = 2.0


@dataclass(frozen=True)
class Predictor:
    band: str
    transform: str = 'NONE'

    @property
    def offset(self):
        return RH_OFFSET if self.band.startswith('rh') else 0.0

    @property
    def percentile(self):
        return int(self.band[2:]) if self.band.startswith('rh') else None


@dataclass(frozen=True)
class ModelSpec:
    response: str = 'SQRT'
    predictors: tuple = (Predictor('rh5', 'NONE'), Predictor('rh45', 'SQRT'), Predictor('rh91', 'SQRT'))

    @property
    def columns(self):
        return ['constant', *(p.band for p in self.predictors)]


BULLOCK_MODEL = ModelSpec()
BULLOCK_COEFFICIENTS = np.array([-64.32, -0.82, 6.45, 8.40])
BULLOCK_STANDARD_ERRORS = np.array([12.67, 0.152, 2.495, 1.45])


class TooFewPairs(ValueError):
    pass


@dataclass
class Fit:
    spec: ModelSpec
    coefficients: np.ndarray
    standard_errors: np.ndarray
    correction_factor: float
    pairs: int
    r2_transformed: float
    r2: float
    rmse: float
    cv_rmse: float = np.nan
    cv_groups: int = 0
    cv_predictions: np.ndarray = None
    correlations: list = field(default_factory=list)
    predictor_ranges: dict = field(default_factory=dict)
    value_range: tuple = (np.nan, np.nan)

    @property
    def t_values(self):
        return self.coefficients / self.standard_errors

    def predict(self, frame):
        """Back-transformed, corrected predictions for rows carrying the predictors' bands."""
        x = design_matrix(frame, self.spec)
        return back_transformed(x @ self.coefficients, self.spec.response) * self.correction_factor

    def outside_calibration(self, frame):
        """Rows with any predictor outside the range the pairs covered: what GEDI L4A's predictor_limit_flag marks."""
        outside = np.zeros(len(frame), dtype=bool)
        for band, (low, high) in self.predictor_ranges.items():
            values = np.asarray(frame[band], dtype=float)
            outside |= (values < low) | (values > high)
        return outside

    def screening(self):
        """Bullock's screening rules, each with whether this fit passes it: relative heights at least 20
        percentiles apart (spacing), |r| at most MAX_CORRELATION between predictors (collinearity), every coefficient's
        |t| at least MIN_T (significance); and the predictor pairs and coefficients failing the last two."""
        percentiles = sorted(p.percentile for p in self.spec.predictors if p.percentile is not None)
        spaced = all(b - a >= 20 for a, b in zip(percentiles, percentiles[1:]))
        collinear = [c for c in self.correlations if abs(c['r']) > MAX_CORRELATION]
        weak = [name for name, t in zip(self.spec.columns, self.t_values) if abs(t) < MIN_T]
        return {
            'spacing': spaced,
            'collinearity': not collinear,
            'significance': not weak,
            'collinear_pairs': [tuple(c['predictors']) for c in collinear],
            'weak_coefficients': weak,
        }


def fit(pairs, spec=BULLOCK_MODEL, value_column='value', folds=FOLDS, seed=SEED):
    """Fit `spec` to pairs carrying the plot value and each predictor's band. Pairs whose transformed values are not
    finite are left out. Refuses with fewer pairs than coefficients and two.

    Pairs sharing a `group`, such as the subplots of one plot, are withheld together in cross-validation; without
    that column each pair is its own group."""
    x = design_matrix(pairs, spec)
    y = transformed(np.asarray(pairs[value_column], dtype=float), spec.response, 0.0)
    values = np.asarray(pairs[value_column], dtype=float)
    groups = pairs['group'].to_numpy() if 'group' in pairs else np.arange(len(pairs))
    finite = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y, values, groups = x[finite], y[finite], values[finite], groups[finite]
    if len(y) < x.shape[1] + 2:
        raise TooFewPairs(f'{len(y)} pairs, too few to fit {x.shape[1]} coefficients (at least {x.shape[1] + 2} needed)')
    solved = _solved(x, y, values, spec.response)
    kept = pairs[finite]
    fold_of = fold_numbers(groups, folds, seed)
    cv_predictions = np.full(len(pairs), np.nan)
    cv_predictions[finite] = out_of_fold_predictions(x, y, values, spec.response, fold_of)
    return Fit(
        spec=spec,
        pairs=len(y),
        cv_rmse=_mean_fold_rmse(cv_predictions[finite], values, fold_of),
        cv_groups=len(pd.unique(groups)),
        cv_predictions=cv_predictions,
        correlations=correlations(x, spec),
        predictor_ranges={p.band: (float(kept[p.band].min()), float(kept[p.band].max())) for p in spec.predictors},
        value_range=(float(values.min()), float(values.max())),
        **solved,
    )


def design_matrix(frame, spec):
    columns = [np.ones(len(frame))]
    for p in spec.predictors:
        columns.append(transformed(np.asarray(frame[p.band], dtype=float), p.transform, p.offset))
    return np.column_stack(columns)


def transformed(values, transform, offset):
    shifted = np.asarray(values, dtype=float) + offset
    with np.errstate(invalid='ignore', divide='ignore'):
        if transform == 'SQRT':
            return np.sqrt(shifted)
        if transform == 'LOG':
            return np.log(shifted)
    if transform != 'NONE':
        raise ValueError(f'Unknown transform {transform}, expected one of {TRANSFORMS}')
    return shifted


def back_transformed(predictions, response):
    if response == 'SQRT':
        return np.maximum(predictions, 0) ** 2
    if response == 'LOG':
        return np.exp(predictions)
    return predictions


def correction_factor(values, back_transformed_predictions, response):
    return 1.0 if response == 'NONE' else float(values.sum() / back_transformed_predictions.sum())


def cross_validated_rmse(x, y, values, response, folds=FOLDS, seed=SEED, groups=None):
    """Mean of per-fold RMSEs of back-transformed predictions, the model and its correction factor refitted without
    each fold, as Bullock cross-validates, with each of `groups` in one fold."""
    fold_of = fold_numbers(np.arange(len(y)) if groups is None else groups, folds, seed)
    return _mean_fold_rmse(out_of_fold_predictions(x, y, values, response, fold_of), values, fold_of)


def out_of_fold_predictions(x, y, values, response, fold_of):
    """Each row's back-transformed, corrected prediction by the model and correction factor refitted without its
    fold."""
    predictions = np.full(len(y), np.nan)
    for fold in np.unique(fold_of):
        withheld = fold_of == fold
        coefficients = np.linalg.lstsq(x[~withheld], y[~withheld], rcond=None)[0]
        kept = back_transformed(x[~withheld] @ coefficients, response)
        factor = correction_factor(values[~withheld], kept, response)
        predictions[withheld] = back_transformed(x[withheld] @ coefficients, response) * factor
    return predictions


def _mean_fold_rmse(predictions, values, fold_of):
    return float(np.mean([np.sqrt(np.mean((predictions[fold_of == f] - values[fold_of == f]) ** 2))
                          for f in np.unique(fold_of)]))


def fold_numbers(groups, folds=FOLDS, seed=SEED):
    """Each row's cross-validation fold: the groups dealt at random across the folds, every row of a group in the
    same one."""
    _, group_of = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return (np.random.default_rng(seed).permutation(group_of.max() + 1) % folds)[group_of]


def correlations(x, spec):
    """Pearson's r of each pair of transformed predictors."""
    r = np.corrcoef(x[:, 1:], rowvar=False) if x.shape[1] > 2 else np.ones((1, 1))
    bands = [p.band for p in spec.predictors]
    return [
        {'predictors': (bands[i], bands[j]), 'r': float(r[i, j])}
        for i in range(len(bands)) for j in range(i + 1, len(bands))
    ]


def _solved(x, y, values, response):
    n, k = x.shape
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ coefficients
    variance = residuals @ residuals / (n - k)
    standard_errors = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * variance)
    predictions = back_transformed(x @ coefficients, response)
    factor = correction_factor(values, predictions, response)
    errors = predictions * factor - values
    return {
        'coefficients': coefficients,
        'standard_errors': standard_errors,
        'correction_factor': factor,
        'r2_transformed': float(1 - residuals @ residuals / np.sum((y - y.mean()) ** 2)),
        'r2': float(1 - errors @ errors / np.sum((values - values.mean()) ** 2)),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
    }
