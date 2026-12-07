import numpy as np
import pandas as pd
import pytest

from component.scripts.model import BULLOCK_COEFFICIENTS, FOLDS, ModelSpec, Predictor, TooFewPairs, fit, fold_numbers


def test_recovers_bullock_coefficients_from_values_his_model_generates():
    pairs = bullock_pairs(n=4000, noise=0.5)

    result = fit(pairs)

    assert result.coefficients == pytest.approx(BULLOCK_COEFFICIENTS, rel=0.15)


def test_applies_the_100_m_offset_to_untransformed_relative_heights():
    shot = pd.DataFrame({'rh5': [-2.0], 'rh45': [3.0], 'rh91': [8.0], 'value': [0.0]})
    result = fit(bullock_pairs(n=4000, noise=0.01))

    predicted = result.predict(shot)[0]

    expected_root = -64.32 - 0.82 * 98 + 6.45 * np.sqrt(103) + 8.40 * np.sqrt(108)
    assert predicted == pytest.approx(expected_root ** 2, rel=0.05)


def test_square_root_predictions_are_clamped_at_zero_before_squaring():
    pairs = bullock_pairs(n=500, noise=1.0)
    result = fit(pairs)
    impossible = pd.DataFrame({'rh5': [60.0], 'rh45': [0.0], 'rh91': [0.0]})

    assert result.predict(impossible)[0] == 0


def test_correction_factor_matches_observed_and_predicted_totals():
    pairs = bullock_pairs(n=500, noise=2.0)

    result = fit(pairs)

    assert result.predict(pairs).sum() == pytest.approx(pairs['value'].sum())


def test_untransformed_response_has_no_correction():
    spec = ModelSpec(response='NONE', predictors=(Predictor('rh91', 'NONE'),))

    result = fit(bullock_pairs(n=200, noise=1.0), spec)

    assert result.correction_factor == 1


def test_reports_transformed_and_back_transformed_fit_and_cross_validation():
    result = fit(bullock_pairs(n=300, noise=1.5))

    assert 0 < result.r2 < 1 and 0 < result.r2_transformed < 1
    assert result.rmse > 0
    assert result.cv_rmse >= result.rmse * 0.9
    assert [c['predictors'] for c in result.correlations] == [('rh5', 'rh45'), ('rh5', 'rh91'), ('rh45', 'rh91')]


def test_cross_validation_puts_every_pair_of_a_group_in_one_fold():
    groups = np.repeat(np.arange(30), 4)

    folds = fold_numbers(groups)

    assert all(len(set(folds[groups == g])) == 1 for g in range(30))
    assert len(set(folds)) == FOLDS


def test_reports_how_many_groups_cross_validation_withheld():
    pairs = bullock_pairs(n=120, noise=1.5).assign(group=np.repeat(np.arange(30), 4))

    assert fit(pairs).cv_groups == 30
    assert fit(pairs.drop(columns='group')).cv_groups == 120


def test_refuses_fewer_pairs_than_coefficients_and_two():
    with pytest.raises(TooFewPairs):
        fit(bullock_pairs(n=5, noise=1.0))


def test_screening_flags_collinear_predictors_and_close_percentiles():
    pairs = bullock_pairs(n=300, noise=1.5).assign(rh90=lambda p: p['rh91'] - 0.01)
    spec = ModelSpec(predictors=(Predictor('rh90', 'SQRT'), Predictor('rh91', 'SQRT')))

    screening = fit(pairs, spec).screening()

    assert not screening['spacing']
    assert screening['collinear_pairs'] == [('rh90', 'rh91')]


def test_flags_footprints_with_predictors_outside_the_pairs_range():
    pairs = bullock_pairs(n=300, noise=1.5)
    result = fit(pairs)
    footprints = pd.DataFrame({'rh5': [0.0, 0.0], 'rh45': [5.0, 5.0], 'rh91': [10.0, pairs['rh91'].max() + 5]})

    assert list(result.outside_calibration(footprints)) == [False, True]


def bullock_pairs(n, noise, seed=0):
    rng = np.random.default_rng(seed)
    rh91 = rng.uniform(3, 25, n)
    rh45 = rh91 * rng.uniform(0.2, 0.7, n)
    rh5 = rng.uniform(-4, 1, n)
    x = np.column_stack([np.ones(n), rh5 + 100, np.sqrt(rh45 + 100), np.sqrt(rh91 + 100)])
    root = x @ BULLOCK_COEFFICIENTS + rng.normal(0, noise, n)
    return pd.DataFrame({'rh5': rh5, 'rh45': rh45, 'rh91': rh91, 'value': np.maximum(root, 0) ** 2})
