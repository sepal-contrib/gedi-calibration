import numpy as np
import pandas as pd

from component.scripts import model_search
from component.scripts.model import BULLOCK_MODEL, ModelSpec, Predictor
from component.scripts.pairing import MatchingRules
from component.scripts.pipeline import Calibration, CalibrationRequest, refitted
from component.scripts.shots import ShotFilter
from tests.test_model import bullock_pairs


def test_suggests_the_single_metric_that_drives_biomass():
    pairs = height_pairs(n=300)
    pairs['value'] = (2 + 0.4 * pairs['rh50'] + np.random.default_rng(1).normal(0, 0.3, len(pairs))) ** 2

    search = model_search.search(pairs, max_predictors=2)

    assert [p.band for p in search.chosen.predictors] == ['rh50']
    assert search.chosen.response == 'SQRT'


def test_nested_cross_validation_shows_the_optimism_of_picking_the_best_of_many():
    pairs = height_pairs(n=150)
    pairs['value'] = np.random.default_rng(2).uniform(0, 200, len(pairs))

    search = model_search.search(pairs, max_predictors=2)

    assert search.nested_cv_rmse > search.candidates['cv_rmse'].iloc[0]


def test_the_form_in_use_is_always_compared():
    pairs = bullock_pairs(n=200, noise=1.5).assign(rh98=lambda p: p['rh91'] + 1)

    search = model_search.search(pairs, BULLOCK_MODEL, max_predictors=1)

    assert BULLOCK_MODEL in set(search.candidates['spec'])


def test_a_logged_response_is_not_compared_when_a_plot_has_no_biomass():
    pairs = height_pairs(n=120)
    pairs['value'] = np.where(np.arange(len(pairs)) == 0, 0.0, pairs['rh50'] * 5)

    search = model_search.search(pairs, max_predictors=1)

    assert 'LOG' not in {spec.response for spec in search.candidates['spec']}


def test_using_a_form_refits_it_to_the_same_pairs_and_keeps_the_search():
    pairs = bullock_pairs(n=200, noise=1.5)
    search = model_search.search(pairs, BULLOCK_MODEL, max_predictors=1)
    calibration = Calibration(request=calibration_request(), shot_table=None, pairs=pairs, candidates=0, fit=None,
                              search=search)
    spec = ModelSpec(predictors=(Predictor('rh91', 'SQRT'),))

    result = refitted(calibration, spec)

    assert result.fit.spec == spec and result.request.spec == spec
    assert result.fit.pairs == len(pairs) and result.search is search


def height_pairs(n, seed=0):
    """Pairs whose candidate heights vary independently, so one metric's effect cannot pass for another's."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({band: rng.uniform(1, 30, n) for band in model_search.HEIGHT_BANDS})


def calibration_request():
    return CalibrationRequest(plots=None, region=None, near_dir=None, shot_filter=ShotFilter(), rules=MatchingRules(),
                              spec=BULLOCK_MODEL)
