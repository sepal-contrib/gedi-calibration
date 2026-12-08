import numpy as np
import pandas as pd
import pytest

from component.scripts import figures
from component.scripts.model import fit
from tests.test_model import bullock_pairs


def test_validation_scores_the_cross_validated_local_model_and_l4a_on_the_same_pairs():
    pairs = bullock_pairs(n=200, noise=1.5)
    pairs['agbd'] = pairs['value'] * 0.5
    fitted = fit(pairs)

    _, rmse = figures.validation(pairs, fitted)

    assert rmse['local'] == pytest.approx(np.sqrt(np.mean((fitted.cv_predictions - pairs['value']) ** 2)))
    assert rmse['l4a'] == pytest.approx(np.sqrt(np.mean((pairs['value'] * 0.5) ** 2)))
    assert rmse['local'] > fitted.rmse * 0.9


def test_validation_leaves_l4a_out_when_it_was_not_read():
    pairs = bullock_pairs(n=200, noise=1.5)

    _, rmse = figures.validation(pairs, fit(pairs))

    assert list(rmse) == ['local']


def test_cross_validated_predictions_come_from_models_fitted_without_the_pair():
    pairs = bullock_pairs(n=100, noise=1.0)
    outlier = pairs.index[0]
    pairs.loc[outlier, 'value'] = 5000.0

    fitted = fit(pairs)

    assert abs(fitted.cv_predictions[outlier] - 5000) > abs(fitted.predict(pairs)[outlier] - 5000)


def test_gridded_means_average_the_footprints_in_each_cell_and_leave_empty_cells_blank():
    km = 1 / figures.METRES_PER_DEGREE * 1000
    footprints = pd.DataFrame({'longitude': [0.0001, 0.0002, 0.0001 + 6 * km * 2.5],
                               'latitude': [0.0001, 0.0002, 0.0001],
                               'value': [10.0, 30.0, 50.0]})

    _, _, means = figures.gridded_means(footprints)

    assert means[0, 0] == 20 and means[0, -1] == 50 and np.isnan(means[0, 1])


def test_representativeness_tells_a_biased_sample_from_one_drawn_alike():
    rng = np.random.default_rng(0)
    region = rng.uniform(0, 30, 2000)

    alike, _ = figures.representativeness(rng.uniform(0, 30, 200), region)
    tall, p = figures.representativeness(rng.uniform(20, 30, 200), region)

    assert alike < 0.15 and tall > 0.5 and p < 0.001
