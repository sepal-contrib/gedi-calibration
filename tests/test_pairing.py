import numpy as np
import pandas as pd

from component.scripts import sites
from component.scripts.pairing import MatchingRules, pair

METRE = 1 / 111_320


def test_pairs_each_plot_with_its_nearest_suitable_shot():
    plots = plot_table(plot())
    shots = shot_table(shot(north=150, rh91=10), shot(north=50, rh91=20), shot(north=250, rh91=30))

    pairs = pair(plots, shots)

    assert pairs['rh91'].tolist() == [20]
    assert 49 < pairs['distance'].iloc[0] < 51


def test_drops_plots_without_a_shot_within_the_distance():
    pairs = pair(plot_table(plot()), shot_table(shot(north=250)))

    assert pairs.empty


def test_skips_shots_whose_ground_elevation_differs_by_more_than_the_limit():
    shots = shot_table(shot(north=20, elevation=103, rh91=1), shot(north=100, elevation=101.5, rh91=2))

    pairs = pair(plot_table(plot(elevation=100)), shots)

    assert pairs['rh91'].tolist() == [2]


def test_ignores_elevation_when_no_limit_is_set():
    shots = shot_table(shot(north=20, elevation=150, rh91=1))

    pairs = pair(plot_table(plot(elevation=100)), shots, MatchingRules(max_elevation_difference=None))

    assert pairs['rh91'].tolist() == [1]


def test_skips_shots_with_loss_between_plot_and_shot_years_at_either_site():
    shots = shot_table(
        shot(north=10, year=2022, loss=2021, rh91=1),
        shot(north=20, year=2022, loss=2010, rh91=2),
    )

    pairs = pair(plot_table(plot(year=2019)), shots)

    assert pairs['rh91'].tolist() == [2]


def test_loss_at_the_plot_between_years_excludes_every_shot_after_it():
    shots = shot_table(shot(north=10, year=2022), shot(north=20, year=2019))

    pairs = pair(plot_table(plot(year=2019, loss=2020)), shots)

    assert pairs['shot_year'].tolist() == [2019]


def test_shots_outside_the_forest_mask_are_not_paired():
    shots = shot_table(shot(north=10, forest=False, rh91=1), shot(north=30, rh91=2))

    pairs = pair(plot_table(plot()), shots)

    assert pairs['rh91'].tolist() == [2]


def test_a_shot_goes_to_its_nearest_plot_and_the_other_plot_takes_its_next_shot():
    plots = plot_table(plot(plot_id='A', north=0), plot(plot_id='B', north=60))
    shots = shot_table(shot(north=40, rh91=1), shot(north=-50, rh91=2))

    pairs = pair(plots, shots)

    assert dict(zip(pairs['plot_id'], pairs['rh91'])) == {'B': 1, 'A': 2}


def test_without_one_to_one_matching_plots_may_share_a_shot():
    plots = plot_table(plot(plot_id='A', north=0), plot(plot_id='B', north=60))
    shots = shot_table(shot(north=40, rh91=1), shot(north=-50, rh91=2))

    pairs = pair(plots, shots, MatchingRules(one_to_one=False))

    assert dict(zip(pairs['plot_id'], pairs['rh91'])) == {'A': 1, 'B': 1}


def test_with_the_patch_rule_the_nearest_shot_in_the_plots_patch_is_paired(monkeypatch):
    shots = shot_table(shot(north=10, rh91=1), shot(north=40, rh91=2))
    in_patch = {-22.0 + 40 * METRE}
    monkeypatch.setattr(sites, 'same_patch', lambda plot, plot_xy, year, shot_xy, *rules: np.array(
        [lat in in_patch for lat in shot_xy[:, 1]]))

    pairs = pair(plot_table(plot()), shots, MatchingRules(same_patch=True))

    assert pairs['rh91'].tolist() == [2]


def test_a_patch_holds_the_forest_pixels_joined_by_an_edge_or_a_corner():
    forest = np.array([
        [1, 1, 0, 0, 0],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 0, 1],
    ], dtype=bool)

    assert sites.connected(forest, (0, 0), [(1, 2), (1, 4), (2, 4), (5, 5)]).tolist() == [True, False, False, False]


def test_a_plot_outside_forest_pairs_only_within_its_own_patch_of_non_forest():
    forest = np.array([
        [0, 0, 1, 0],
        [1, 1, 1, 0],
        [0, 0, 1, 0],
    ], dtype=bool)

    assert sites.connected(forest, (0, 0), [(0, 1), (1, 1), (0, 3)]).tolist() == [True, False, False]


def plot(north=0, year=2020, elevation=100.0, loss=0, forest=True, plot_id='P1'):
    return {'plot_id': plot_id,'longitude': -60.0, 'latitude': -22.0 + north * METRE, 'year': year, 'value': 50.0,
            'plot_elevation': elevation, 'plot_loss': loss, 'plot_forest': forest}


def shot(north=0, year=2020, elevation=100.0, loss=0, forest=True, rh91=10.0):
    return {'longitude': -60.0, 'latitude': -22.0 + north * METRE, 'year': year, 'rh5': -1.0, 'rh45': 4.0,
            'rh91': rh91, 'shot_elevation': elevation, 'shot_loss': loss, 'shot_forest': forest}


def plot_table(*rows):
    return pd.DataFrame(rows)


def shot_table(*rows):
    return pd.DataFrame(rows)
