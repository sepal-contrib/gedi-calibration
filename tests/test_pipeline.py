from pathlib import Path

import pandas as pd
import pytest

from component.scripts import pipeline
from component.scripts.pipeline import PlotColumns

PLOTS_CSV = 'data/synthetic_paraguay_nfi_plots.csv'


def test_guesses_the_plot_columns_from_common_names():
    columns = pipeline.guess_columns(['plot_id', 'longitude', 'latitude', 'year', 'agbd'])

    assert columns == PlotColumns('plot_id', 'longitude', 'latitude', 'year', 'agbd')


def test_leaves_unrecognised_columns_unset():
    columns = pipeline.guess_columns(['X', 'Y', 'carbon'])

    assert (columns.longitude, columns.latitude, columns.value, columns.year) == ('X', 'Y', None, None)


def test_reads_plots_under_standard_names_without_missing_values(tmp_path):
    path = tmp_path / 'plots.csv'
    pd.DataFrame({'id': ['a', 'b'], 'lon': [-60.0, -59.0], 'lat': [-22.0, -21.0], 'yr': [2019, 2020],
                  'biomass': [50.0, None]}).to_csv(path, index=False)

    plots = pipeline.read_plots(path, PlotColumns('id', 'lon', 'lat', 'yr', 'biomass'))

    assert list(plots.columns) == ['plot_id', 'longitude', 'latitude', 'year', 'value', 'group']
    assert plots['plot_id'].tolist() == ['a']


def test_each_plot_is_its_own_group_without_a_group_column(tmp_path):
    path = tmp_path / 'plots.csv'
    pd.DataFrame({'id': ['a', 'b'], 'lon': [-60.0, -59.0], 'lat': [-22.0, -21.0], 'agb': [50.0, 60.0]}).to_csv(path, index=False)

    plots = pipeline.read_plots(path, PlotColumns('id', 'lon', 'lat', None, 'agb'))

    assert plots['group'].tolist() == ['a', 'b']


def test_reads_subplots_with_the_plot_they_belong_to_as_their_group(tmp_path):
    path = tmp_path / 'subplots.csv'
    pd.DataFrame({'subplot_id': ['7A', '7B'], 'group': [7, 7], 'longitude': [105.0, 105.0],
                  'latitude': [16.0, 16.0005], 'agb_tha': [150.0, 50.0]}).to_csv(path, index=False)

    plots = pipeline.read_plots(path, pipeline.guess_columns(pipeline.read_columns(path)))

    assert plots[['plot_id', 'group', 'value']].values.tolist() == [['7A', 7, 150.0], ['7B', 7, 50.0]]


def test_reads_plots_without_a_year_or_id(tmp_path):
    path = tmp_path / 'plots.csv'
    pd.DataFrame({'lon': [-60.0, -59.0], 'lat': [-22.0, -21.0], 'agb': [50.0, 60.0]}).to_csv(path, index=False)

    plots = pipeline.read_plots(path, PlotColumns(None, 'lon', 'lat', None, 'agb'))

    assert plots['year'].isna().all()
    assert plots['plot_id'].tolist() == [1, 2]


def test_takes_the_year_of_a_date_column(tmp_path):
    path = tmp_path / 'plots.csv'
    pd.DataFrame({'lon': [-60.0], 'lat': [-22.0], 'date': ['2021-03-04'], 'agb': [50.0]}).to_csv(path, index=False)

    plots = pipeline.read_plots(path, PlotColumns(None, 'lon', 'lat', 'date', 'agb'))

    assert plots['year'].tolist() == [2021]


def test_reads_the_sample_plots():
    columns = pipeline.guess_columns(pipeline.read_columns(PLOTS_CSV))

    assert len(pipeline.read_plots(PLOTS_CSV, columns)) == 292


def test_keeps_one_cache_per_plot_set_and_product_combination(tmp_path):
    plots = pd.DataFrame({'longitude': [-60.0, -59.0], 'latitude': [-22.0, -21.0]})

    assert pipeline.near_plots_dir(tmp_path, plots, []) != pipeline.near_plots_dir(tmp_path, plots, ['l4a'])
    assert pipeline.near_plots_dir(tmp_path, plots, []) != pipeline.near_plots_dir(tmp_path, plots.head(1), [])


def test_samples_granules_from_every_year_in_turn():
    granules = [granule(2019, day) for day in range(1, 9)] + [granule(2023, 1), granule(2023, 2)]

    sampled = pipeline.sample_granules(granules, 4)

    assert sorted(Path(g).stem[9:13] for g in sampled) == ['2019', '2019', '2023', '2023']


def test_a_larger_sample_keeps_the_granules_of_a_smaller_one():
    granules = [granule(year, day) for year in (2019, 2020, 2021) for day in range(1, 6)]

    assert pipeline.sample_granules(granules, 6)[:3] == pipeline.sample_granules(granules, 3)


def test_reads_heights_once_per_granule_of_the_drawn_footprints(tmp_path):
    pipeline.record_granules(tmp_path, {'a': {'l2a': 'https://x/a.h5', 'l2b': None, 'l4a': 'https://x/a4.h5'},
                                        'b': {'l2a': 'https://x/b.h5', 'l2b': None, 'l4a': None}})
    drawn = pd.DataFrame({'granule': ['a', 'b', 'a'], 'shot_number': [1, 2, 3], 'beam': ['BEAM0000'] * 3,
                          'row': [10, 20, 30]})

    tasks = pipeline.height_tasks(drawn, tmp_path, read_l2b=False, read_l4a=True)

    assert sorted(tasks) == ['a', 'b']
    _, l2a, l2b, l4a, rows = tasks['a']
    assert (l2a, l2b, l4a, rows['shot_number'].tolist()) == ('https://x/a.h5', None, 'https://x/a4.h5', [1, 3])


def granule(year, day):
    return f'https://x/GEDI02_A_{year}{day:03d}000000_O00001_01_T00001_02_004_03_V003.h5'


@pytest.mark.parametrize('bounds, low, high', [((-60.6, -22.1, -60.5, -22.0), 100, 130)])
def test_measures_the_map_area_in_square_kilometres(bounds, low, high):
    assert low < pipeline.area_km2(bounds) < high
