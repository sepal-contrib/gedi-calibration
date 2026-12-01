import numpy as np
import pandas as pd
import pytest

from component.scripts.footprints import cluster_sample, valued
from component.scripts.model import fit
from tests.test_model import bullock_pairs


def test_draws_the_count_in_clusters_of_one_cell_and_one_year():
    shots, cells = shots_in_cells(cells=200, per_cell=30, years=(2020, 2021, 2022))

    footprints = cluster_sample(shots, cells, count=500, per_cluster=10)

    assert len(footprints) == 500
    assert footprints['shot_number'].is_unique
    per_cluster = footprints.groupby('cluster').agg(cells=('cell', 'nunique'), years=('year', 'nunique'), n=('cell', 'size'))
    assert (per_cluster['cells'] == 1).all() and (per_cluster['years'] == 1).all()
    assert per_cluster['n'].max() <= 10
    assert footprints['cell'].nunique() == footprints['cluster'].nunique()


def test_yields_fewer_where_clusters_hold_fewer_shots():
    shots, cells = shots_in_cells(cells=20, per_cell=3, years=(2020,))

    footprints = cluster_sample(shots, cells, count=1000, per_cluster=10)

    assert len(footprints) == 60


def test_blocks_group_neighbouring_cells():
    shots, cells = shots_in_cells(cells=64, per_cell=5, years=(2020,))

    footprints = cluster_sample(shots, cells, count=320, per_cluster=5, cells_per_block=4)

    assert footprints['block'].nunique() == 4


@pytest.mark.parametrize('extrapolation, expected', [('drop', 1), ('clamp', 2), ('keep', 2)])
def test_handles_footprints_taller_than_any_plot_as_asked(extrapolation, expected):
    pairs = bullock_pairs(n=300, noise=1.5)
    result = fit(pairs)
    footprints = pd.DataFrame({'rh5': [0.0, -3.0], 'rh45': [5.0, 40.0], 'rh91': [10.0, 60.0]})

    out = valued(footprints, result, extrapolation)

    assert len(out) == expected
    if extrapolation == 'clamp':
        assert out['value'].max() <= pairs['value'].max()
    if extrapolation == 'keep':
        assert out['value'].max() > pairs['value'].max()


def shots_in_cells(cells, per_cell, years):
    """Shots spread over an 8-wide grid of chunk cells, each cell holding `per_cell` shots of every year."""
    cell = np.repeat(np.arange(cells), per_cell * len(years))
    shots = pd.DataFrame({
        'shot_number': np.arange(len(cell)),
        'cell': cell,
        'year': np.tile(np.repeat(years, per_cell), cells),
    })
    return shots, pd.DataFrame({'zone': 21, 'chunk_row': cell // 8, 'chunk_col': cell % 8})
