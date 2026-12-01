"""Footprints to train the map on: a cluster sample of suitable shots, valued by the calibrated model."""
import numpy as np
import pandas as pd

FOOTPRINTS_PER_CLUSTER = 10
CELLS_PER_BLOCK = 4
SEED = 1


def cluster_sample(shots, cells, count, per_cluster=FOOTPRINTS_PER_CLUSTER, cells_per_block=CELLS_PER_BLOCK,
                   seed=SEED):
    """At most `count` shots in clusters of at most `per_cluster`; fewer where clusters hold fewer.

    A cluster is the shots of one year within one OlmoEarth chunk cell, 256 pixels (2.56 km) square: cells are drawn
    at random among those holding a suitable shot, a year at random among the cell's, and shots at random within that.
    Reading a cluster's embeddings is then one chunk read, where scattered footprints cost one each. `cells` holds
    each shot's zone, chunk_row and chunk_col (`embeddings.chunk_cells`).

    Each footprint carries its `cluster`, and the `block` of `cells_per_block` cells square it lies in, which spatial
    cross-validation of the map withholds whole."""
    rng = np.random.default_rng(seed)
    cell = pd.MultiIndex.from_frame(cells[['zone', 'chunk_row', 'chunk_col']]).factorize()[0]
    frame = pd.DataFrame({'cell': cell, 'year': shots['year'].to_numpy(), 'order': rng.random(len(shots))})

    cell_years = frame.groupby(['cell', 'year']).size().rename('shots').reset_index()
    clusters = cell_years.iloc[rng.permutation(len(cell_years))].drop_duplicates('cell')
    clusters = clusters.assign(taken=clusters['shots'].clip(upper=per_cluster))
    clusters = clusters[clusters['taken'].cumsum().shift(fill_value=0) < count]
    clusters = clusters.assign(cluster=np.arange(len(clusters)))

    members = frame.reset_index().merge(clusters[['cell', 'year', 'cluster']], on=['cell', 'year'])
    members = members[members.groupby('cluster')['order'].rank(method='first') <= per_cluster].head(count)
    block = cells.iloc[members['index']][['zone', 'chunk_row', 'chunk_col']].to_numpy() // [1, cells_per_block, cells_per_block]
    return shots.iloc[members['index']].assign(
        cluster=members['cluster'].to_numpy(),
        block=pd.MultiIndex.from_arrays(block.T).factorize()[0],
    ).reset_index(drop=True)


def valued(footprints, fit, extrapolation='drop'):
    """Footprints with `value` predicted by the fit, and `extrapolated` where a predictor lies outside the pairs'
    range. `extrapolation`: 'drop' leaves those out, 'clamp' bounds every prediction to the plot values' range, 'keep'
    leaves them as predicted."""
    if extrapolation not in ('drop', 'clamp', 'keep'):
        raise ValueError(f'Unknown extrapolation {extrapolation}, expected drop, clamp or keep')
    footprints = footprints.assign(value=fit.predict(footprints), extrapolated=fit.outside_calibration(footprints))
    if extrapolation == 'drop':
        return footprints[~footprints['extrapolated']].reset_index(drop=True)
    if extrapolation == 'clamp':
        return footprints.assign(value=footprints['value'].clip(*fit.value_range))
    return footprints
