"""The numbers behind the figures after Bullock et al. (2023): validation against GEDI L4A (their figure 2a), predicted
biomass over the footprints (2b), the plots and gridded biomass (3) and how well the paired shots represent the region
(4)."""
import math

import numpy as np
import pandas as pd

METRES_PER_DEGREE = 111_320
#: Bullock et al. average predictions in 6 km cells for their map.
GRID_KM = 6


def validation(pairs, fit):
    """Observed plot biomass against the local model's cross-validated prediction and against GEDI L4A at the paired
    shot where it was read, with each one's RMSE over the pairs it covers."""
    frame = pd.DataFrame({'observed': pairs['value'].to_numpy(), 'local': fit.cv_predictions})
    if 'agbd' in pairs:
        frame['l4a'] = pairs['agbd'].to_numpy()
    rmse = {name: _rmse(frame['observed'], frame[name]) for name in frame.columns[1:] if frame[name].notna().any()}
    return frame, rmse


def gridded_means(footprints, cell_km=GRID_KM):
    """Footprint biomass averaged in cells of about `cell_km`, as (lon edges, lat edges, means with NaN where a cell
    holds no footprint)."""
    lon, lat, value = (footprints[c].to_numpy(dtype=float) for c in ('longitude', 'latitude', 'value'))
    dlat = cell_km * 1000 / METRES_PER_DEGREE
    dlon = dlat / max(math.cos(math.radians(np.mean(lat))), 0.01)
    lon_edges = np.arange(lon.min(), lon.max() + dlon, dlon)
    lat_edges = np.arange(lat.min(), lat.max() + dlat, dlat)
    sums, _, _ = np.histogram2d(lat, lon, bins=[lat_edges, lon_edges], weights=value)
    counts, _, _ = np.histogram2d(lat, lon, bins=[lat_edges, lon_edges])
    with np.errstate(invalid='ignore'):
        return lon_edges, lat_edges, np.where(counts > 0, sums / counts, np.nan)


def representativeness(paired, population):
    """The two-sample Kolmogorov-Smirnov statistic and p-value between a metric at the paired shots and over the
    region's footprints, as Bullock et al. test their plots' representativeness."""
    from scipy.stats import ks_2samp
    paired, population = (np.asarray(v, dtype=float) for v in (paired, population))
    test = ks_2samp(paired[np.isfinite(paired)], population[np.isfinite(population)])
    return float(test.statistic), float(test.pvalue)


def ecdf(values):
    values = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    return values, np.arange(1, len(values) + 1) / len(values)


def _rmse(observed, predicted):
    kept = predicted.notna()
    return float(np.sqrt(np.mean((predicted[kept] - observed[kept]) ** 2)))
