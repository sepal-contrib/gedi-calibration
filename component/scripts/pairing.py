"""Pairing each plot with the nearest GEDI shot meeting Bullock's rules (Bullock et al. 2023, section 2.3)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from . import sites

EARTH_RADIUS = 6_371_008.8
FIRST_LOSS_YEAR = 2001


@dataclass(frozen=True)
class MatchingRules:
    max_distance: float = 200.0                 # metres from the plot centre
    max_elevation_difference: float = 2.0       # metres between GLO-30 at plot and shot; None to ignore
    undisturbed: bool = True                    # no Hansen loss between the plot's and the shot's year
    forest_mask: str = None                     # raster path or URL; both plot and shot in its forest
    same_patch: bool = False                    # plot and shot in one patch of forest, or of non-forest (Bullock)
    patch_cover: float = 30.0                   # Hansen 2000 tree cover (%) counted as forest, without a mask
    one_to_one: bool = True                     # each shot paired with at most one plot, the nearest


def shots_near(plots, shots, radius):
    """The shots within `radius` metres of any plot."""
    tree = BallTree(_radians(shots), metric='haversine')
    near = tree.query_radius(_radians(plots), r=radius / EARTH_RADIUS)
    return shots.iloc[np.unique(np.concatenate(near))] if len(near) else shots.iloc[:0]


def with_site(frame, prefix, forest_mask=None):
    """The frame with GLO-30 elevation, Hansen loss year and forest membership at each point, as <prefix>_elevation,
    <prefix>_loss and <prefix>_forest."""
    lon, lat = frame['longitude'].to_numpy(), frame['latitude'].to_numpy()
    return frame.assign(**{
        f'{prefix}_elevation': sites.elevation(lon, lat),
        f'{prefix}_loss': sites.loss_year(lon, lat),
        f'{prefix}_forest': sites.in_forest(lon, lat, forest_mask),
    })


def pair(plots, shots, rules=MatchingRules()):
    """Each plot with the nearest shot meeting every rule: plot columns, then the shot's columns prefixed `shot_`
    where they clash, and `distance` in metres. Plots without one are left out. One to one, a shot nearest to several
    plots goes to the closest, and the others take their next nearest.

    Plots carry longitude, latitude, year, plot_elevation, plot_loss and plot_forest; shots carry longitude,
    latitude, year, shot_elevation, shot_loss and shot_forest (see `with_site`)."""
    plots = plots[plots['plot_forest'] & plots['plot_elevation'].notna()].reset_index(drop=True)
    shots = shots[shots['shot_forest']].reset_index(drop=True)
    if plots.empty or shots.empty:
        return _empty_pairs(plots, shots)
    tree = BallTree(_radians(shots), metric='haversine')
    indices, distances = tree.query_radius(_radians(plots), r=rules.max_distance / EARTH_RADIUS,
                                           return_distance=True, sort_results=True)
    candidates = pd.DataFrame({
        'plot': np.repeat(np.arange(len(plots)), [len(i) for i in indices]),
        'shot': np.concatenate(indices).astype(int),
        'distance': np.concatenate(distances) * EARTH_RADIUS,
    })
    plot_rows, shot_rows = plots.iloc[candidates['plot']], shots.iloc[candidates['shot']]
    eligible = np.ones(len(candidates), dtype=bool)
    if rules.max_elevation_difference is not None:
        difference = np.abs(shot_rows['shot_elevation'].to_numpy() - plot_rows['plot_elevation'].to_numpy())
        eligible &= difference <= rules.max_elevation_difference
    if rules.undisturbed:
        plot_year = plot_rows['year'].fillna(FIRST_LOSS_YEAR).to_numpy()
        eligible &= ~sites.disturbed(plot_year, shot_rows['year'].to_numpy(),
                                     plot_rows['plot_loss'].to_numpy(), shot_rows['shot_loss'].to_numpy())
    if rules.same_patch and eligible.any():
        kept = np.flatnonzero(eligible)
        plot_year = plot_rows['year'].fillna(FIRST_LOSS_YEAR).to_numpy()[kept]
        eligible[kept] = sites.same_patch(
            candidates['plot'].to_numpy()[kept], _xy(plot_rows)[kept], plot_year, _xy(shot_rows)[kept],
            rules.max_distance, rules.patch_cover, rules.forest_mask)
    kept = candidates[eligible]
    nearest = _one_to_one(kept) if rules.one_to_one else kept.sort_values(['plot', 'distance']).drop_duplicates('plot')
    nearest = nearest.sort_values('plot')
    return pd.concat([
        plots.iloc[nearest['plot']].reset_index(drop=True),
        shots.iloc[nearest['shot']].add_prefix('shot_').rename(columns=_unprefixed(shots)).reset_index(drop=True),
        nearest[['distance']].reset_index(drop=True),
    ], axis=1)


def _one_to_one(candidates):
    """Candidates taken shortest first, each kept unless its plot or its shot is already paired."""
    paired_plots, paired_shots, kept = set(), set(), []
    for row in candidates.sort_values('distance', kind='stable').itertuples():
        if row.plot not in paired_plots and row.shot not in paired_shots:
            paired_plots.add(row.plot)
            paired_shots.add(row.shot)
            kept.append(row.Index)
    return candidates.loc[kept]


def _unprefixed(shots):
    """Shot columns already named shot_* keep their name; predictor columns (rh*, cover, ...) keep theirs too, so the
    model reads them from the pairs as from footprints."""
    keep = [c for c in shots.columns if c.startswith('shot_') or c.startswith('rh') or c in ('cover', 'pai', 'fhd_normal', 'agbd')]
    return {f'shot_{c}': c for c in keep}


def _empty_pairs(plots, shots):
    return pd.concat([plots.iloc[:0], shots.iloc[:0].add_prefix('shot_').rename(columns=_unprefixed(shots))], axis=1)


def _xy(frame):
    return frame[['longitude', 'latitude']].to_numpy()


def _radians(frame):
    return np.radians(frame[['latitude', 'longitude']].to_numpy())
