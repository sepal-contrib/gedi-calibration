"""Geostatistical model-based estimation of biomass (Hunka et al. 2025): the plots' biomass against covariate maps,
with the intercept and coefficients varying in space, fitted with R-INLA by gmb.R; then each area's mean biomass with
its posterior SD, from a prediction grid.

It needs only the plots and the region, not GEDI shots. Its covariates must be made independently of the plots, so
the app's own OlmoEarth map, trained on footprints calibrated with these plots, must not be one.
"""
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import covariates
from .covariates import Source

EQUAL_AREA = 'EPSG:6933'
R_SCRIPT = Path(__file__).with_name('gmb.R')
R_PACKAGES = ('INLA', 'fmesher', 'sn', 'sf', 'jsonlite', 'Matrix')
R_REPOSITORIES = {'CRAN': 'https://cloud.r-project.org', 'INLA': 'https://inla.r-inla-download.org/R/stable'}
# Hunka & May's PC priors: P(range < prior range) = 0.01; P(SD > 60) = 0.01 for the intercept's field, on the
# square-root scale; P(SD > 1) = 0.5 for each coefficient's field, per unit of its covariate.
PRIOR_INTERCEPT = (60, 0.01)
PRIOR_SLOPE = (1, 0.5)
COVARIATES = ('biomass', 'height')
DEFAULT_BIOMASS = Source('cci', year=2020)
DEFAULT_HEIGHT = Source('glad')
MAX_GRID_POINTS = 2_000_000
# Covariate maps are cropped beyond the region's box, so a plot on its edge has its whole disc.
CROP_PADDING_DEGREES = 0.01
POLL_SECONDS = 1
LOG_LINES = 20


class Cancelled(Exception):
    pass


class TooManyPoints(Exception):
    def __init__(self, points):
        super().__init__(points)
        self.points = points


@dataclass(frozen=True)
class ModelSettings:
    biomass: Source = DEFAULT_BIOMASS
    height: Source = DEFAULT_HEIGHT
    max_edge_km: float = 10
    prior_range_km: float = 30
    varying: bool = True
    holdout: float = 0.1
    samples: int = 250
    seed: int = 1

    def sources(self):
        return dict(zip(COVARIATES, (self.biomass, self.height)))


@dataclass(frozen=True)
class FitRequest:
    plots: pd.DataFrame = field(compare=False)
    region: object = field(compare=False)
    settings: ModelSettings
    work_dir: Path


@dataclass
class GeostatisticalFit:
    request: FitRequest
    directory: Path
    rasters: dict
    plots: pd.DataFrame
    dropped: int
    summary: dict


@dataclass(frozen=True)
class AreaRequest:
    areas_path: str
    name_column: str
    cell_km: float
    forest_mask: str
    output_dir: Path


@dataclass
class AreaEstimate:
    areas: pd.DataFrame
    mean_path: Path
    sd_path: Path
    points: int
    without_covariates: int


def missing_r_packages():
    """The R packages the model needs that are not installed; None when R itself is not."""
    if shutil.which('Rscript') is None:
        return None
    script = (f'{_USER_LIBRARY} cat(Filter(function(p) !length(find.package(p, quiet = TRUE)), '
              f'c({_r_strings(R_PACKAGES)})), sep = "\\n")')
    result = subprocess.run(['Rscript', '-e', script], capture_output=True, text=True, check=True)
    return result.stdout.split()


def install_r_packages(packages, log_path, stop=None):
    """Install the packages into the user's R library, created if need be."""
    repositories = ', '.join(f'{name} = "{url}"' for name, url in R_REPOSITORIES.items())
    script = ('lib <- path.expand(Sys.getenv("R_LIBS_USER")); dir.create(lib, recursive = TRUE, showWarnings = FALSE); '
              f'install.packages(c({_r_strings(packages)}), lib = lib, repos = c({repositories}), Ncpus = 4); '
              f'{_USER_LIBRARY} missing <- Filter(function(p) !length(find.package(p, quiet = TRUE)), '
              f'c({_r_strings(packages)})); if (length(missing)) stop("Not installed: ", toString(missing))')
    _run(['Rscript', '-e', script], log_path, stop)


def fit(request, stop=None):
    """Covariates read at the plots, then the model fitted with a share of the plots held out to score it."""
    settings = request.settings
    bounds = _padded(request.region.bounds)
    rasters = {name: covariates.local_raster(source, bounds, Path(request.work_dir) / 'covariates')
               for name, source in settings.sources().items()}
    plots = request.plots[['plot_id', 'longitude', 'latitude', 'value']].copy()
    for name, path in rasters.items():
        source = settings.sources()[name]
        plots[name] = covariates.values_at(path, plots['longitude'], plots['latitude'],
                                           valid_max=source.valid_max, valid_min=source.valid_min)
    complete = plots[list(COVARIATES)].notna().all(axis=1)
    plots = plots[complete].reset_index(drop=True)
    plots['holdout'] = _held_out(len(plots), settings.holdout, settings.seed)
    x, y = _projected(plots['longitude'], plots['latitude'])

    directory = Path(request.work_dir) / 'geostatistics'
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'x': x, 'y': y, 'agbd': plots['value'], **{n: plots[n] for n in COVARIATES},
                  'holdout': plots['holdout'].astype(int)}).to_csv(directory / 'plots.csv', index=False)
    boundary = gpd.GeoSeries([request.region], crs=4326).to_crs(EQUAL_AREA).simplify(settings.max_edge_km * 250)
    (directory / 'boundary.wkt').write_text(boundary.iloc[0].wkt + '\n')
    _write_settings(directory, settings, covariates=list(COVARIATES), varying=settings.varying,
                    max_edge=settings.max_edge_km * 1000, prior_range=settings.prior_range_km * 1000,
                    prior_intercept=PRIOR_INTERCEPT, prior_slope=PRIOR_SLOPE)
    _run(['Rscript', str(R_SCRIPT), 'fit', str(directory)], directory / 'fit.log', stop)
    summary = json.loads((directory / 'fit.json').read_text())
    return GeostatisticalFit(request, directory, rasters, _with_holdout_predictions(plots, summary),
                             int((~complete).sum()), summary)


def estimate(fitted, request, stop=None):
    """Each area's mean biomass and its SD over a grid of `cell_km`, in forest where a mask is given, with maps of
    the mean and SD at the grid's points. Areas default to the region."""
    areas = _areas(fitted.request.region, request.areas_path, request.name_column)
    points, members = grid(areas.geometry, request.cell_km * 1000)
    if len(points) > MAX_GRID_POINTS:
        raise TooManyPoints(len(points))
    lon, lat = _projected(points['x'], points['y'], inverse=True)
    sources = fitted.request.settings.sources()
    for name, path in fitted.rasters.items():
        points[name] = covariates.values_at(path, lon, lat, valid_max=sources[name].valid_max,
                                            valid_min=sources[name].valid_min)
    keep = points[list(COVARIATES)].notna().all(axis=1).to_numpy()
    if request.forest_mask:
        with np.errstate(invalid='ignore'):
            keep = keep & (covariates.values_at(request.forest_mask, lon, lat, radius=0) > 0)
    points, members = _kept(points, members, keep)
    if points.empty:
        raise FileNotFoundError('No grid point has covariate values')

    directory = fitted.directory
    points.to_csv(directory / 'grid.csv', index=False)
    members.to_csv(directory / 'members.csv', index=False)
    _write_settings(directory, fitted.request.settings)
    _run(['Rscript', str(R_SCRIPT), 'predict', str(directory)], directory / 'predict.log', stop)

    output = Path(request.output_dir) / 'geostatistics'
    output.mkdir(parents=True, exist_ok=True)
    predicted = pd.read_csv(directory / 'points.csv')
    cell = request.cell_km * 1000
    mean_path = write_grid(points['x'], points['y'], predicted['mean'], cell, output / 'agbd_mean.tif')
    sd_path = write_grid(points['x'], points['y'], predicted['sd'], cell, output / 'agbd_sd.tif')
    estimates = _area_table(areas, pd.read_csv(directory / 'areas.csv'), members)
    estimates.to_csv(output / 'areas.csv', index=False)
    shutil.copy(directory / 'fit.json', output / 'fit.json')
    return AreaEstimate(estimates, mean_path, sd_path, len(points), int((~keep).sum()))


def grid(areas, cell):
    """The centres of a `cell`-metre grid inside each area (in EPSG:6933), one grid shared by all: the distinct
    points, and the (point, area) pairs of the areas each lies in, both numbered from 1 as R counts."""
    found = []
    for area, geometry in enumerate(areas, 1):
        west, south, east, north = geometry.bounds
        xs = (np.arange(math.floor(west / cell), math.ceil(east / cell)) + 0.5) * cell
        ys = (np.arange(math.floor(south / cell), math.ceil(north / cell)) + 0.5) * cell
        x, y = (a.ravel() for a in np.meshgrid(xs, ys))
        shapely.prepare(geometry)
        inside = shapely.contains_xy(geometry, x, y)
        found.append(pd.DataFrame({'x': x[inside], 'y': y[inside], 'area': area}))
    found = pd.concat(found, ignore_index=True)
    codes, unique = pd.factorize(pd.MultiIndex.from_frame(found[['x', 'y']]))
    points = pd.DataFrame(unique.to_list(), columns=['x', 'y'])
    return points, pd.DataFrame({'point': codes + 1, 'area': found['area']})


def write_grid(x, y, values, cell, path):
    """Values at points of a `cell`-metre grid in EPSG:6933 as a float32 GeoTIFF, NaN between them."""
    import rasterio
    from rasterio.transform import from_origin
    x, y = np.asarray(x), np.asarray(y)
    west, north = x.min() - cell / 2, y.max() + cell / 2
    cols = np.round((x - west - cell / 2) / cell).astype(int)
    rows = np.round((north - cell / 2 - y) / cell).astype(int)
    image = np.full((rows.max() + 1, cols.max() + 1), np.nan, dtype='float32')
    image[rows, cols] = values
    profile = {'driver': 'GTiff', 'dtype': 'float32', 'count': 1, 'width': image.shape[1], 'height': image.shape[0],
               'crs': EQUAL_AREA, 'transform': from_origin(west, north, cell, cell), 'nodata': np.nan,
               'compress': 'deflate'}
    with rasterio.open(path, 'w', **profile) as out:
        out.write(image, 1)
    return Path(path)


def area_columns(path):
    """The vector file's attribute columns."""
    return [c for c in gpd.read_file(path, rows=0).columns if c != 'geometry']


def settings_record(settings):
    return {**asdict(settings), 'biomass': settings.biomass.describe(), 'height': settings.height.describe(),
            'prior_intercept': PRIOR_INTERCEPT, 'prior_slope': PRIOR_SLOPE,
            'method': 'Hunka et al. 2025, Remote Sens. Environ. 318, 114557; R-INLA SPDE'}


_USER_LIBRARY = ('lib <- path.expand(Sys.getenv("R_LIBS_USER")); '
                 'if (dir.exists(lib)) .libPaths(c(lib, .libPaths()));')


def _r_strings(names):
    return ', '.join(f'"{name}"' for name in names)


def _run(command, log_path, stop):
    """Run an R command, its output kept in `log_path`. Raises Cancelled once `stop` is set, and RuntimeError with
    the log's last lines when R fails."""
    log_path = Path(log_path)
    with log_path.open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if stop is not None and stop.is_set():
                process.terminate()
                process.wait()
                raise Cancelled()
            time.sleep(POLL_SECONDS)
    if process.returncode:
        lines = log_path.read_text().splitlines()
        raise RuntimeError('\n'.join(lines[-LOG_LINES:]))


def _write_settings(directory, settings, **model):
    (Path(directory) / 'settings.json').write_text(json.dumps({'samples': settings.samples, 'seed': settings.seed,
                                                              **model}))


def _padded(bounds):
    west, south, east, north = bounds
    p = CROP_PADDING_DEGREES
    return (west - p, south - p, east + p, north + p)


def _held_out(count, share, seed):
    held = np.zeros(count, dtype=bool)
    held[np.random.default_rng(seed).permutation(count)[:round(count * share)]] = True
    return held


def _projected(x, y, inverse=False):
    from pyproj import Transformer
    source, target = (EQUAL_AREA, 'EPSG:4326') if inverse else ('EPSG:4326', EQUAL_AREA)
    return Transformer.from_crs(source, target, always_xy=True).transform(np.asarray(x), np.asarray(y))


def _with_holdout_predictions(plots, summary):
    holdout = summary.get('holdout') or {}
    plots = plots.assign(predicted=np.nan, lower=np.nan, upper=np.nan)
    held = plots['holdout'].to_numpy()
    for name in ('predicted', 'lower', 'upper'):
        if name in holdout:
            plots.loc[held, name] = holdout[name]
    return plots


def _areas(region, path, name_column):
    if not path:
        return gpd.GeoDataFrame({'name': ['region']}, geometry=[region], crs=4326).to_crs(EQUAL_AREA)
    areas = gpd.read_file(path)
    names = areas[name_column].astype(str) if name_column else pd.Series(range(1, len(areas) + 1)).astype(str)
    return gpd.GeoDataFrame({'name': names.to_numpy()}, geometry=areas.geometry.to_numpy(),
                            crs=areas.crs).to_crs(EQUAL_AREA)


def _kept(points, members, keep):
    """The points kept, renumbered, and their memberships, areas renumbered over those still holding a point."""
    renumbered = np.cumsum(keep)
    members = members[keep[members['point'] - 1]].copy()
    members['point'] = renumbered[members['point'] - 1]
    members['area_index'] = members['area']
    members['area'] = pd.factorize(members['area'], sort=True)[0] + 1
    return points[keep].reset_index(drop=True), members.reset_index(drop=True)


def _area_table(areas, estimates, members):
    index = members.drop_duplicates('area').set_index('area')['area_index']
    estimates['area_index'] = estimates['area'].map(index)
    table = areas.assign(area_index=np.arange(1, len(areas) + 1), area_km2=areas.geometry.area / 1e6)
    table = pd.DataFrame(table.drop(columns='geometry')).merge(
        estimates.drop(columns='area'), on='area_index', how='left')
    return table.drop(columns='area_index').rename(columns={'points': 'grid_points'})
