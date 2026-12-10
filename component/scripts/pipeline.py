"""The app's steps, as functions of immutable requests: no UI, no reactive state, safe to run in a worker thread."""
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from . import boundaries, embeddings, footprints, mapping, model_search, pairing, shots, sites
from .model import ModelSpec, fit

EARTHDATA_HOST = 'urs.earthdata.nasa.gov'
SHOT_COLUMNS = ['shot_number', 'longitude', 'latitude', 'time', 'year', 'beam', 'power', 'sensitivity']
MAX_MAP_AREA_KM2 = 2500
SAMPLE_SEED = 1
#: GEDI's canopy height, which the representativeness figure compares between pairs and footprints.
TOP_HEIGHT = 'rh98'
GRANULE_YEAR = re.compile(r'_(\d{4})\d{9}_')
GRANULES_FILE = 'granules.json'


@dataclass(frozen=True)
class PlotColumns:
    plot_id: str
    longitude: str
    latitude: str
    year: str
    value: str
    group: str = None


@dataclass(frozen=True)
class GediRequest:
    plots: pd.DataFrame = field(compare=False)
    region_bounds: tuple
    shot_filter: shots.ShotFilter
    read_l2b: bool
    read_l4a: bool
    sample_granules: int
    workers: int
    near_dir: Path
    sample_dir: Path


@dataclass
class Extraction:
    """The granules to read: `tasks` maps a name to a shots.run task, for those not yet cached."""
    near: int
    region: int
    sampled: int
    tasks: dict


@dataclass(frozen=True)
class CalibrationRequest:
    plots: pd.DataFrame = field(compare=False)
    region: object = field(compare=False)
    near_dir: Path
    shot_filter: shots.ShotFilter
    rules: pairing.MatchingRules
    spec: ModelSpec


@dataclass
class Calibration:
    request: CalibrationRequest
    shot_table: pd.DataFrame
    pairs: pd.DataFrame
    candidates: int
    fit: object
    search: model_search.Search = None


@dataclass(frozen=True)
class FootprintRequest:
    count: int
    per_cluster: int
    extrapolation: str


@dataclass(frozen=True)
class MapRequest:
    bounds: tuple
    year: int
    bands: int
    path: Path


class NoShots(FileNotFoundError):
    """No cached shot near the plots passes; `counts` says where they ran out (shots.shortfall)."""

    def __init__(self, counts):
        super().__init__(counts)
        self.counts = counts

    @property
    def reason(self):
        return next(stage for stage in ('granules', 'cached', 'passing', 'in_region') if not self.counts.get(stage))


def read_columns(path):
    return list(pd.read_csv(path, nrows=0).columns)


def guess_columns(names):
    """The plot table's columns, guessed from common names; None where nothing matches."""
    lowered = {name.lower(): name for name in names}

    def first(*candidates):
        return next((lowered[c] for c in candidates if c in lowered), None)
    return PlotColumns(
        plot_id=first('plot_id', 'subplot_id', 'id', 'plot', 'name'),
        longitude=first('longitude', 'lon', 'long', 'x'),
        latitude=first('latitude', 'lat', 'y'),
        year=first('year', 'measurement_year', 'date'),
        value=first('agbd', 'agb', 'agb_tha', 'biomass', 'value'),
        group=first('group', 'cluster'),
    )


def read_plots(path, columns):
    """The plots with a value, as plot_id, longitude, latitude, year, value and group. Without a year column, year
    is missing, and pairing takes the first year Hansen records loss for. Plots sharing a group, such as the subplots
    of one NFI plot, are withheld together in cross-validation; without a group column each plot is its own."""
    names = ('plot_id', 'longitude', 'latitude', 'year', 'value', 'group')
    renamed = {getattr(columns, name): name for name in names if getattr(columns, name)}
    plots = pd.read_csv(path)[list(renamed)].rename(columns=renamed).reindex(columns=list(names))
    if not columns.plot_id:
        plots['plot_id'] = np.arange(1, len(plots) + 1)
    if not columns.group:
        plots['group'] = plots['plot_id']
    if plots['year'].notna().any() and not pd.api.types.is_numeric_dtype(plots['year']):
        plots['year'] = pd.to_datetime(plots['year']).dt.year
    return plots[plots['value'].notna()].reset_index(drop=True)


def read_region(country=None, path=None, admin1=None):
    """The region as one polygon in EPSG:4326: a vector file, or a Natural Earth country by its alpha-3 code, or one
    of its first-level units by ISO 3166-2 code."""
    if path:
        return gpd.read_file(path).to_crs(4326).union_all()
    return boundaries.region(country, admin1)


def has_earthdata_login():
    netrc = Path.home() / '.netrc'
    return netrc.is_file() and EARTHDATA_HOST in netrc.read_text()


def save_earthdata_login(username, password):
    """Check the login against NASA Earthdata, then keep it in ~/.netrc, where the extraction's workers read it."""
    import earthaccess
    netrc = Path.home() / '.netrc'
    previous = netrc.read_text() if netrc.is_file() else None
    kept = [line for line in (previous or '').splitlines() if EARTHDATA_HOST not in line]
    kept.append(f'machine {EARTHDATA_HOST} login {username} password {password}')
    netrc.write_text('\n'.join(kept) + '\n')
    os.chmod(netrc, 0o600)
    if not earthaccess.login(strategy='netrc').authenticated:
        if previous is None:
            netrc.unlink()
        else:
            netrc.write_text(previous)
        raise PermissionError(username)


def near_plots_dir(work_dir, plots, products):
    """The cache of shots near these plots, one per combination of products, so a granule cached without L4A is not
    taken for one with it."""
    coordinates = plots[['longitude', 'latitude']].round(6).to_numpy().tobytes()
    digest = hashlib.sha1(coordinates + str(shots.NEAR_PLOT_RADIUS).encode()).hexdigest()[:12]
    return Path(work_dir) / 'shots' / f'near_plots_{digest}' / '_'.join(['l2a', *products])


def sample_dir(work_dir, region_bounds):
    """The cache of the light fields of granules sampled over the region's box."""
    digest = hashlib.sha1(json.dumps([round(b, 6) for b in region_bounds]).encode()).hexdigest()[:12]
    return Path(work_dir) / 'shots' / f'sample_{digest}'


def plan_extraction(request):
    """Search NASA's archive, then plan reading the granules passing near the plots and a sample of the region's."""
    import earthaccess
    earthaccess.login(strategy='netrc')
    f = request.shot_filter
    lon, lat = request.plots['longitude'].to_numpy(), request.plots['latitude'].to_numpy()

    def joined(product, wanted, near):
        if not wanted:
            return {}
        found = (shots.search_near(product, lon, lat, from_date=f.from_date, to_date=f.to_date) if near
                 else shots.search(product, request.region_bounds, f.from_date, f.to_date))
        return {shots.granule_key(g): shots.url(g) for g in found}

    near = shots.search_near(shots.L2A, lon, lat, from_date=f.from_date, to_date=f.to_date)
    near_l2b, near_l4a = joined(shots.L2B, request.read_l2b, True), joined(shots.L4A, request.read_l4a, True)
    region = shots.search(shots.L2A, request.region_bounds, f.from_date, f.to_date)
    sampled = sample_granules(region, request.sample_granules)
    sample_l2b, sample_l4a = joined(shots.L2B, request.read_l2b, False), joined(shots.L4A, request.read_l4a, False)

    request.near_dir.mkdir(parents=True, exist_ok=True)
    request.sample_dir.mkdir(parents=True, exist_ok=True)
    record_granules(request.sample_dir, {
        shots.granule_name(g): {'l2a': shots.url(g), 'l2b': sample_l2b.get(shots.granule_key(g)),
                                'l4a': sample_l4a.get(shots.granule_key(g))} for g in sampled})

    selection = shots.NearPlots(tuple(lon), tuple(lat))
    near_names = {shots.granule_name(g): g for g in near}
    sampled_names = {shots.granule_name(g): g for g in sampled}
    tasks = {}
    for name in shots.pending(near_names, request.near_dir):
        key = shots.granule_key(near_names[name])
        tasks[f'near/{name}'] = (shots.cache_near_plots, shots.url(near_names[name]), near_l2b.get(key),
                                 near_l4a.get(key), selection, request.near_dir / f'{name}.parquet')
    for name in shots.pending(sampled_names, request.sample_dir):
        tasks[f'sample/{name}'] = (shots.cache_sample, shots.url(sampled_names[name]),
                                   shots.InsideBox(tuple(request.region_bounds)), request.sample_dir / f'{name}.parquet')
    return Extraction(near=len(near), region=len(region), sampled=len(sampled), tasks=tasks)


def sample_granules(granules, count, seed=SAMPLE_SEED):
    """`count` granules spread evenly over the years: drawn at random within each year, the years taken in turn."""
    rng = np.random.default_rng(seed)
    by_year = {}
    for granule in sorted(granules, key=shots.granule_name):
        match = GRANULE_YEAR.search(shots.granule_name(granule))
        by_year.setdefault(match.group(1) if match else '', []).append(granule)
    queues = [[year_granules[i] for i in rng.permutation(len(year_granules))]
              for _, year_granules in sorted(by_year.items())]
    interleaved = [queue[i] for i in range(max(map(len, queues), default=0)) for queue in queues if i < len(queue)]
    return interleaved[:count]


def record_granules(directory, granules):
    path = Path(directory) / GRANULES_FILE
    known = json.loads(path.read_text()) if path.is_file() else {}
    path.write_text(json.dumps({**known, **granules}, indent=1))


def cached_granules(directory):
    return len(list(Path(directory).glob('*.parquet'))) if Path(directory).is_dir() else 0


def calibrate(request):
    """Shots loaded and filtered, plots paired, model fitted. Raises model.TooFewPairs, NoShots without shots near
    the plots, and ValueError for a pairing distance beyond what was extracted."""
    if request.rules.max_distance > shots.NEAR_PLOT_RADIUS:
        raise ValueError(request.rules.max_distance)
    columns = list(dict.fromkeys(SHOT_COLUMNS + [p.band for p in request.spec.predictors] + [TOP_HEIGHT, 'agbd']
                                 + list(model_search.HEIGHT_BANDS + model_search.L2B_BANDS)))
    shot_table = shots.load(request.near_dir, request.shot_filter, region=request.region, columns=columns)
    if shot_table.empty:
        raise NoShots(shots.shortfall(request.near_dir, request.shot_filter, request.region))
    plot_sites = pairing.with_site(request.plots, 'plot', request.rules.forest_mask)
    near = pairing.shots_near(request.plots, shot_table, request.rules.max_distance)
    candidates = pairing.with_site(near, 'shot', request.rules.forest_mask)
    pairs = pairing.pair(plot_sites, candidates, request.rules)
    return Calibration(request, shot_table, pairs, len(candidates), fit(pairs, request.spec))


def search_model(calibration):
    """The calibration with the model forms over its pairs searched; see model_search."""
    return replace(calibration, search=model_search.search(calibration.pairs, calibration.request.spec))


def refitted(calibration, spec):
    """The calibration with `spec` fitted to the same pairs, keeping its search."""
    return replace(calibration, request=replace(calibration.request, spec=spec), fit=fit(calibration.pairs, spec))


def draw_footprints(calibration, request, sample_dir):
    """The cluster sample of footprints from the sampled granules' light fields, in forest where a mask is set.
    Raises FileNotFoundError when no sampled shot passes the filter."""
    calibration_request = calibration.request
    light = shots.load(sample_dir, calibration_request.shot_filter, region=calibration_request.region)
    if light.empty:
        raise FileNotFoundError(sample_dir)
    store = embeddings.open_store()
    cells = embeddings.chunk_cells(store, light['longitude'], light['latitude'])
    forest_mask = calibration_request.rules.forest_mask
    sample = footprints.cluster_sample(light, cells, request.count * (2 if forest_mask else 1), request.per_cluster)
    if forest_mask:
        sample = sample[sites.in_forest(sample['longitude'], sample['latitude'], forest_mask)].head(request.count)
    return sample.reset_index(drop=True)


def height_tasks(sample, sample_dir, read_l2b, read_l4a):
    """shots.run tasks reading the drawn footprints' heights, and L2B and L4A fields where those are read, one task
    per granule."""
    granules = json.loads((Path(sample_dir) / GRANULES_FILE).read_text())
    return {
        name: (shots.read_heights, granules[name]['l2a'], granules[name]['l2b'] if read_l2b else None,
               granules[name]['l4a'] if read_l4a else None, rows[['shot_number', 'beam', 'row']])
        for name, rows in sample.groupby('granule')
    }


def value_footprints(calibration, request, sample, heights):
    """The drawn footprints with their heights, passing the filter's L2B and L4A rules, valued by the calibration.
    Returns them and how many lay outside the plots' heights."""
    measured = pd.concat(heights.values(), ignore_index=True) if heights else None
    if measured is None or measured.empty:
        raise FileNotFoundError('heights')
    measured = sample.merge(shots.in_metres(measured), on='shot_number')
    measured = shots.passing(measured, calibration.request.shot_filter)
    valued = footprints.valued(measured, calibration.fit, request.extrapolation)
    return valued, int(calibration.fit.outside_calibration(measured).sum())


def train_map(footprint_values, bands):
    """Embeddings at the footprints, a random forest validated by withholding whole blocks, then fitted to all."""
    store = embeddings.open_store()
    zone = int(embeddings.utm_zone(footprint_values['longitude'].iloc[0]))
    years = embeddings.embedding_year(footprint_values['year'], embeddings.available_years(store, zone))
    x = embeddings.sample(store, footprint_values['longitude'], footprint_values['latitude'], years, bands)
    has_embedding = np.isfinite(x).all(axis=1)
    training = footprint_values[has_embedding].assign(embedding_year=years[has_embedding]).reset_index(drop=True)
    x, y = x[has_embedding], training['value'].to_numpy()
    oof, scores = mapping.block_cross_validation(x, y, training['block'].to_numpy())
    return {'training': training, 'oof': oof, 'scores': scores, 'regressor': mapping.random_forest().fit(x, y),
            'bands': bands}


def area_km2(bounds):
    return float(gpd.GeoSeries([box(*bounds)], crs=4326).to_crs('EPSG:6933').area.iloc[0] / 1e6)


def predict_map(regressor, request):
    """The map over the box in its UTM zone, written as a GeoTIFF of Mg/ha."""
    store = embeddings.open_store()
    west, south, east, north = request.bounds
    zone = int(embeddings.utm_zone((west + east) / 2))
    utm_bounds = gpd.GeoSeries([box(*request.bounds)], crs=4326).to_crs(embeddings.crs(zone)).total_bounds
    request.path.parent.mkdir(parents=True, exist_ok=True)
    return mapping.predict_map(regressor, store, zone, request.year, utm_bounds, request.path, bands=request.bands)


def export(directory, calibration, footprint_values, trained, settings):
    """Pairs, footprints, settings and diagnostics written to the directory; the paths written."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    calibration.pairs.to_csv(directory / 'pairs.csv', index=False)
    written.append(directory / 'pairs.csv')
    if footprint_values is not None:
        bands = {p.band for p in calibration.fit.spec.predictors}
        out = footprint_values.drop(columns=[c for c in footprint_values.columns
                                             if c.startswith('rh') and c[2:].isdigit() and c not in bands])
        gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out['longitude'], out['latitude']), crs=4326).to_file(
            directory / 'footprints.gpkg')
        out.rename(columns={'longitude': 'x', 'latitude': 'y'}).to_csv(directory / 'footprints.csv', index=False)
        written += [directory / 'footprints.gpkg', directory / 'footprints.csv']
    record = {'settings': settings, 'diagnostics': diagnostics(calibration.fit)}
    if calibration.search is not None:
        record['model_search'] = search_record(calibration.search)
    if trained is not None:
        record['map'] = {'embeddings': 'OlmoEarth v1.3 (Ai2), OlmoEarth Artifact License',
                         'bands': trained['bands'], 'block_cv': trained['scores'].to_dict('records')}
    (directory / 'calibration.json').write_text(json.dumps(record, indent=2, default=str))
    written.append(directory / 'calibration.json')
    return written


def diagnostics(result):
    columns = result.spec.columns
    return {
        'pairs': result.pairs,
        'coefficients': dict(zip(columns, result.coefficients.tolist())),
        'standard_errors': dict(zip(columns, result.standard_errors.tolist())),
        't_values': dict(zip(columns, result.t_values.tolist())),
        'correction_factor': result.correction_factor,
        'r2_transformed': result.r2_transformed,
        'r2': result.r2,
        'rmse': result.rmse,
        'cv_rmse': result.cv_rmse,
        'cv_groups': result.cv_groups,
        'correlations': result.correlations,
        'screening': result.screening(),
    }


def search_record(search):
    top = search.candidates.head(10)
    return {
        'forms_compared': len(search.candidates),
        'pairs': search.pairs,
        'chosen': model_search.describe(search.chosen),
        'nested_cv_rmse': search.nested_cv_rmse,
        'best': [{'model': row.formula, 'cv_rmse': row.cv_rmse, 'cv_se': row.cv_se, 'r2': row.r2,
                  'qualifies': row.qualifies} for row in top.itertuples()],
    }


def settings_record(gedi_request, rules, spec, footprint_request):
    return {
        'gedi': {'L2A/L2B': 'V003 (LP DAAC)', 'L4A': 'V2.1 (ORNL DAAC)' if gedi_request.read_l4a else None,
                 'filters': gedi_request.shot_filter.describe(),
                 'extraction': {'near plots (m)': shots.NEAR_PLOT_RADIUS,
                                'granules sampled for footprints': gedi_request.sample_granules}},
        'matching': {**asdict(rules), 'deferred': ['CODED degradation']},
        'model': {'response': spec.response, 'predictors': [asdict(p) for p in spec.predictors],
                  'relative height offset': 100},
        'footprints': asdict(footprint_request) if footprint_request else None,
    }


def predictor_bands():
    return [f'rh{p}' for p in range(101)] + ['cover', 'pai', 'fhd_normal', 'agbd']

