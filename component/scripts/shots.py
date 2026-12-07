"""GEDI shots from NASA's archives: L2A and L2B Version 3 at the LP DAAC, L4A Version 2.1 at ORNL DAAC.

Granules are read remotely and partially, in two passes that read only what the method uses:

- near the plots: every field of the shots within `NEAR_PLOT_RADIUS` of a plot, from the granules whose track passes
  near one (`search_near`), for calibration;
- a sample: the light fields (coordinates, flags, sensitivity, no heights) of every shot inside the region, from a
  sample of granules spread over the years, for drawing footprints. Heights are read only for the footprints drawn
  (`read_heights`).

Per beam, latitudes are read whole, then everything else only for the rows selected. A granule's shots are cached as
one Parquet file, written even when empty, so an interrupted extraction resumes where it stopped. Shots failing both
L2A quality flags or the degrade flag are not kept; every other filter is applied when the table is loaded
(`ShotFilter`).

V3 removed `quality_flag` from the beam groups: `l2a_quality_flag_rel3` is V3's, `l2a_quality_flag_rel2` V2's. The
rel3 flag requires algorithm setting group 2 sensitivity > 0.95 on land, > 0.98 in tropical forest (user guide,
section 5).

Granules are read over HTTPS, or, with `DIRECT_ACCESS_ENV` set, from the archives' S3 buckets, which only machines in
AWS us-west-2 may read. Granules are named by their HTTPS URL either way.
"""
import logging
import multiprocessing
import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, CancelledError, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

log = logging.getLogger(__name__)

L2A = {'short_name': 'GEDI02_A', 'version': '003'}
L2B = {'short_name': 'GEDI02_B', 'version': '003'}
L4A = {'short_name': 'GEDI_L4A_AGB_Density_V2_1_2056', 'version': '2.1'}
FIRST_DATE = '2019-04-04'
GEDI_EPOCH = np.datetime64('2018-01-01T00:00:00', 'ns')
POWER_BEAMS = ('BEAM0101', 'BEAM0110', 'BEAM1000', 'BEAM1011')
RH_PERCENTILES = range(101)
L2B_FIELDS = ('cover', 'pai', 'fhd_normal', 'l2b_quality_flag_rel3')
L4A_FIELDS = ('agbd', 'agbd_se', 'l4_quality_flag', 'predictor_limit_flag')
#: The widest pairing distance an extraction near the plots serves, in metres.
NEAR_PLOT_RADIUS = 1000
METRES_PER_DEGREE = 111_320
EARTH_RADIUS = 6_371_008.8
# CMR holds each granule's track as a polygon of straight edges a few degrees long, so a search box is padded
# beyond the radius for the track's curvature between vertices.
SEARCH_PADDING_DEGREES = 0.05
SEARCH_GROUP_DEGREES = 0.25
SEARCH_THREADS = 8
# Rows closer than this are read in one request rather than two.
MAX_ROW_GAP = 4096
# Partial reads of 1-2 GB files: small blocks, no read-ahead.
OPEN_KWARGS = {'cache_type': 'blockcache', 'block_size': 2 ** 20}
GRANULE_KEY = re.compile(r'_\d{13}_(O\d{5}_\d{2})_')
#: Seconds to wait before each retry of a granule failing on a server error, throttling or the network.
RETRY_DELAYS = (5, 30)
#: Seconds a granule may take, retries included, before it fails.
GRANULE_TIMEOUT = 15 * 60
POLL_SECONDS = 1
# Signed download URLs carry the user's Earthdata id and a long signature: errors show them without the query.
URL_QUERY = re.compile(r'(https?://[^\s?\'"]+)\?[^\s\'"]*')
DIRECT_ACCESS_ENV = 'GEDI_DIRECT_ACCESS'
# Each archive's HTTPS prefix, the S3 prefix of the same objects and the endpoint issuing credentials for them.
S3_ARCHIVES = (
    ('https://data.lpdaac.earthdatacloud.nasa.gov/', 's3://',
     'https://data.lpdaac.earthdatacloud.nasa.gov/s3credentials'),
    ('https://data.ornldaac.earthdata.nasa.gov/protected/', 's3://ornl-cumulus-prod-protected/',
     'https://data.ornldaac.earthdata.nasa.gov/s3credentials'),
)


@dataclass(frozen=True)
class ShotFilter:
    from_date: str = FIRST_DATE
    to_date: str = None
    quality_flag: str = 'rel3'          # 'rel3' (V3) or 'rel2' (V2's flag, as Bullock used)
    min_sensitivity: float = 0.95       # Pascual et al.; None for Bullock's quality flag only
    leaf_on_only: bool = True           # Pascual et al.; V3 corrected leaf_off_flag
    power_beams_only: bool = False      # user guide: coverage beams penetrate up to ~95% cover
    night_only: bool = False            # user guide: solar_elevation < 0
    l2b_quality: bool = True            # require l2b_quality_flag_rel3 where L2B fields were read
    l4a_quality: bool = False           # require l4_quality_flag where L4A fields were read

    def describe(self):
        rules = [f'L2A {self.quality_flag} quality flag = 1', 'degrade_flag = 0',
                 f'{self.from_date} to {self.to_date or "latest"}']
        if self.min_sensitivity is not None:
            rules.append(f'sensitivity >= {self.min_sensitivity}')
        rules += [rule for on, rule in [(self.leaf_on_only, 'leaf-on'), (self.power_beams_only, 'power beams only'),
                                        (self.night_only, 'night only')] if on]
        return rules


@dataclass(frozen=True)
class NearPlots:
    """The shots within `radius` metres of a plot."""
    longitude: tuple
    latitude: tuple
    radius: float = NEAR_PLOT_RADIUS

    def rows(self, group):
        lat = group['lat_lowestmode'][:]
        band = self.radius / METRES_PER_DEGREE
        plot_lat = np.sort(self.latitude)
        first = np.searchsorted(plot_lat, lat - band)
        rows = np.flatnonzero((first < len(plot_lat)) & (plot_lat[np.minimum(first, len(plot_lat) - 1)] <= lat + band))
        if not len(rows):
            return rows, np.array([]), np.array([])
        lon, lat = _read_rows(group['lon_lowestmode'], rows), lat[rows]
        from sklearn.neighbors import BallTree
        tree = BallTree(np.radians(np.column_stack([self.latitude, self.longitude])), metric='haversine')
        near = tree.query_radius(np.radians(np.column_stack([lat, lon])), r=self.radius / EARTH_RADIUS,
                                 count_only=True) > 0
        return rows[near], lon[near], lat[near]


@dataclass(frozen=True)
class InsideBox:
    """The shots inside a (west, south, east, north) box."""
    bounds: tuple

    def rows(self, group):
        west, south, east, north = self.bounds
        lat = group['lat_lowestmode'][:]
        rows = np.flatnonzero((lat >= south) & (lat <= north))
        if not len(rows):
            return rows, np.array([]), np.array([])
        lon, lat = _read_rows(group['lon_lowestmode'], rows), lat[rows]
        inside = (lon >= west) & (lon <= east)
        return rows[inside], lon[inside], lat[inside]


def search(product, bounding_box, from_date=FIRST_DATE, to_date=None):
    """Granules of `product` (L2A, L2B or L4A) crossing the (west, south, east, north) box."""
    import earthaccess
    return earthaccess.search_data(**product, bounding_box=tuple(bounding_box),
                                   temporal=(from_date, to_date or '2100-01-01'))


def search_near(product, longitude, latitude, radius=NEAR_PLOT_RADIUS, from_date=FIRST_DATE, to_date=None):
    """Granules of `product` whose track passes near a point: one search per group of nearby points."""
    boxes = search_boxes(longitude, latitude, radius)
    with ThreadPoolExecutor(SEARCH_THREADS) as pool:
        found = pool.map(lambda bounds: search(product, bounds, from_date, to_date), boxes)
    return list({granule_name(g): g for granules in found for g in granules}.values())


def search_boxes(longitude, latitude, radius=NEAR_PLOT_RADIUS):
    """A box around each group of points within the same `SEARCH_GROUP_DEGREES` cell, padded by the radius."""
    points = pd.DataFrame({'longitude': longitude, 'latitude': latitude})
    cell = (points // SEARCH_GROUP_DEGREES).astype(int)
    padding = radius / METRES_PER_DEGREE + SEARCH_PADDING_DEGREES
    extent = points.groupby([cell['longitude'], cell['latitude']]).agg(['min', 'max'])
    return [(row[('longitude', 'min')] - padding, row[('latitude', 'min')] - padding,
             row[('longitude', 'max')] + padding, row[('latitude', 'max')] + padding)
            for _, row in extent.iterrows()]


def url(granule):
    return granule if isinstance(granule, str) else granule.data_links()[0]


def pending(names, cache_dir):
    """The granule names not yet cached."""
    cache = Path(cache_dir)
    return [name for name in names if not (cache / f'{name}.parquet').exists()]


def run(tasks, workers=4, on_progress=None, stop=None, initializer=None, retry_delays=RETRY_DELAYS,
        timeout=GRANULE_TIMEOUT):
    """Run `tasks`, a mapping of name to (function, *arguments), in worker processes logged in to Earthdata. Returns
    the results and the failures, each by name. A task failing on a server error, throttling or the network is retried
    after each of `retry_delays` seconds; one still running after `timeout` seconds fails, so a stalled read does not
    hold up the rest.

    `on_progress(done, total, failed)` is called as each task finishes, `failed` mapping name to error; once the `stop`
    event is set, tasks not yet started are dropped. Workers are spawned, not forked, so a server process's threads are
    not copied into them; they log in to Earthdata unless another `initializer` is given."""
    results, failed = {}, {}
    if not tasks:
        return results, failed
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'), initializer=initializer or _login)
    timed_out = set()
    try:
        futures = {pool.submit(_reported, retry_delays, *task): name for name, task in tasks.items()}
        pending, started, done = set(futures), {}, 0
        while pending and not (stop is not None and stop.is_set()):
            finished, pending = wait(pending, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)
            now = time.monotonic()
            # A future runs from when it is queued for a worker, at most one queued call ahead of the workers.
            started.update({future: now for future in pending if future.running() and future not in started})
            stalled = {future for future in pending if now - started.get(future, now) > timeout}
            pending -= stalled
            timed_out |= stalled
            for future in [*finished, *stalled]:
                name = futures[future]
                if future in stalled:
                    failed[name] = f'TimeoutError: not read within {timeout / 60:g} minutes'
                else:
                    try:
                        results[name] = future.result()
                    except CancelledError:
                        continue
                    except Exception as e:
                        failed[name] = repr(e)
                done += 1
                if on_progress:
                    on_progress(done, len(futures), failed)
    finally:
        # A stalled worker never returns, and would keep the interpreter from exiting.
        stalled_workers = list((pool._processes or {}).values()) if timed_out else []
        pool.shutdown(wait=False, cancel_futures=True)
        for process in stalled_workers:
            process.terminate()
    return results, failed


def _reported(retry_delays, function, *arguments):
    # An HTTP error holds its response headers, which cannot be pickled back to the parent, hiding the error itself.
    for delay in (*retry_delays, None):
        try:
            return function(*arguments)
        except Exception as e:
            if delay is None or not _transient(e):
                raise RuntimeError(URL_QUERY.sub(r'\1', f'{type(e).__name__}: {e}')) from None
            log.warning('Retrying in %d s after %r', delay, e)
            time.sleep(delay)


def _transient(error):
    status = getattr(error, 'status', None)
    if status is not None:
        return status == 429 or status >= 500
    return isinstance(error, (ConnectionError, TimeoutError)) or type(error).__module__.startswith('aiohttp')


def cache_near_plots(l2a, l2b, l4a, selection, path):
    """Cache every field of the granule's shots that `selection` (NearPlots) picks. Returns the number of shots."""
    shots = _with_open(l2a, lambda h5: read_l2a(h5, selection))
    shots = _joined(shots, l2b, l4a)
    shots.to_parquet(path, index=False)
    return len(shots)


def cache_sample(l2a, selection, path):
    """Cache the light fields of the granule's shots that `selection` (InsideBox) picks. Returns the number of shots."""
    shots = _with_open(l2a, lambda h5: read_l2a(h5, selection, heights=False))
    shots.assign(granule=Path(path).stem).to_parquet(path, index=False)
    return len(shots)


def read_heights(l2a, l2b, l4a, shots):
    """Relative heights, and L2B and L4A fields where those granules are given, of shots sampled from the granule's
    light fields, by shot number."""
    heights = _with_open(l2a, lambda h5: read_rh(h5, shots))
    return _joined(heights, l2b, l4a)


def load(cache_dir, shot_filter=ShotFilter(), region=None, columns=None):
    """The cached shots passing the filter, inside the region polygon where one is given, relative heights in metres.
    Granules cached with different products are read with the union of their columns."""
    cache = Path(cache_dir)
    files = [str(f) for f in sorted(cache.glob('*.parquet'))] if cache.is_dir() else [str(cache)] * cache.is_file()
    if not files:
        return in_metres(_empty_l2a()).assign(year=pd.Series(dtype='int16'))
    fragments = ds.dataset(files, format='parquet').get_fragments()
    table = ds.dataset(files, format='parquet', schema=pa.unify_schemas([f.physical_schema for f in fragments]))
    names = set(table.schema.names)
    shots = table.to_table(columns=[c for c in columns if c in names] if columns else None,
                           filter=_expression(shot_filter, names)).to_pandas()
    if region is not None:
        from shapely import contains_xy
        shots = shots[contains_xy(region, shots['longitude'].to_numpy(), shots['latitude'].to_numpy())]
    return in_metres(shots).reset_index(drop=True)


def shortfall(cache_dir, shot_filter=ShotFilter(), region=None):
    """Why `load` finds no shots: the counts of cached granules, their shots, those passing the filter and those of
    them inside the region, stopping at the first that is zero."""
    files = sorted(Path(cache_dir).glob('*.parquet')) if Path(cache_dir).is_dir() else []
    counts = {'granules': len(files)}
    if not files:
        return counts
    table = ds.dataset([str(f) for f in files], format='parquet')
    counts['cached'] = table.count_rows()
    if counts['cached']:
        counts['passing'] = len(load(cache_dir, shot_filter))
    if counts.get('passing') and region is not None:
        counts['in_region'] = len(load(cache_dir, shot_filter, region, columns=['longitude', 'latitude']))
    return counts


def passing(shots, shot_filter):
    """The shots passing the filter's rules on the columns they have."""
    table = pa.Table.from_pandas(shots, preserve_index=False)
    return table.filter(_expression(shot_filter, set(table.schema.names))).to_pandas()


def in_metres(shots):
    rh = [c for c in shots.columns if c.startswith('rh') and c[2:].isdigit()]
    return shots.assign(**{c: shots[c].astype('float32') / 100 for c in rh}) if rh else shots


def granule_name(granule):
    return Path(url(granule)).stem


def granule_key(granule):
    """Orbit and sub-orbit, shared by a granule's L2A, L2B and L4A files whatever their version."""
    match = GRANULE_KEY.search(granule_name(granule))
    return match.group(1) if match else None


def read_l2a(h5, selection, heights=True):
    """The shots of an open L2A file that `selection` picks and that pass either quality flag and are not degraded,
    with their relative heights in centimetres unless `heights` is false."""
    frames = []
    for beam in _beams(h5):
        group = h5[beam]
        rows, lon, lat = selection.rows(group)
        if not len(rows):
            continue
        flag = _quality_flags(group, rows)
        keep = ((flag['quality_rel3'] == 1) | (flag['quality_rel2'] == 1)) & (
            _read_rows(group['degrade_flag'], rows) == 0)
        if not keep.any():
            continue
        rows = rows[keep]
        delta_time = _read_rows(group['delta_time'], rows)
        frame = pd.DataFrame({
            'shot_number': _read_rows(group['shot_number'], rows),
            'beam': beam,
            'row': rows,
            'power': beam in POWER_BEAMS or 'power' in str(group.attrs.get('description', '')).lower(),
            'longitude': lon[keep],
            'latitude': lat[keep],
            'time': GEDI_EPOCH + (delta_time * 1e9).astype('timedelta64[ns]'),
            'sensitivity': _read_rows(group['sensitivity'], rows),
            'quality_rel3': flag['quality_rel3'][keep],
            'quality_rel2': flag['quality_rel2'][keep],
            'leaf_off': _read_rows(group['land_cover_data/leaf_off_flag'], rows),
            'solar_elevation': _read_rows(group['solar_elevation'], rows),
            'elev_lowestmode': _read_rows(group['elev_lowestmode'], rows),
        })
        if heights:
            frame = pd.concat([frame, _rh_frame(group, rows)], axis=1)
        frames.append(frame)
    shots = pd.concat(frames, ignore_index=True) if frames else _empty_l2a(heights)
    return shots.assign(year=shots['time'].dt.year.astype('int16'))


def read_rh(h5, shots):
    """Relative heights in centimetres of an open L2A file's shots, located by their `beam` and `row`."""
    frames = []
    for beam, rows in shots.groupby('beam')['row']:
        group = h5[beam]
        rows = np.sort(rows.to_numpy())
        frames.append(pd.concat([pd.DataFrame({'shot_number': _read_rows(group['shot_number'], rows)}),
                                 _rh_frame(group, rows)], axis=1))
    return pd.concat(frames, ignore_index=True) if frames else _empty_l2a()[['shot_number', *_rh_columns()]]


def read_by_shot(h5, shot_numbers, fields):
    """`fields` of an open L2B or L4A file for the given shot numbers, matched by shot number within each beam."""
    wanted = np.sort(np.asarray(shot_numbers, dtype='uint64'))
    frames = []
    for beam in _beams(h5):
        group = h5[beam]
        numbers = group['shot_number'][:]
        rows = np.flatnonzero(np.isin(numbers, wanted))
        if not len(rows):
            continue
        frame = {'shot_number': numbers[rows]}
        for name in fields:
            if name in group:
                frame[name] = _read_rows(group[name], rows)
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({'shot_number': np.array([], dtype='uint64')})


def _joined(shots, l2b, l4a):
    for joined, fields in ((l2b, L2B_FIELDS), (l4a, L4A_FIELDS)):
        if joined is not None and len(shots):
            extra = _with_open(joined, lambda h5: read_by_shot(h5, shots['shot_number'], fields))
            shots = shots.merge(extra, on='shot_number', how='left')
    return shots


def direct_url(https_url):
    """The S3 URL of a granule's HTTPS URL, and the endpoint issuing credentials to read it."""
    for https, s3, endpoint in S3_ARCHIVES:
        if https_url.startswith(https):
            return s3 + https_url[len(https):], endpoint
    raise ValueError(https_url)


def _with_open(granule, read):
    import h5py
    with _open(url(granule)) as file, h5py.File(file, 'r') as h5:
        return read(h5)


def _open(https_url):
    import earthaccess
    if os.environ.get(DIRECT_ACCESS_ENV):
        s3_url, endpoint = direct_url(https_url)
        # earthaccess keeps the credentials, renewing them before they expire.
        return earthaccess.get_s3_filesystem(endpoint=endpoint).open(s3_url, 'rb', **OPEN_KWARGS)
    # earthaccess.open ignores open_kwargs for URLs, falling back to large blocks read ahead in the background.
    return earthaccess.get_fsspec_https_session().open(https_url, **OPEN_KWARGS)


def _login():
    import earthaccess
    earthaccess.login(strategy='netrc')


def _beams(h5):
    return sorted(name for name in h5 if name.startswith('BEAM'))


def _read_rows(dataset, rows):
    """`dataset` at the sorted `rows`, read in one slice per run of rows no more than MAX_ROW_GAP apart."""
    if not len(rows):
        return dataset[:0]
    breaks = np.flatnonzero(np.diff(rows) > MAX_ROW_GAP) + 1
    parts = []
    for run in np.split(rows, breaks):
        parts.append(dataset[run[0]:run[-1] + 1][run - run[0]])
    return np.concatenate(parts)


def _rh_frame(group, rows):
    rh = np.rint(_read_rows(group['rh'], rows) * 100).clip(-32768, 32767).astype('int16')
    return pd.DataFrame(rh[:, list(RH_PERCENTILES)], columns=_rh_columns())


def _rh_columns():
    return [f'rh{p}' for p in RH_PERCENTILES]


def _quality_flags(group, rows):
    def flag(name):
        for path in (name, f'geolocation/{name}'):
            if path in group:
                return _read_rows(group[path], rows)
        return np.zeros(len(rows), dtype='uint8')
    return {'quality_rel3': flag('l2a_quality_flag_rel3'), 'quality_rel2': flag('l2a_quality_flag_rel2')}


def _expression(f, names):
    quality = ds.field(f'quality_{f.quality_flag}') == 1
    expression = quality & (ds.field('time') >= pd.Timestamp(f.from_date))
    if f.to_date:
        expression &= ds.field('time') < pd.Timestamp(f.to_date)
    if f.min_sensitivity is not None:
        expression &= (ds.field('sensitivity') >= f.min_sensitivity) & (ds.field('sensitivity') <= 1)
    if f.leaf_on_only:
        expression &= ds.field('leaf_off') == 0
    if f.power_beams_only:
        expression &= ds.field('power')
    if f.night_only:
        expression &= ds.field('solar_elevation') < 0
    if f.l2b_quality and 'l2b_quality_flag_rel3' in names:
        expression &= ds.field('l2b_quality_flag_rel3') == 1
    if f.l4a_quality and 'l4_quality_flag' in names:
        expression &= ds.field('l4_quality_flag') == 1
    return expression


def _empty_l2a(heights=True):
    columns = {'shot_number': 'uint64', 'beam': 'object', 'row': 'int64', 'power': 'bool', 'longitude': 'float64',
               'latitude': 'float64', 'time': 'datetime64[ns]', 'sensitivity': 'float32', 'quality_rel3': 'uint8',
               'quality_rel2': 'uint8', 'leaf_off': 'uint8', 'solar_elevation': 'float32', 'elev_lowestmode': 'float32',
               **({c: 'int16' for c in _rh_columns()} if heights else {})}
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in columns.items()})
