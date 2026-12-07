"""Covariate maps of the geostatistical model, and their values at plots and prediction points.

A remote map is cropped once to the region's box into a local GeoTIFF on the map's own grid: GLAD's continental files
are stored in strips of whole rows, so reading points from them one at a time would fetch each strip many times. A
value at a point is the mean over a disc the size of a one-hectare plot, as Hunka et al. extract their covariates.
"""
import hashlib
import json
import math
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from .sites import GDAL_ENV

CCI_URL = ('https://dap.ceda.ac.uk/neodc/esacci/biomass/data/agb/maps/v7.0/geotiff/{year}/'
           '{tile}_ESACCI-BIOMASS-L4-AGB-MERGED-100m-{year}-fv7.0.tif')
CCI_YEARS = [2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015, 2012, 2011, 2010, 2009, 2008, 2007, 2006, 2005]
CCI_TILE_DEGREES = 10
L4B_URL = ('https://data.ornldaac.earthdata.nasa.gov/protected/gedi/GEDI_L4B_Gridded_Biomass_V2_1/data/'
           'GEDI04_B_MW019MW223_02_002_02_R01000M_MU.tif')
GLAD_URL ='https://gladxfer.umd.edu/Potapov/Forest_height_2019/Forest_height_2019_{region}.tif'
GLAD_REGIONS = ('AUS', 'NAFR', 'NAM', 'NASIA', 'SAFR', 'SAM', 'SASIA')
# GLAD codes water, snow and ice, and no data as 101-103, above heights of 0-60 m.
GLAD_MAX_HEIGHT = 100
#: The radius of a one-hectare disc, in metres.
PLOT_RADIUS = 56.42
METRES_PER_DEGREE = 111_320
# Points are read in groups whose centres share a block of this many pixels on a side.
BLOCK = 2048
CROP_ROWS = 1024
# Reading a cropped region's rows in order, GDAL fetches up to this many bytes in one request. NASA's protected files
# redirect to the Earthdata login, which GDAL answers from ~/.netrc, keeping the session cookie it is given.
EARTHDATA_COOKIES = str(Path(tempfile.gettempdir()) / 'gedi_calibration_earthdata_cookies.txt')
REMOTE_ENV = {**GDAL_ENV, 'CPL_VSIL_CURL_CHUNK_SIZE': str(10 * 2 ** 20), 'GDAL_HTTP_NETRC': 'YES',
              'GDAL_HTTP_COOKIEFILE': EARTHDATA_COOKIES, 'GDAL_HTTP_COOKIEJAR': EARTHDATA_COOKIES}


@dataclass(frozen=True)
class Source:
    """A covariate map: ESA CCI Biomass v7 of a year (Mg/ha), GEDI L4B gridded biomass 2019-2023 (Mg/ha), GLAD forest
    height 2019 (m), or a GeoTIFF's first band."""
    kind: str
    year: int = None
    path: str = None

    @property
    def valid_max(self):
        return GLAD_MAX_HEIGHT if self.kind == 'glad' else None

    @property
    def valid_min(self):
        """L4B marks cells without enough footprints -9999."""
        return 0 if self.kind == 'l4b' else None

    def describe(self):
        if self.kind == 'cci':
            return f'ESA CCI Biomass v7.0, {self.year}'
        if self.kind == 'l4b':
            return 'GEDI L4B gridded biomass V2.1, 2019-2023'
        return 'GLAD GEDI-Landsat forest height 2019' if self.kind == 'glad' else self.path


def local_raster(source, bounds, directory):
    """A GeoTIFF covering the (west, south, east, north) box: the user's own file as it is, a remote map cropped into
    `directory` the first time it is asked for. Raises FileNotFoundError when no part of the map can be read."""
    if source.kind == 'file':
        return Path(source.path)
    digest = hashlib.sha1(json.dumps([source.kind, source.year, [round(b, 6) for b in bounds]]).encode()).hexdigest()
    path = Path(directory) / f'{source.kind}_{digest[:12]}.tif'
    if not path.exists():
        crop(_urls(source, bounds), bounds, path)
    return path


def _urls(source, bounds):
    if source.kind == 'cci':
        return cci_tiles(bounds, source.year)
    return [L4B_URL] if source.kind == 'l4b' else [glad_region(bounds)]


def cci_tiles(bounds, year):
    """The CCI tiles covering the box. Each is named by its north-west corner."""
    west, south, east, north = bounds
    size = CCI_TILE_DEGREES
    norths = range(math.ceil(south / size + 1e-9) * size, math.ceil(north / size) * size + 1, size)
    wests = range(math.floor(west / size) * size, math.floor(east / size - 1e-9) * size + 1, size)
    return [CCI_URL.format(year=year, tile=f'{"N" if n >= 0 else "S"}{abs(n):02d}{"E" if w >= 0 else "W"}{abs(w):03d}')
            for n in norths for w in wests]


def glad_region(bounds):
    """The GLAD continental file containing the box."""
    west, south, east, north = bounds
    with rasterio.Env(**GDAL_ENV):
        for region in GLAD_REGIONS:
            url = GLAD_URL.format(region=region)
            with rasterio.open('/vsicurl/' + url) as raster:
                left, bottom, right, top = raster.bounds
            if left <= west and bottom <= south and right >= east and top >= north:
                return url
    raise FileNotFoundError(f'No GLAD forest height file covers {bounds}')


def crop(urls, bounds, path):
    """The (west, south, east, north) box, in degrees, cut from maps on one grid, such as a product's tiles, written to
    `path` on that grid. Unreadable maps are skipped, as a product leaves out tiles of open sea; where none covers, the
    crop holds no data."""
    with rasterio.Env(**REMOTE_ENV):
        sources = [raster for raster in map(_opened, urls) if raster is not None]
        if not sources:
            raise FileNotFoundError(urls[0])
        try:
            _write_crop(sources, bounds, Path(path))
        finally:
            for raster in sources:
                raster.close()


def values_at(path, lon, lat, radius=PLOT_RADIUS, valid_max=None, valid_min=None):
    """The raster's mean over a disc of `radius` metres around each point, or its value at the point for radius 0;
    NaN where it holds no valid value. Values above `valid_max` or below `valid_min` are codes, not measurements."""
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    offsets = _disc(radius)
    samples = np.full((len(lon), len(offsets)), np.nan)
    with rasterio.Env(**GDAL_ENV), rasterio.open(path) as raster:
        rows, cols = _pixels(raster, lon, lat, offsets * radius)
        blocks = (rows[:, 0] // BLOCK) * (raster.width // BLOCK + 1) + cols[:, 0] // BLOCK
        for block in np.unique(blocks):
            group = np.flatnonzero(blocks == block)
            samples[group] = _read_group(raster, rows[group], cols[group], valid_max, valid_min)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(samples, axis=1) if len(lon) else np.array([])


def _opened(url):
    try:
        return rasterio.open('/vsicurl/' + url if url.startswith(('http://', 'https://')) else url)
    except rasterio.errors.RasterioIOError:
        return None


def _write_crop(sources, bounds, path):
    first = sources[0]
    grid = first.transform
    if not first.crs.is_geographic:
        from rasterio.warp import transform_bounds
        bounds = transform_bounds('EPSG:4326', first.crs, *bounds, densify_pts=21)
    west, south, east, north = bounds
    col0, row0 = math.floor((west - grid.c) / grid.a), math.floor((north - grid.f) / grid.e)
    width, height = math.ceil((east - grid.c) / grid.a) - col0, math.ceil((south - grid.f) / grid.e) - row0
    transform = grid @ Affine.translation(col0, row0)
    dtype = first.dtypes[0]
    nodata = first.nodata if first.nodata is not None else _fill(dtype)
    profile = {'driver': 'GTiff', 'dtype': dtype, 'count': 1, 'width': width, 'height': height, 'crs': first.crs,
               'transform': transform, 'nodata': nodata, 'tiled': True, 'blockxsize': 512, 'blockysize': 512,
               'compress': 'deflate', 'sparse_ok': True}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.part.tif')
    with rasterio.open(partial, 'w', **profile) as out:
        for raster in sources:
            col_offset = round((raster.transform.c - transform.c) / grid.a)
            row_offset = round((raster.transform.f - transform.f) / grid.e)
            cols = range(max(0, -col_offset), min(raster.width, width - col_offset))
            rows = range(max(0, -row_offset), min(raster.height, height - row_offset))
            for start in range(rows.start, rows.stop, CROP_ROWS):
                stop = min(start + CROP_ROWS, rows.stop)
                window = Window(cols.start, start, len(cols), stop - start)
                if window.width <= 0 or window.height <= 0:
                    continue
                values = raster.read(1, window=window, masked=True).filled(nodata)
                out.write(values, 1, window=Window(cols.start + col_offset, start + row_offset, *values.shape[::-1]))
    partial.rename(path)


def _fill(dtype):
    return float('nan') if np.issubdtype(np.dtype(dtype), np.floating) else np.iinfo(np.dtype(dtype)).max


def _disc(radius):
    """Offsets within the unit disc on a 7 x 7 lattice, so a mean over them approximates the area-weighted mean."""
    if radius == 0:
        return np.zeros((1, 2))
    steps = (np.arange(7) + 0.5) / 7 * 2 - 1
    dx, dy = (a.ravel() for a in np.meshgrid(steps, steps))
    inside = dx ** 2 + dy ** 2 <= 1
    return np.column_stack([dx[inside], dy[inside]])


def _pixels(raster, lon, lat, offsets):
    if raster.crs.is_geographic:
        x = lon[:, None] + offsets[:, 0] / (METRES_PER_DEGREE * np.cos(np.radians(lat)))[:, None]
        y = lat[:, None] + offsets[:, 1] / METRES_PER_DEGREE
    else:
        from pyproj import Transformer
        px, py = Transformer.from_crs('EPSG:4326', raster.crs, always_xy=True).transform(lon, lat)
        x, y = px[:, None] + offsets[:, 0], py[:, None] + offsets[:, 1]
    cols, rows = ~raster.transform @ (x, y)
    return np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)


def _read_group(raster, rows, cols, valid_max, valid_min=None):
    inside = (rows >= 0) & (rows < raster.height) & (cols >= 0) & (cols < raster.width)
    values = np.full(rows.shape, np.nan)
    if not inside.any():
        return values
    row0, row1 = rows[inside].min(), rows[inside].max() + 1
    col0, col1 = cols[inside].min(), cols[inside].max() + 1
    data = raster.read(1, window=Window(col0, row0, col1 - col0, row1 - row0), masked=True)
    data = data.astype(float).filled(np.nan)
    if valid_max is not None:
        data[data > valid_max] = np.nan
    if valid_min is not None:
        data[data < valid_min] = np.nan
    values[inside] = data[rows[inside] - row0, cols[inside] - col0]
    return values
