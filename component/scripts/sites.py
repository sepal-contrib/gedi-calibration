"""What pairing reads at a plot or a shot: Copernicus GLO-30 elevation, Hansen GFC v1.13 loss year and a forest mask.

All three are read point by point over HTTP range requests (GDAL /vsicurl/), one tile open at a time.
"""
import math

import numpy as np
import pandas as pd
import rasterio

DEM_URL = 'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
HANSEN_LAYER_URL = ('https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/'
                    'Hansen_GFC-2025-v1.13_{layer}_{tile}.tif')
HANSEN_URL = HANSEN_LAYER_URL.replace('{layer}', 'lossyear')
LOSS_YEAR_BASE = 2000
#: Forest beyond the pairing distance read around a plot, so a patch reaching back toward the plot through a short
#: detour still counts as one; connections farther out are not seen.
PATCH_MARGIN = 500
EIGHT_CONNECTED = np.ones((3, 3), dtype=int)
STRIP_READING = {'GDAL_CACHEMAX': 512, 'CPL_VSIL_CURL_CHUNK_SIZE': 2 ** 20, 'VSI_CACHE': True,
                 'VSI_CACHE_SIZE': 2 ** 28}

GDAL_ENV = {'GDAL_DISABLE_READDIR_ON_OPEN': 'EMPTY_DIR', 'CPL_VSIL_CURL_ALLOWED_EXTENSIONS': '.tif', 'GDAL_HTTP_MAX_RETRY': '3'}


def elevation(lon, lat):
    """Copernicus GLO-30 elevation in metres; NaN where no tile exists (open sea)."""
    return _sampled(lon, lat, _dem_tile, nodata=np.nan)


def loss_year(lon, lat):
    """Hansen GFC v1.13 loss year as a calendar year, 0 where no loss is recorded."""
    loss = _sampled(lon, lat, _hansen_tile, nodata=0)
    return np.where(loss > 0, loss + LOSS_YEAR_BASE, 0).astype(int)


def in_forest(lon, lat, forest_mask):
    """True where the forest mask raster is above 0; everywhere when there is no mask."""
    if forest_mask is None:
        return np.ones(len(lon), dtype=bool)
    with rasterio.Env(**GDAL_ENV), rasterio.open(forest_mask) as raster:
        xs, ys = _in_crs(lon, lat, raster.crs)
        values = np.array([v[0] for v in raster.sample(zip(xs, ys), masked=True)], dtype=object)
    return np.array([v is not np.ma.masked and v > 0 for v in values])


def disturbed(plot_year, shot_year, plot_loss, shot_loss):
    """Hansen records loss at the plot or the shot in a year from the plot's to the shot's, either way round."""
    start = np.minimum(plot_year, shot_year)
    end = np.maximum(plot_year, shot_year)

    def within(loss):
        return (loss > 0) & (loss >= start) & (loss <= end)
    return within(plot_loss) | within(shot_loss)


def same_patch(plot, plot_xy, plot_year, shot_xy, radius, min_cover, forest_mask=None):
    """For each candidate pair, whether plot and shot lie in one 8-connected patch of forest, as Bullock et al.
    require, or of non-forest for a plot outside forest, so zero-biomass plots on cleared land still pair.

    `plot` numbers the candidates' plots, `plot_xy` and `shot_xy` are their (longitude, latitude) rows. Forest is the
    forest mask above 0 where one is given; otherwise Hansen tree cover in 2000 at or above `min_cover` percent, less
    the loss recorded before the plot's year. It is read in a window `radius` + `PATCH_MARGIN` metres around each
    plot."""
    plot = np.asarray(plot)
    result = np.zeros(len(plot), dtype=bool)
    first = {index: np.flatnonzero(plot == index)[0] for index in np.unique(plot)}
    # Hansen tiles are stored in one-row strips: plots taken north to south share the cached rows of their neighbours.
    order = sorted(first, key=lambda index: -plot_xy[first[index]][1])
    with rasterio.Env(**GDAL_ENV, **STRIP_READING), _Rasters() as rasters:
        for index in order:
            rows = np.flatnonzero(plot == index)
            lon, lat = plot_xy[rows[0]]
            half = radius + PATCH_MARGIN
            if forest_mask:
                forest, transform, crs = _mask_window(rasters, forest_mask, lon, lat, half)
            else:
                forest, transform, crs = _hansen_forest(rasters, lon, lat, half, plot_year[rows[0]], min_cover)
            result[rows] = connected(forest, _pixels(transform, crs, [(lon, lat)])[0],
                                     _pixels(transform, crs, shot_xy[rows]))
    return result


def connected(forest, start, ends):
    """Whether each (row, col) of `ends` lies in the 8-connected patch holding `start`: of forest for a start in
    forest, of non-forest otherwise, so a pair never straddles a forest edge. False off the array."""
    from scipy import ndimage
    rows, cols = forest.shape
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        return np.zeros(len(ends), dtype=bool)
    labels, _ = ndimage.label(forest == forest[start], structure=EIGHT_CONNECTED)
    patch = labels[start]
    return np.array([0 <= row < rows and 0 <= col < cols and labels[row, col] == patch for row, col in ends],
                    dtype=bool)


def _hansen_forest(rasters, lon, lat, half, year, min_cover):
    from rasterio.merge import merge
    bounds = _degree_bounds(lon, lat, half)
    cover, transform = merge(rasters.tiles('treecover2000', bounds), bounds=bounds)
    loss, _ = merge(rasters.tiles('lossyear', bounds), bounds=bounds)
    lost = (loss[0] > 0) & (loss[0].astype(int) + LOSS_YEAR_BASE < year)
    return (cover[0] >= min_cover) & ~lost, transform, 'EPSG:4326'


def _mask_window(rasters, path, lon, lat, half):
    from rasterio.windows import from_bounds
    raster = rasters.open(path)
    (x,), (y,) = _in_crs([lon], [lat], raster.crs)
    size = half if raster.crs.is_projected else half / 111_320
    window = from_bounds(x - size, y - size, x + size, y + size, raster.transform).round_offsets().round_lengths()
    values = raster.read(1, window=window, boundless=True, masked=True)
    return values.filled(0) > 0, raster.window_transform(window), raster.crs


def _pixels(transform, crs, xy):
    from rasterio.transform import rowcol
    xy = np.asarray(xy, dtype=float)
    xs, ys = _in_crs(xy[:, 0], xy[:, 1], crs)
    rows, cols = rowcol(transform, xs, ys)
    return list(zip(np.atleast_1d(rows), np.atleast_1d(cols)))


def _degree_bounds(lon, lat, metres):
    dlat = metres / 111_320
    dlon = metres / (111_320 * max(math.cos(math.radians(lat)), 0.01))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


class _Rasters:
    """Rasters opened once per call, closed together."""

    def __init__(self):
        self._open = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for raster in self._open.values():
            raster.close()

    def open(self, path):
        if path not in self._open:
            self._open[path] = rasterio.open(path)
        return self._open[path]

    def tiles(self, layer, bounds):
        west, south, east, north = bounds
        corners = {_hansen_tile(x, y) for x in (west, east) for y in (south, north)}
        urls = sorted(url.replace('_lossyear_', f'_{layer}_') for url in corners)
        return [self.open('/vsicurl/' + url) for url in urls]


def _sampled(lon, lat, tile_url, nodata):
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    result = np.full(len(lon), nodata, dtype=float)
    urls = pd.Series([tile_url(x, y) for x, y in zip(lon, lat)])
    with rasterio.Env(**GDAL_ENV):
        for url, rows in urls.groupby(urls).groups.items():
            rows = np.asarray(rows)
            try:
                with rasterio.open('/vsicurl/' + url) as raster:
                    samples = raster.sample(zip(lon[rows], lat[rows]), masked=True)
                    result[rows] = [nodata if v.mask.any() else float(v[0]) for v in samples]
            except rasterio.errors.RasterioIOError:
                pass
    return result


def _dem_tile(lon, lat):
    south, west = math.floor(lat), math.floor(lon)
    name = (f'Copernicus_DSM_COG_10_{"N" if south >= 0 else "S"}{abs(south):02d}_00_'
            f'{"E" if west >= 0 else "W"}{abs(west):03d}_00_DEM')
    return DEM_URL.format(name=name)


def _hansen_tile(lon, lat):
    north, west = math.ceil(lat / 10) * 10, math.floor(lon / 10) * 10
    return HANSEN_URL.format(tile=f'{abs(north):02d}{"N" if north >= 0 else "S"}_{abs(west):03d}{"E" if west >= 0 else "W"}')


def _in_crs(lon, lat, crs):
    from pyproj import Transformer
    return Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(np.asarray(lon), np.asarray(lat))
