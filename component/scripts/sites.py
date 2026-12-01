"""What pairing reads at a plot or a shot: Copernicus GLO-30 elevation, Hansen GFC v1.13 loss year and a forest mask.

All three are read point by point over HTTP range requests (GDAL /vsicurl/), one tile open at a time.
"""
import math

import numpy as np
import pandas as pd
import rasterio

DEM_URL = 'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
HANSEN_URL = ('https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/'
              'Hansen_GFC-2025-v1.13_lossyear_{tile}.tif')
LOSS_YEAR_BASE = 2000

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
