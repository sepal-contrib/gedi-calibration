"""OlmoEarth v1.3 annual embeddings (Ai2): 10 m, 128 dimensions, one vector per calendar year, 2017-2025.

Public, anonymous Zarr v3 on Source Cooperative, one group per UTM zone in EPSG:326NN (southern northings are
negative), int8 quantized by a signed square root: dequantize before any arithmetic. The first 64 dimensions are an
embedding of their own. Licence: OlmoEarth Artifact License, which prohibits military and extractive uses and requires
crediting Ai2; maps made from the embeddings must carry those restrictions on.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pyproj import Transformer

STORE_URL = 's3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr'
ENDPOINT = 'https://data.source.coop'
LICENSE_URL = 'https://data.source.coop/olmoearth/olmoearth-v1-3-embeddings/LICENSE.txt'
NODATA = -128
CHUNK = 256


def open_store():
    import zarr
    from obstore.store import S3Store
    zarr.config.set({'array.sharding_coalesce_max_gap_bytes': 0})
    s3 = S3Store.from_url(STORE_URL, endpoint=ENDPOINT, skip_signature=True)
    return zarr.open_group(zarr.storage.ObjectStore(s3, read_only=True), mode='r')


def dequantize(q):
    q = np.asarray(q)
    v = np.where(q == NODATA, np.nan, q).astype('float32')
    return np.sign(v) * (np.abs(v) / 127.5) ** 2


def utm_zone(lon):
    return (np.floor((np.asarray(lon) + 180) / 6).astype(int) % 60) + 1


def available_years(root, zone):
    return root[f'utm{zone:02d}']['time'][:]


def embedding_year(years, available):
    """Each year, or the nearest year with embeddings."""
    available = np.sort(np.asarray(available))
    return np.clip(np.asarray(years), available[0], available[-1])


def chunk_cells(root, lon, lat):
    """The UTM zone and the 256-pixel chunk row and column holding each point."""
    zones = utm_zone(lon)
    cells = pd.DataFrame({'zone': zones, 'chunk_row': 0, 'chunk_col': 0})
    for zone in np.unique(zones):
        rows = zones == zone
        row, col = _pixels(root[f'utm{zone:02d}'], np.asarray(lon)[rows], np.asarray(lat)[rows])
        cells.loc[rows, 'chunk_row'], cells.loc[rows, 'chunk_col'] = row // CHUNK, col // CHUNK
    return cells


def sample(root, lon, lat, year, bands=128, workers=16):
    """Dequantized embeddings at points, (n, bands), NaN where there is none. Points are read one 256-pixel chunk at a
    time, in parallel, each chunk once however many points fall in it."""
    points = pd.DataFrame({'lon': lon, 'lat': lat, 'year': year})
    points['zone'] = utm_zone(points['lon'])
    result = np.full((len(points), bands), np.nan, dtype='float32')
    reads = []
    for (zone, year), rows in points.groupby(['zone', 'year']).groups.items():
        group = root[f'utm{zone:02d}']
        t = int(np.flatnonzero(group['time'][:] == year)[0])
        row, col = _pixels(group, points.loc[rows, 'lon'], points.loc[rows, 'lat'])
        cells = pd.DataFrame({'index': rows, 'row': row, 'col': col})
        for _, cell in cells.groupby([cells['row'] // CHUNK, cells['col'] // CHUNK]):
            reads.append((group['embeddings'], t, cell))

    def read(job):
        array, t, cell = job
        r0, c0 = cell['row'].min(), cell['col'].min()
        window = array[t, :bands, r0:cell['row'].max() + 1, c0:cell['col'].max() + 1]
        return cell['index'].to_numpy(), window[:, cell['row'] - r0, cell['col'] - c0].T
    with ThreadPoolExecutor(workers) as pool:
        for index, values in pool.map(read, reads):
            result[index] = dequantize(values)
    return result


def window(root, zone, year, bounds, bands=128):
    """Embedding read for a (west, south, east, north) box in the zone's UTM metres: (bands, rows, cols) dequantized,
    with the window's affine transform."""
    from rasterio.transform import Affine
    group = root[f'utm{zone:02d}']
    a, _, c, _, e, f = group.attrs['spatial:transform']
    west, south, east, north = bounds
    c0, c1 = int((west - c) // a), int(np.ceil((east - c) / a))
    r0, r1 = int((north - f) // e), int(np.ceil((south - f) / e))
    t = int(np.flatnonzero(group['time'][:] == year)[0])
    values = dequantize(group['embeddings'][t, :bands, r0:r1, c0:c1])
    return values, Affine(a, 0, c + c0 * a, 0, e, f + r0 * e)


def crs(zone):
    return f'EPSG:{32600 + zone}'


def _pixels(group, lon, lat):
    x, y = Transformer.from_crs('EPSG:4326', group.attrs['proj:code'], always_xy=True).transform(
        np.asarray(lon), np.asarray(lat))
    a, _, c, _, e, f = group.attrs['spatial:transform']
    return ((y - f) // e).astype(int), ((x - c) // a).astype(int)
