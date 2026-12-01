"""A GeoTIFF map drawn as one PNG for an ipyleaflet ImageOverlay.

Serving tiles from a local raster under `solara run` takes a tile server and a route mounted for it; a map of a few
thousand km² fits in one image instead.
"""
import base64
import io

import numpy as np

MAX_PIXELS = 1500
COLORMAP = 'YlGn'


def png_overlay(path, colormap=COLORMAP):
    """The raster warped to EPSG:4326 at most MAX_PIXELS on a side, as a PNG data URL with its ((south, west),
    (north, east)) bounds and the value range it is stretched over."""
    import rasterio
    from matplotlib import colormaps
    from PIL import Image
    from rasterio.transform import Affine
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import calculate_default_transform

    with rasterio.open(path) as source:
        transform, width, height = calculate_default_transform(source.crs, 'EPSG:4326', source.width, source.height,
                                                               *source.bounds)
        scale = max(width, height) / MAX_PIXELS
        if scale > 1:
            width, height = int(width / scale), int(height / scale)
            transform = transform * Affine.scale(scale)
        with WarpedVRT(source, crs='EPSG:4326', transform=transform, width=width, height=height,
                       nodata=np.nan) as warped:
            values = warped.read(1)
            west, south, east, north = warped.bounds
    finite = np.isfinite(values)
    vmin, vmax = (0.0, float(np.nanpercentile(values, 99))) if finite.any() else (0.0, 1.0)
    rgba = colormaps[colormap]((np.clip(values, vmin, vmax) - vmin) / max(vmax - vmin, 1e-9), bytes=True)
    rgba[~finite, 3] = 0
    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format='PNG')
    url = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()
    return url, ((south, west), (north, east)), (vmin, vmax)
