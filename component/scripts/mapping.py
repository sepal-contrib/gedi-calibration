"""A regressor from embeddings to footprint biomass, validated by spatial blocks, and the map it predicts.

This is SEPAL's step, not Bullock's estimator: Bullock estimated area means with standard errors using GEDI's hybrid
estimator. A random-forest map carries no such uncertainty.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from . import embeddings

SEED = 1


def random_forest(seed=SEED):
    return RandomForestRegressor(n_estimators=300, max_features=1 / 3, min_samples_leaf=2, n_jobs=-1, random_state=seed)


def block_cross_validation(x, y, blocks, make_model=random_forest, folds=5):
    """Out-of-fold predictions with whole blocks withheld in turn, and the per-fold and overall RMSE, bias and R²."""
    predictions = np.full(len(y), np.nan)
    rows = []
    for fold, (train, test) in enumerate(GroupKFold(folds).split(x, y, blocks)):
        predictions[test] = make_model().fit(x[train], y[train]).predict(x[test])
        rows.append({'fold': fold, 'footprints': len(test), **_scores(y[test], predictions[test])})
    rows.append({'fold': 'all', 'footprints': len(y), **_scores(y, predictions)})
    return predictions, pd.DataFrame(rows)


def predict_map(model, root, zone, year, bounds, path, bands=128, block=1024):
    """Predict over the (west, south, east, north) box, in the zone's UTM metres, block by block into a GeoTIFF of
    Mg/ha, nodata NaN where there is no embedding."""
    import rasterio
    from rasterio.windows import Window
    west, south = np.floor(np.asarray(bounds[:2]) / 10) * 10
    east, north = np.ceil(np.asarray(bounds[2:]) / 10) * 10
    size = block * 10
    _, transform = embeddings.window(root, zone, year, (west, north - 10, west + 10, north), bands=1)
    width, height = int(np.ceil((east - west) / 10)), int(np.ceil((north - south) / 10))
    profile = {'driver': 'GTiff', 'dtype': 'float32', 'count': 1, 'width': width, 'height': height, 'nodata': np.nan,
               'crs': embeddings.crs(zone), 'transform': transform, 'tiled': True, 'blockxsize': 512,
               'blockysize': 512, 'compress': 'deflate', 'predictor': 3}
    with rasterio.open(path, 'w', **profile) as out:
        for top in np.arange(north, south, -size):
            for left in np.arange(west, east, size):
                box = (left, max(top - size, south), min(left + size, east), top)
                values, _ = embeddings.window(root, zone, year, box, bands=bands)
                out.write(_predicted(model, values)[None],
                          window=Window(int((left - west) / 10), int((north - top) / 10), values.shape[2], values.shape[1]))
    return path


def _predicted(model, values):
    nb, rows, cols = values.shape
    pixels = values.reshape(nb, -1).T
    valid = np.isfinite(pixels).all(axis=1)
    out = np.full(len(pixels), np.nan, dtype='float32')
    if valid.any():
        out[valid] = model.predict(pixels[valid])
    return out.reshape(rows, cols)


def _scores(y, predicted):
    errors = predicted - y
    return {
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'bias': float(np.mean(errors)),
        'r2': float(1 - np.sum(errors ** 2) / np.sum((y - y.mean()) ** 2)),
    }
