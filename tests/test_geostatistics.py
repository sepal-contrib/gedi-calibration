import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from component.scripts import geostatistics
from component.scripts.covariates import Source
from component.scripts.geostatistics import AreaRequest, FitRequest, ModelSettings

needs_inla = pytest.mark.skipif(geostatistics.missing_r_packages() != [], reason='R-INLA is not installed')


def test_a_grid_point_in_two_areas_is_one_point_belonging_to_both():
    areas = gpd.GeoSeries([box(0, 0, 3000, 2000), box(2000, 0, 4000, 2000)])

    points, members = geostatistics.grid(areas, 1000)

    assert len(points) == 8
    shared = members.groupby('point')['area'].nunique()
    assert points.loc[shared[shared == 2].index - 1, 'x'].tolist() == [2500, 2500]
    assert members.groupby('area')['point'].size().tolist() == [6, 4]


def test_a_grid_of_values_is_written_at_its_points(tmp_path):
    x, y = np.array([500, 2500, 500]), np.array([500, 500, 1500])

    path = geostatistics.write_grid(x, y, [1.0, 2.0, 3.0], 1000, tmp_path / 'grid.tif')

    with rasterio.open(path) as raster:
        assert np.array_equal(raster.read(1), [[3.0, np.nan, np.nan], [1.0, np.nan, 2.0]], equal_nan=True)
        assert raster.bounds.left == 0 and raster.bounds.top == 2000


@needs_inla
def test_estimates_area_means_close_to_the_biomass_the_covariates_imply(tmp_path):
    biomass, height = covariate_maps(tmp_path)
    plots = synthetic_plots(400)
    settings = ModelSettings(biomass=Source('file', path=str(biomass)), height=Source('file', path=str(height)),
                             max_edge_km=8, samples=60)

    fitted = geostatistics.fit(FitRequest(plots, REGION, settings, tmp_path / 'work'))
    estimate = geostatistics.estimate(fitted, AreaRequest(str(areas_file(tmp_path)), 'name', 2, None, tmp_path / 'out'))

    assert fitted.summary['training'] == 360 and fitted.summary['holdout']['plots'] == 40
    assert fitted.plots.loc[fitted.plots['holdout'], 'predicted'].notna().all()
    table = estimate.areas.set_index('name')
    assert table.loc['west', 'mean'] == pytest.approx(true_mean(0.0, 0.5), rel=0.1)
    assert table.loc['east', 'mean'] == pytest.approx(true_mean(0.5, 1.0), rel=0.1)
    assert (table['q025'] < table['mean']).all() and (table['mean'] < table['q975']).all()
    assert estimate.mean_path.exists() and estimate.sd_path.exists()


@needs_inla
def test_an_area_without_forest_has_no_estimate(tmp_path):
    biomass, height = covariate_maps(tmp_path)
    settings = ModelSettings(biomass=Source('file', path=str(biomass)), height=Source('file', path=str(height)),
                             max_edge_km=8, samples=20, holdout=0)
    fitted = geostatistics.fit(FitRequest(synthetic_plots(200), REGION, settings, tmp_path / 'work'))

    estimate = geostatistics.estimate(fitted, AreaRequest(str(areas_file(tmp_path)), 'name', 2,
                                                          str(west_forest_mask(tmp_path)), tmp_path / 'out'))

    table = estimate.areas.set_index('name')
    assert table.loc['west', 'mean'] > 0
    assert np.isnan(table.loc['east', 'mean'])


REGION = box(10.0, 0.0, 11.0, 1.0)
PIXEL = 0.001


def covariate_maps(directory):
    """A biomass map rising from west to east and a height map rising from south to north."""
    columns, rows = np.meshgrid(np.arange(1000), np.arange(1000))
    return (degree_raster(directory / 'biomass.tif', 50 + 0.2 * columns),
            degree_raster(directory / 'height.tif', 10 + 0.02 * (999 - rows)))


def true_mean(west_fraction, east_fraction):
    """The mean of (2 + 0.04 biomass + 0.25 height)^2 over a band of the region's columns."""
    columns, rows = np.meshgrid(np.arange(int(west_fraction * 1000), int(east_fraction * 1000)), np.arange(1000))
    return float(np.mean((2 + 0.04 * (50 + 0.2 * columns) + 0.25 * (10 + 0.02 * (999 - rows))) ** 2))


def synthetic_plots(count):
    rng = np.random.default_rng(5)
    lon, lat = rng.uniform(10.02, 10.98, count), rng.uniform(0.02, 0.98, count)
    columns, rows = (lon - 10.0) / PIXEL, (1.0 - lat) / PIXEL
    root = 2 + 0.04 * (50 + 0.2 * columns) + 0.25 * (10 + 0.02 * (999 - rows)) + rng.normal(0, 0.5, count)
    return pd.DataFrame({'plot_id': range(count), 'longitude': lon, 'latitude': lat, 'year': 2020,
                         'value': np.maximum(root, 0) ** 2})


def areas_file(directory):
    path = directory / 'areas.gpkg'
    gpd.GeoDataFrame({'name': ['west', 'east']}, geometry=[box(10.0, 0.0, 10.5, 1.0), box(10.5, 0.0, 11.0, 1.0)],
                     crs=4326).to_file(path)
    return path


def west_forest_mask(directory):
    columns = np.tile(np.arange(1000), (1000, 1))
    return degree_raster(directory / 'forest.tif', (columns < 500).astype('float32'))


def degree_raster(path, values):
    with rasterio.open(path, 'w', driver='GTiff', dtype='float32', count=1, width=1000, height=1000,
                       crs='EPSG:4326', transform=from_origin(10.0, 1.0, PIXEL, PIXEL)) as out:
        out.write(np.asarray(values, dtype='float32'), 1)
    return path
