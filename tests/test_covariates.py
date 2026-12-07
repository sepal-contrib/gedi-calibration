import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from component.scripts import covariates

PIXEL = 0.001
CODE = 5000


def test_a_value_is_the_mean_over_a_one_hectare_disc_rather_than_the_pixel_under_the_point(tmp_path):
    path = column_raster(tmp_path)

    centre = covariates.values_at(path, [10.5], [0.5], radius=0)[0]
    mean = covariates.values_at(path, [10.5], [0.5])[0]

    assert centre == 500
    assert mean == pytest.approx(499.5, abs=0.1)


def test_codes_above_the_valid_range_and_nodata_are_not_values(tmp_path):
    path = column_raster(tmp_path, nodata_columns=(0, 200), code_columns=(400, 600))

    values = covariates.values_at(path, [10.1, 10.5, 10.8], [0.5, 0.5, 0.5], valid_max=CODE - 1)

    assert np.isnan(values[:2]).all() and np.isfinite(values[2])


def test_l4b_cells_without_enough_footprints_are_not_values_even_when_the_file_names_no_nodata(tmp_path):
    path = tmp_path / 'l4b.tif'
    values = np.full((10, 10), 80, dtype='float32')
    values[:, :5] = -9999
    with rasterio.open(path, 'w', driver='GTiff', dtype='float32', count=1, width=10, height=10, crs='EPSG:4326',
                       transform=from_origin(10.0, 1.0, PIXEL, PIXEL)) as out:
        out.write(values, 1)
    l4b = covariates.Source('l4b')

    read = covariates.values_at(path, [10.002, 10.008], [0.995, 0.995], radius=0, valid_min=l4b.valid_min)

    assert np.isnan(read[0]) and read[1] == 80


def test_points_outside_the_raster_have_no_value(tmp_path):
    path = column_raster(tmp_path)

    assert np.isnan(covariates.values_at(path, [30.0], [0.5])).all()


def test_reads_a_projected_raster_at_points_given_in_degrees(tmp_path):
    path = tmp_path / 'projected.tif'
    with rasterio.open(path, 'w', driver='GTiff', dtype='float32', count=1, width=100, height=100, crs='EPSG:6933',
                       transform=from_origin(0, 5000, 100, 100)) as out:
        out.write(np.full((100, 100), 7, dtype='float32'), 1)

    assert covariates.values_at(path, [0.03], [0.0001]) == pytest.approx([7])


def test_a_crop_joins_tiles_on_one_grid_and_skips_missing_ones(tmp_path):
    west_tile = column_raster(tmp_path / 'w', west=10.0)
    east_tile = column_raster(tmp_path / 'e', west=11.0, offset=1000)
    path = tmp_path / 'crop.tif'

    covariates.crop([str(west_tile), str(tmp_path / 'missing.tif'), str(east_tile)], (10.5, 0.2, 11.5, 0.8), path)

    assert covariates.values_at(path, [10.7505, 11.2505], [0.5, 0.5], radius=0).tolist() == [750, 1250]
    with rasterio.open(path) as crop:
        assert (crop.bounds.left, crop.bounds.right) == pytest.approx((10.5, 11.5))


def test_a_crop_of_a_projected_map_covers_the_box_given_in_degrees(tmp_path):
    source = tmp_path / 'ease.tif'
    values = np.tile(np.arange(1000, dtype='float32'), (1000, 1))
    with rasterio.open(source, 'w', driver='GTiff', dtype='float32', count=1, width=1000, height=1000, crs='EPSG:6933',
                       transform=from_origin(0, 1_000_000, 1000, 1000), nodata=-9999) as out:
        out.write(values, 1)
    path = tmp_path / 'crop.tif'

    covariates.crop([str(source)], (1.0, 1.0, 2.0, 2.0), path)

    with rasterio.open(path) as crop:
        assert crop.crs == 'EPSG:6933' and crop.width < 200
    assert covariates.values_at(path, [1.5], [1.5], radius=0) == covariates.values_at(source, [1.5], [1.5], radius=0)


def test_a_crop_of_no_readable_map_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        covariates.crop([str(tmp_path / 'missing.tif')], (10.5, 0.2, 11.5, 0.8), tmp_path / 'crop.tif')


def test_names_the_cci_tiles_by_their_north_west_corners():
    tiles = covariates.cci_tiles((100.08, 13.9, 107.7, 22.5), 2020)

    assert [url.rsplit('/', 1)[1][:7] for url in tiles] == ['N20E100', 'N30E100']
    assert '/2020/' in tiles[0] and tiles[0].endswith('-2020-fv7.0.tif')


def test_names_tiles_south_and_west_of_zero():
    tiles = covariates.cci_tiles((-61.0, -23.0, -59.0, -21.0), 2020)

    assert sorted(url.rsplit('/', 1)[1][:7] for url in tiles) == ['S20W060', 'S20W070']


def column_raster(directory, west=10.0, offset=0, nodata_columns=None, code_columns=None):
    """One degree square of 0.001° pixels from `west`, each holding its column number plus `offset`."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'raster.tif'
    values = np.tile(np.arange(1000, dtype='float32') + offset, (1000, 1))
    if nodata_columns:
        values[:, slice(*nodata_columns)] = -9999
    if code_columns:
        values[:, slice(*code_columns)] = CODE
    with rasterio.open(path, 'w', driver='GTiff', dtype='float32', count=1, width=1000, height=1000,
                       crs='EPSG:4326', transform=from_origin(west, 1.0, PIXEL, PIXEL), nodata=-9999) as out:
        out.write(values, 1)
    return path
