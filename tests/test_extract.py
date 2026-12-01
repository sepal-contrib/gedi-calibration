import geopandas as gpd
import pytest
from shapely.geometry import box

from component.model.state_manager import AppState
from component.parameter import WORK_DIR
from component.scripts import extract, pipeline, shots

PLOTS_CSV = 'data/synthetic_paraguay_nfi_plots.csv'


def test_extracts_into_the_caches_the_app_reads(tmp_path, monkeypatch):
    region_file = tmp_path / 'region.geojson'
    gpd.GeoDataFrame(geometry=[box(-62.6, -27.6, -54.2, -19.3)], crs=4326).to_file(region_file)
    planned = []
    monkeypatch.setattr(pipeline, 'plan_extraction',
                        lambda request: planned.append(request) or pipeline.Extraction(0, 0, 0, {}))

    with pytest.raises(SystemExit) as exited:
        extract.main(['run', '--plots', PLOTS_CSV, '--region-file', str(region_file)])

    state = AppState()
    columns = pipeline.guess_columns(pipeline.read_columns(PLOTS_CSV))
    state.set_plots(pipeline.read_plots(PLOTS_CSV, columns), pipeline.read_region(path=region_file))
    assert exited.value.code == 0
    assert (planned[0].near_dir, planned[0].sample_dir) == (state.near_dir, state.sample_dir)
    assert planned[0].near_dir.is_relative_to(WORK_DIR)


def test_direct_access_reads_from_the_archives_buckets(tmp_path, monkeypatch):
    monkeypatch.setenv(shots.DIRECT_ACCESS_ENV, '')
    monkeypatch.setattr(pipeline, 'plan_extraction', lambda request: pipeline.Extraction(0, 0, 0, {}))
    region_file = tmp_path / 'region.geojson'
    gpd.GeoDataFrame(geometry=[box(-62.6, -27.6, -54.2, -19.3)], crs=4326).to_file(region_file)

    with pytest.raises(SystemExit):
        extract.main(['run', '--plots', PLOTS_CSV, '--region-file', str(region_file), '--work-dir', str(tmp_path),
                      '--direct-access'])

    assert shots.os.environ[shots.DIRECT_ACCESS_ENV] == '1'
