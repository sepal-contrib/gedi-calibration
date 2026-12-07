import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from component.scripts import shots as gedi_shots
from component.scripts.shots import (
    InsideBox,
    NearPlots,
    ShotFilter,
    granule_key,
    load,
    read_by_shot,
    read_l2a,
    read_rh,
    search_boxes,
)

BOX = InsideBox((-62.0, -23.0, -60.0, -21.0))


def test_reads_shots_inside_the_box_passing_a_quality_flag_and_not_degraded(tmp_path):
    with mock_l2a(tmp_path, lat=[-20.5, -22.0, -22.1, -22.2, -24.0], rel3=[1, 1, 0, 0, 1], rel2=[1, 0, 1, 0, 1],
                  degrade=[0, 0, 0, 0, 0]) as h5:
        shots = read_l2a(h5, BOX)

    assert shots['latitude'].tolist() == [-22.0, -22.1]
    assert shots['rh91'].tolist() == [910, 910]
    assert shots['year'].tolist() == [2020, 2020]


def test_degraded_shots_are_not_kept(tmp_path):
    with mock_l2a(tmp_path, lat=[-22.0, -22.1], rel3=[1, 1], rel2=[1, 1], degrade=[1, 0]) as h5:
        shots = read_l2a(h5, BOX)

    assert shots['latitude'].tolist() == [-22.1]


def test_power_beams_are_marked(tmp_path):
    with mock_l2a(tmp_path, lat=[-22.0], rel3=[1], rel2=[1], degrade=[0], beam='BEAM0101') as h5:
        assert read_l2a(h5, BOX)['power'].tolist() == [True]


def test_load_applies_the_shot_filter_and_converts_heights_to_metres(tmp_path):
    with mock_l2a(tmp_path, lat=[-22.0, -22.1, -22.2], rel3=[1, 1, 1], rel2=[1, 1, 1], degrade=[0, 0, 0],
                  sensitivity=[0.97, 0.93, 0.97], leaf_off=[0, 0, 1]) as h5:
        read_l2a(h5, BOX).to_parquet(tmp_path / 'cache.parquet')

    shots = load(tmp_path / 'cache.parquet', ShotFilter())
    everything = load(tmp_path / 'cache.parquet', ShotFilter(min_sensitivity=None, leaf_on_only=False))

    assert shots['latitude'].tolist() == [-22.0]
    assert shots['rh91'].tolist() == pytest.approx([9.1])
    assert len(everything) == 3


def test_load_reads_the_cached_granules_beside_other_files(tmp_path):
    with mock_l2a(tmp_path, lat=[-22.0, -22.1], rel3=[1, 1], rel2=[1, 1], degrade=[0, 0]) as h5:
        read_l2a(h5, BOX).to_parquet(tmp_path / 'granule.parquet')
    (tmp_path / 'granules.json').write_text('{}')

    assert len(load(tmp_path, ShotFilter())) == 2


def test_shortfall_counts_the_cached_shots_down_to_the_step_leaving_none(tmp_path):
    from shapely.geometry import box
    cache = tmp_path / 'near'
    cache.mkdir()
    with mock_l2a(tmp_path, lat=[-22.0, -22.1, -22.2], rel3=[1, 1, 1], rel2=[1, 1, 1], degrade=[0, 0, 0],
                  sensitivity=[0.97, 0.93, 0.97]) as h5:
        read_l2a(h5, BOX).to_parquet(cache / 'granule.parquet')

    counts = gedi_shots.shortfall(cache, ShotFilter(), region=box(10, 10, 11, 11))

    assert counts == {'granules': 1, 'cached': 3, 'passing': 2, 'in_region': 0}


def test_joins_fields_by_shot_number(tmp_path):
    with h5py.File(tmp_path / 'l4a.h5', 'w') as h5:
        h5['BEAM0000/shot_number'] = np.array([5, 6, 7, 8], dtype='uint64')
        h5['BEAM0000/agbd'] = np.array([50.0, 60.0, 70.0, 80.0], dtype='float32')
    with h5py.File(tmp_path / 'l4a.h5') as h5:
        joined = read_by_shot(h5, [8, 6], ['agbd'])

    assert dict(zip(joined['shot_number'], joined['agbd'])) == {6: 60.0, 8: 80.0}


def test_reads_only_shots_within_the_radius_of_a_plot(tmp_path):
    with mock_l2a(tmp_path, lat=[-22.0, -22.005, -22.02, -22.0], lon=[-61.0, -61.0, -61.0, -61.05],
                  rel3=[1, 1, 1, 1], rel2=[1, 1, 1, 1], degrade=[0, 0, 0, 0]) as h5:
        shots = read_l2a(h5, NearPlots(longitude=(-61.0,), latitude=(-22.0,), radius=1000))

    assert shots['latitude'].tolist() == [-22.0, -22.005]


def test_reads_shots_near_plots_far_apart_along_a_beam(tmp_path, monkeypatch):
    monkeypatch.setattr(gedi_shots, 'MAX_ROW_GAP', 2)
    lat = np.linspace(-20.0, -24.0, 41)
    with mock_l2a(tmp_path, lat=lat, rel3=[1] * 41, rel2=[1] * 41, degrade=[0] * 41) as h5:
        shots = read_l2a(h5, NearPlots(longitude=(-61.0, -61.0), latitude=(-20.0, -24.0), radius=1000))

    assert shots['latitude'].tolist() == pytest.approx([-20.0, -24.0])
    assert shots['rh91'].tolist() == [910, 910]


def test_light_fields_leave_out_heights_and_heights_are_read_by_row(tmp_path):
    with mock_l2a(tmp_path, lat=[-22.0, -22.1, -22.2], rel3=[1, 1, 1], rel2=[1, 1, 1], degrade=[0, 0, 0]) as h5:
        light = read_l2a(h5, BOX, heights=False)
        heights = read_rh(h5, light.iloc[[2]])

    assert not any(c.startswith('rh') for c in light.columns)
    assert heights['shot_number'].tolist() == light['shot_number'].iloc[[2]].tolist()
    assert heights['rh91'].tolist() == [910]


def test_a_granule_is_read_over_https_in_small_blocks_and_cached(tmp_path, monkeypatch):
    import earthaccess
    import fsspec

    source = mock_l2a(tmp_path, lat=[-22.0, -22.1], rel3=[1, 1], rel2=[1, 1], degrade=[0, 0]).path
    opened = []

    class Session:
        def open(self, url, **kwargs):
            opened.append((url, kwargs))
            return fsspec.filesystem('file').open(str(source), 'rb')

    monkeypatch.setattr(earthaccess, 'get_fsspec_https_session', Session)
    granule = 'https://x/GEDI02_A_2022001143248_O17303_04_T02454_02_004_03_V003.h5'
    path = tmp_path / 'GEDI02_A_2022001143248_O17303_04_T02454_02_004_03_V003.parquet'

    count = gedi_shots.cache_sample(granule, BOX, path)

    assert count == 2
    assert pd.read_parquet(path)['granule'].tolist() == [path.stem] * 2
    assert opened == [(granule, gedi_shots.OPEN_KWARGS)]


def test_a_failing_granule_reports_its_error_even_when_the_error_cannot_be_pickled():
    _, failed = gedi_shots.run({'granule': (fail_unpicklably,)}, workers=1, initializer=no_login, retry_delays=())

    assert 'ConnectionError: 403 Forbidden' in failed['granule']


def test_a_granule_failing_on_a_server_error_is_retried(tmp_path):
    attempts = tmp_path / 'attempts'

    results, failed = gedi_shots.run({'granule': (fail_once, str(attempts))}, workers=1, initializer=no_login,
                                     retry_delays=(0,))

    assert (results, failed) == ({'granule': 'read'}, {})


def test_a_stalled_granule_fails_without_holding_up_the_others():
    started = time.monotonic()

    results, failed = gedi_shots.run({'stalled': (time.sleep, 600), 'quick': (abs, -1)}, workers=2,
                                     initializer=no_login, timeout=2)

    assert results == {'quick': 1}
    assert 'TimeoutError' in failed['stalled']
    assert time.monotonic() - started < 30


def test_a_stalled_granule_does_not_keep_the_program_from_exiting():
    script = ('import time\n'
              'from component.scripts import shots\n'
              'print(shots.run({"stalled": (time.sleep, 600)}, workers=1, initializer=int, timeout=1))\n')
    started = time.monotonic()

    finished = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60)

    assert 'TimeoutError' in finished.stdout
    assert time.monotonic() - started < 30


def test_a_failure_does_not_show_the_signed_url_query():
    _, failed = gedi_shots.run({'granule': (fail_with_signed_url,)}, workers=1, initializer=no_login)

    assert 'https://x/granule.h5' in failed['granule']
    assert 'Signature' not in failed['granule'] and 'userid' not in failed['granule']


def test_searches_one_box_per_group_of_nearby_plots():
    boxes = search_boxes([-61.01, -61.02, -55.0], [-22.01, -22.02, -26.0], radius=1000)

    assert len(boxes) == 2
    west, south, east, north = boxes[0]
    assert west < -61.02 and east > -61.01 and south < -22.02 and north > -22.01


def test_l2a_and_l4a_granules_of_one_orbit_share_a_key():
    l2a = 'https://x/GEDI02_A.003/G/GEDI02_A_2019108080339_O01964_01_T05337_02_004_02_V003.h5'
    l4a = 'https://x/GEDI_L4A_AGB_Density_V2_1.GEDI04_A_2019108080412_O01964_01_T05337_02_002_02_V002.h5'

    assert granule_key(l2a) == granule_key(l4a) == 'O01964_01'


class mock_l2a:
    """An L2A file with one beam laid out as V3's data dictionary describes it."""

    def __init__(self, directory, lat, rel3, rel2, degrade, sensitivity=None, leaf_off=None, beam='BEAM0000',
                 lon=None):
        n = len(lat)
        self.path = directory / 'l2a.h5'
        with h5py.File(self.path, 'w') as h5:
            group = h5.create_group(beam)
            group.attrs['description'] = 'Full power beam' if beam == 'BEAM0101' else 'Coverage beam'
            group['lat_lowestmode'] = np.array(lat, dtype='float64')
            group['lon_lowestmode'] = np.array(lon, dtype='float64') if lon is not None else np.full(n, -61.0)
            group['shot_number'] = np.arange(n, dtype='uint64')
            group['delta_time'] = np.full(n, (pd.Timestamp('2020-06-01') - pd.Timestamp('2018-01-01')).total_seconds())
            group['sensitivity'] = np.array(sensitivity or [0.97] * n, dtype='float32')
            group['l2a_quality_flag_rel3'] = np.array(rel3, dtype='uint8')
            group['l2a_quality_flag_rel2'] = np.array(rel2, dtype='uint8')
            group['degrade_flag'] = np.array(degrade, dtype='uint8')
            group['land_cover_data/leaf_off_flag'] = np.array(leaf_off or [0] * n, dtype='uint8')
            group['solar_elevation'] = np.full(n, -10.0, dtype='float32')
            group['elev_lowestmode'] = np.full(n, 100.0, dtype='float32')
            group['rh'] = np.tile(np.arange(101, dtype='float32') / 10, (n, 1))

    def __enter__(self):
        self.file = h5py.File(self.path)
        return self.file

    def __exit__(self, *_):
        self.file.close()


def fail_unpicklably():
    import threading
    error = ConnectionError('403 Forbidden')
    error.headers = threading.Lock()
    raise error


def no_login():
    pass


class ServerError(Exception):
    status = 500


def fail_once(attempts):
    attempts = Path(attempts)
    if not attempts.exists():
        attempts.write_text('1')
        raise ServerError('Internal Server Error')
    return 'read'


def fail_with_signed_url():
    raise ValueError("403, url='https://x/granule.h5?A-userid=someone&Signature=abc'")
