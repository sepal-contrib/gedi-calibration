import json
import uuid

import pandas as pd
import pytest

from component.scripts import shot_store
from component.scripts.shots import direct_url

NEAR = 'near_plots_abc/l2a_l4a'
SAMPLE = 'sample_def'


def test_pulled_shots_match_the_pushed_cache(tmp_path, store):
    source = cache(tmp_path / 'source', {f'{NEAR}/G1.parquet': 3, f'{SAMPLE}/G2.parquet': 2},
                   granules={'G2': {'l2a': 'https://l2a/G2.h5'}})

    pushed = shot_store.push(source, store)
    pulled = shot_store.pull(store, tmp_path / 'target')

    assert (pushed, pulled) == (2, 2)
    for name in (f'{NEAR}/G1.parquet', f'{SAMPLE}/G2.parquet'):
        assert pd.read_parquet(tmp_path / 'target' / name).equals(pd.read_parquet(source / name))
    assert json.loads((tmp_path / 'target' / SAMPLE / 'granules.json').read_text()) == {
        'G2': {'l2a': 'https://l2a/G2.h5'}}
    assert not list((tmp_path / 'target').rglob('*.part'))


def test_only_missing_granules_are_copied(tmp_path, store):
    source = cache(tmp_path / 'source', {f'{NEAR}/G1.parquet': 3})
    shot_store.push(source, store)
    shot_store.pull(store, tmp_path / 'target')
    cache(source, {f'{NEAR}/G2.parquet': 1})

    assert shot_store.push(source, store) == 1
    assert shot_store.pull(store, tmp_path / 'target') == 1


def test_pulling_keeps_the_granules_already_recorded_here(tmp_path, store):
    source = cache(tmp_path / 'source', {f'{SAMPLE}/G1.parquet': 1}, granules={'G1': {'l2a': 'one'}})
    target = cache(tmp_path / 'target', {f'{SAMPLE}/G2.parquet': 1}, granules={'G2': {'l2a': 'two'}})
    shot_store.push(source, store)

    shot_store.pull(store, target)

    assert json.loads((target / SAMPLE / 'granules.json').read_text()) == {'G1': {'l2a': 'one'}, 'G2': {'l2a': 'two'}}


@pytest.mark.parametrize('https, s3, endpoint', [
    ('https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/GEDI02_A.003/G/G.h5',
     's3://lp-prod-protected/GEDI02_A.003/G/G.h5', 'https://data.lpdaac.earthdatacloud.nasa.gov/s3credentials'),
    ('https://data.ornldaac.earthdata.nasa.gov/protected/gedi/GEDI_L4A_AGB_Density_V2_1/data/G.h5',
     's3://ornl-cumulus-prod-protected/gedi/GEDI_L4A_AGB_Density_V2_1/data/G.h5',
     'https://data.ornldaac.earthdata.nasa.gov/s3credentials'),
])
def test_granules_are_read_from_the_archives_bucket_in_region(https, s3, endpoint):
    assert direct_url(https) == (s3, endpoint)


def test_an_unknown_archive_has_no_direct_access():
    with pytest.raises(ValueError):
        direct_url('https://example.org/G.h5')


@pytest.fixture(params=['memory', 'file'])
def store(request, tmp_path):
    return f'memory://store-{uuid.uuid4().hex}' if request.param == 'memory' else (tmp_path / 'store').as_uri()


def cache(directory, files, granules=None):
    for name, rows in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'shot_number': range(rows), 'latitude': [-22.0] * rows}).to_parquet(path, index=False)
    if granules:
        (directory / SAMPLE).mkdir(parents=True, exist_ok=True)
        (directory / SAMPLE / 'granules.json').write_text(json.dumps(granules))
    return directory
