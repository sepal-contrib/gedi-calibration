from component.scripts import storage


def test_measures_each_cache_and_finds_shot_folders_no_longer_read(tmp_path):
    write(tmp_path / 'shots/near_plots_abc/l2a_l4a/granule.parquet', 300)
    write(tmp_path / 'shots/sample_def/granule.parquet', 200)
    write(tmp_path / 'shots/l2a/old.parquet', 50)
    write(tmp_path / 'covariates/cci_1.tif', 10)

    usage = {entry.kind: entry for entry in storage.caches(tmp_path)}

    assert {kind: entry.size for kind, entry in usage.items()} == {
        'shots_near': 300, 'shots_sample': 200, 'covariates': 10, 'boundaries': 0, 'unused': 50}
    assert usage['unused'].paths == (tmp_path / 'shots/l2a',)


def test_clearing_a_cache_leaves_the_others(tmp_path):
    write(tmp_path / 'shots/near_plots_abc/l2a/granule.parquet', 300)
    write(tmp_path / 'covariates/cci_1.tif', 10)
    near = next(entry for entry in storage.caches(tmp_path) if entry.kind == 'shots_near')

    storage.clear(near)

    assert not (tmp_path / 'shots/near_plots_abc').exists()
    assert (tmp_path / 'covariates/cci_1.tif').exists()


def test_clearing_outputs_deletes_what_the_app_wrote_and_the_model_inputs_but_not_other_files(tmp_path):
    work, output = tmp_path / 'work', tmp_path / 'mine'
    for name in ('pairs.csv', 'agbd_2024.tif', 'geostatistics/areas.csv', 'notes.docx'):
        write(output / name, 5)
    write(work / 'geostatistics/plots.csv', 5)
    write(work / 'covariates/cci_1.tif', 5)

    storage.clear(storage.outputs(work, output))

    assert [p.name for p in output.iterdir()] == ['notes.docx']
    assert not (work / 'geostatistics').exists() and (work / 'covariates/cci_1.tif').exists()


def test_clearing_outputs_removes_uploaded_plot_tables(tmp_path):
    uploaded = tmp_path / storage.UPLOAD_FOLDER / 'plots.csv'
    write(uploaded, 10)

    storage.clear(storage.outputs(tmp_path, tmp_path / 'output'))

    assert not uploaded.exists()


def write(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x' * size)
