from component.widget.upload import UploadButton


def test_writes_the_chunks_sent_under_the_files_base_name_and_reports_its_path(tmp_path):
    button = UploadButton(tmp_path)

    button.vue_begin({'name': 'C:\\Users\\me\\plots.csv', 'size': 11})
    button.vue_chunk({'offset': 0}, [b'lon,lat\n'])
    button.vue_chunk({'offset': 8}, [b'1,2'])
    button.vue_end({})

    assert button.uploaded == str(tmp_path / 'plots.csv')
    assert (tmp_path / 'plots.csv').read_bytes() == b'lon,lat\n1,2'
    assert [p.name for p in tmp_path.iterdir()] == ['plots.csv']


def test_an_upload_of_the_same_name_replaces_the_earlier_one(tmp_path):
    button = UploadButton(tmp_path)
    for content in (b'old table', b'new'):
        button.vue_begin({'name': 'plots.csv', 'size': len(content)})
        button.vue_chunk({'offset': 0}, [content])
        button.vue_end({})

    assert (tmp_path / 'plots.csv').read_bytes() == b'new'
