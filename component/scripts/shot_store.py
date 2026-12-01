"""A shot store: the shot caches under `WORK_DIR/shots` copied to and from an S3 bucket, or any other fsspec location,
so shots extracted next to NASA's archive, in AWS us-west-2, can be pulled to wherever the app runs.

A cache directory's name depends only on the plots' coordinates or the region's box, so the app takes pulled shots
for its own cache, and reads from NASA only the granules missing from it.
"""
import json
import posixpath
from pathlib import Path

PATTERNS = ('*.parquet', 'granules.json')
GRANULES_FILE = 'granules.json'


def push(local_dir, remote, anonymous=False):
    """Copy the cached shots missing from the store, or of another size there. Returns the number of files copied."""
    filesystem, root = _filesystem(remote, anonymous)
    remote_sizes = _remote_sizes(filesystem, root)
    copied = 0
    for relative, path in _local_files(local_dir).items():
        target = f'{root}/{relative}'
        filesystem.makedirs(posixpath.dirname(target), exist_ok=True)
        if relative.endswith(GRANULES_FILE):
            known = json.loads(filesystem.cat_file(target)) if relative in remote_sizes else {}
            filesystem.pipe_file(target, _merged(known, path).encode())
        elif remote_sizes.get(relative) != path.stat().st_size:
            filesystem.put_file(str(path), target)
            copied += 1
    return copied


def pull(remote, local_dir, anonymous=False):
    """Copy the store's shots missing from the cache, or of another size there. Returns the number of files copied."""
    filesystem, root = _filesystem(remote, anonymous)
    local_dir = Path(local_dir)
    copied = 0
    for relative, size in _remote_sizes(filesystem, root).items():
        path = local_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith(GRANULES_FILE):
            path.write_text(_merged(json.loads(filesystem.cat_file(f'{root}/{relative}')), path))
        elif not path.is_file() or path.stat().st_size != size:
            # The app reads every *.parquet file of a cache, so a file appears only once whole.
            part = path.with_name(path.name + '.part')
            filesystem.get_file(f'{root}/{relative}', str(part))
            part.replace(path)
            copied += 1
    return copied


def _filesystem(remote, anonymous):
    from fsspec.core import url_to_fs
    filesystem, root = url_to_fs(remote, **({'anon': True} if anonymous else {}))
    return filesystem, root.rstrip('/')


def _remote_sizes(filesystem, root):
    if not filesystem.exists(root):
        return {}
    found = filesystem.find(root, detail=True)
    return {path[len(root) + 1:]: info['size'] for path, info in found.items()
            if any(Path(path).match(pattern) for pattern in PATTERNS)}


def _local_files(local_dir):
    local_dir = Path(local_dir)
    return {path.relative_to(local_dir).as_posix(): path
            for pattern in PATTERNS for path in sorted(local_dir.rglob(pattern))}


def _merged(granules, path):
    known = json.loads(path.read_text()) if path.is_file() else {}
    return json.dumps({**granules, **known}, indent=1)
