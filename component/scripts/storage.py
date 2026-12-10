"""What the app keeps on disk: caches of public data, which only cost time to rebuild, and outputs derived from the
plots, which hold their biomass values and are what to clear between users of one account."""
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

#: Cache kinds, each with the glob of its folders under the work folder.
CACHES = {
    'shots_near': 'shots/near_plots_*',
    'shots_sample': 'shots/sample_*',
    'covariates': 'covariates/*',
    'boundaries': 'boundaries/*',
}
#: Files the app writes into the output folder, so clearing it spares anything else kept there.
OUTPUT_FILES = ('pairs.csv', 'footprints.csv', 'footprints.gpkg', 'calibration.json', 'agbd_*.tif', 'geostatistics', 'figures')
#: The area model's working folder: its inputs hold the plots.
MODEL_FOLDER = 'geostatistics'
#: Plot tables uploaded from the user's computer.
UPLOAD_FOLDER = 'uploads'


@dataclass(frozen=True)
class Usage:
    kind: str
    paths: tuple
    size: int
    newest: float = None


def caches(work_dir):
    """The usage of each cache kind, then of `unused`: folders under `shots` the app no longer reads, as earlier
    versions left them."""
    work_dir = Path(work_dir)
    found = {kind: sorted(work_dir.glob(pattern)) for kind, pattern in CACHES.items()}
    known = {path for paths in found.values() for path in paths}
    shots = work_dir / 'shots'
    found['unused'] = sorted(p for p in shots.iterdir() if p not in known) if shots.is_dir() else []
    return [_usage(kind, paths) for kind, paths in found.items()]


def outputs(work_dir, output_dir):
    """The usage of the plots and what was derived from them: the files the app wrote to the output folder, the area
    model's working folder and the uploaded plot tables."""
    output_dir = Path(output_dir)
    written = sorted(path for pattern in OUTPUT_FILES for path in output_dir.glob(pattern))
    folders = [Path(work_dir) / name for name in (MODEL_FOLDER, UPLOAD_FOLDER)]
    return _usage('outputs', [*written, *(f for f in folders if f.exists())])


def clear(usage):
    """Delete the usage's files and folders."""
    for path in usage.paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _usage(kind, paths):
    files = [f for path in paths for f in ([path] if path.is_file() else path.rglob('*')) if f.is_file()]
    stats = [f.stat() for f in files]
    return Usage(kind, tuple(paths), sum(s.st_size for s in stats), max((s.st_mtime for s in stats), default=None))


def readable_size(size):
    for unit in ('B', 'kB', 'MB', 'GB'):
        if size < 1000 or unit == 'GB':
            return f'{size:.0f} {unit}' if unit == 'B' else f'{size:.1f} {unit}'
        size /= 1000


def readable_date(timestamp):
    return time.strftime('%Y-%m-%d', time.localtime(timestamp)) if timestamp else '—'
