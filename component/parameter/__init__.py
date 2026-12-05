import os
from pathlib import Path

#: Caches and results.
WORK_DIR = Path(os.environ.get('GEDI_CALIBRATION_WORK', Path.home() / 'module_results' / 'gedi_calibration'))

DEFAULT_COUNTRY = 'PRY'
#: Shipped with the app, outside the file picker's reach when the app is installed outside home.
EXAMPLE_PLOTS = Path(__file__).resolve().parents[2] / 'data' / 'synthetic_paraguay_nfi_plots.csv'
EXAMPLE_COUNTRY = 'PRY'
#: Where shots extracted in AWS us-west-2 are pulled from (s3://bucket/prefix); a deployment can preset it.
SHOT_STORE = os.environ.get('GEDI_SHOT_STORE', '')
#: Granules whose light fields footprints are drawn from: each crosses a country with thousands of shots.
SAMPLE_GRANULES = 100
DEFAULT_MAP_BOUNDS = (-60.60, -22.10, -60.50, -22.00)
EMBEDDING_YEARS = list(range(2017, 2026))
EMBEDDING_BANDS = [128, 64]
TRANSFORMS = ['NONE', 'SQRT', 'LOG']
QUALITY_FLAGS = ['rel3', 'rel2']
EXTRAPOLATIONS = ['drop', 'clamp', 'keep']
PANEL_WIDTH = 460
REPO_URL = 'https://github.com/sepal-contrib/gedi-calibration'
