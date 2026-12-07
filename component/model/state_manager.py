import solara

from component.parameter import DEFAULT_COUNTRY, DEFAULT_MAP_BOUNDS, SAMPLE_GRANULES, SHOT_STORE, WORK_DIR
from component.scripts import pipeline
from component.scripts.geostatistics import ModelSettings
from component.scripts.model import BULLOCK_MODEL
from component.scripts.pairing import MatchingRules
from component.scripts.shots import ShotFilter


class AppState:
    """Reactive state of the GEDI calibration app.

    Each step's result depends on the steps before it: setting one clears every later result, so nothing on screen
    was computed from inputs that have since changed.
    """

    def __init__(self):
        self.plots_path = solara.reactive('')
        self.plot_columns = solara.reactive(None)
        self.plots = solara.reactive(None)
        self.country = solara.reactive(DEFAULT_COUNTRY)
        self.admin1 = solara.reactive('')
        self.region_path = solara.reactive('')
        self.region = solara.reactive(None)

        self.shot_filter = solara.reactive(ShotFilter())
        self.read_l2b = solara.reactive(False)
        self.read_l4a = solara.reactive(True)
        self.sample_granules = solara.reactive(SAMPLE_GRANULES)
        self.workers = solara.reactive(4)
        self.earthdata_login = solara.reactive(pipeline.has_earthdata_login())
        self.extraction = solara.reactive(None)
        self.shot_store = solara.reactive(SHOT_STORE)
        self.shot_store_public = solara.reactive(False)
        self.pulled = solara.reactive(0)
        self.disk_changed = solara.reactive(0)

        self.rules = solara.reactive(MatchingRules())
        self.spec = solara.reactive(BULLOCK_MODEL)
        self.calibration = solara.reactive(None)

        self.footprint_request = solara.reactive(pipeline.FootprintRequest(5000, 10, 'drop'))
        self.footprints = solara.reactive(None)
        self.extrapolated = solara.reactive(0)

        self.map_bounds = solara.reactive(DEFAULT_MAP_BOUNDS)
        self.map_year = solara.reactive(2025)
        self.embedding_bands = solara.reactive(128)
        self.trained = solara.reactive(None)
        self.map_path = solara.reactive(None)
        self.map_range = solara.reactive((0.0, 0.0))

        self.r_packages_missing = solara.reactive(None)
        self.model_settings = solara.reactive(ModelSettings())
        self.geostatistical_fit = solara.reactive(None)
        self.areas_path = solara.reactive('')
        self.area_column = solara.reactive(None)
        self.cell_km = solara.reactive(1.0)
        self.area_forest_mask = solara.reactive('')
        self.area_estimate = solara.reactive(None)

        self.output_dir = solara.reactive(str(WORK_DIR / 'output'))
        self.exported = solara.reactive([])

    @property
    def near_dir(self):
        """The cache of shots near the loaded plots; None before plots are loaded."""
        if self.plots.value is None:
            return None
        products = [name for name, on in (('l2b', self.read_l2b.value), ('l4a', self.read_l4a.value)) if on]
        return pipeline.near_plots_dir(WORK_DIR, self.plots.value, products)

    @property
    def sample_dir(self):
        return None if self.region.value is None else pipeline.sample_dir(WORK_DIR, self.region.value.bounds)

    def gedi_request(self):
        return pipeline.GediRequest(
            plots=self.plots.value,
            region_bounds=tuple(self.region.value.bounds),
            shot_filter=self.shot_filter.value,
            read_l2b=self.read_l2b.value,
            read_l4a=self.read_l4a.value,
            sample_granules=self.sample_granules.value,
            workers=self.workers.value,
            near_dir=self.near_dir,
            sample_dir=self.sample_dir,
        )

    def set_plots(self, plots, region):
        self.plots.value = plots
        self.region.value = region
        self.set_calibration(None)
        self.set_geostatistical_fit(None)

    def set_geostatistical_fit(self, fit):
        self.geostatistical_fit.value = fit
        self.area_estimate.value = None

    def set_calibration(self, calibration):
        self.calibration.value = calibration
        self.set_footprints(None, 0)

    def set_footprints(self, footprints, extrapolated):
        self.footprints.value = footprints
        self.extrapolated.value = extrapolated
        self.set_trained(None)

    def set_trained(self, trained):
        self.trained.value = trained
        self.map_path.value = None
        self.exported.value = []


app_state = AppState()
