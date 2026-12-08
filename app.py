"""GEDI calibrated with field plots: a local pysepal app.

Pairs field plots with GEDI V3 shots, fits Bullock et al.'s biomass model, values a sample of footprints and maps
biomass from OlmoEarth embeddings; or estimates areas' mean biomass with Hunka et al.'s geostatistical model. Nothing
here uses Earth Engine or a SEPAL session, so ``Page`` is undecorated.

    ./run_solara.sh            # http://localhost:8765
"""
# ruff: noqa: E402
import os

# SEPAL sandboxes point PROJ at the system's older proj.db; the pyproj and rasterio wheels each bundle their own, and
# read the variables when first imported.
for _name in ('PROJ_DATA', 'PROJ_LIB'):
    os.environ.pop(_name, None)

import solara
from pysepal import mapping as sm
from pysepal.solara import get_current_theme_state, setup_sessions, setup_solara_server, setup_theme_colors
from pysepal.solara.components.map_app import MapApp
from pysepal.solara.notifications import NotificationProvider

from component.message import messages, msg
from component.model.state_manager import app_state
from component.parameter import PANEL_WIDTH, REPO_URL
from component.tile.about import AboutView
from component.tile.calibration import CalibrationSection
from component.tile.diagnostics import DiagnosticsView
from component.tile.export import ExportSection
from component.tile.figures import FiguresView
from component.tile.footprints import FootprintsSection
from component.tile.gedi import GediSection
from component.tile.geostatistics import GeostatisticsSection
from component.tile.mapping import MapSection
from component.tile.plots import PlotsSection
from component.tile.storage import StorageView
from component.widget import layers

setup_solara_server(extra_asset_locations=[])


@solara.lab.on_kernel_start
def on_kernel_start():
    return setup_sessions()


@solara.component
def Page():
    setup_theme_colors()
    NotificationProvider()
    GediCalibrationApp()


@solara.component
def GediCalibrationApp():
    theme_state = get_current_theme_state()
    sepal_map = solara.use_memo(
        lambda: sm.SepalMap(gee=False, fullscreen=True, theme_state=theme_state, center=[-23.4, -58.4], zoom=6), [])
    StaleLayers(sepal_map)

    MapApp(
        app_title=msg('app.title'),
        app_icon='mdi-forest',
        main_map=[sepal_map],
        steps_data=[
            {'id': 'diagnostics', 'name': msg('steps.diagnostics'), 'icon': 'mdi-chart-scatter-plot',
             'display': 'dialog', 'content': DiagnosticsView(), 'width': 900,
             'actions': [{'label': msg('steps.close'), 'close': True}]},
            {'id': 'figures', 'name': msg('steps.figures'), 'icon': 'mdi-chart-box-outline', 'display': 'dialog',
             'content': FiguresView(), 'width': 900, 'actions': [{'label': msg('steps.close'), 'close': True}]},
            {'id': 'storage', 'name': msg('steps.storage'), 'icon': 'mdi-database-outline', 'display': 'dialog',
             'content': StorageView(), 'width': 760, 'actions': [{'label': msg('steps.close'), 'close': True}]},
            {'id': 'about', 'name': msg('steps.about'), 'icon': 'mdi-information-outline', 'display': 'dialog',
             'content': AboutView(), 'width': 760, 'actions': [{'label': msg('steps.close'), 'close': True}]},
        ],
        right_panel_config={'title': msg('panel.title'), 'icon': 'mdi-tune', 'width': PANEL_WIDTH,
                            'description': msg('panel.description')},
        right_panel_content=[
            {'title': msg('plots.title'), 'icon': 'mdi-map-marker-multiple', 'content': PlotsSection(sepal_map),
             'description': msg('plots.description')},
            {'title': msg('gedi.title'), 'icon': 'mdi-satellite-variant', 'content': GediSection(),
             'description': msg('gedi.description')},
            {'title': msg('calibration.title'), 'icon': 'mdi-chart-line', 'content': CalibrationSection(sepal_map),
             'description': msg('calibration.description')},
            {'title': msg('footprints.title'), 'icon': 'mdi-dots-hexagon', 'content': FootprintsSection(sepal_map),
             'description': msg('footprints.description')},
            {'title': msg('map.title'), 'icon': 'mdi-layers-triple', 'content': MapSection(sepal_map)},
            {'title': msg('geostatistics.title'), 'icon': 'mdi-chart-bell-curve',
             'content': GeostatisticsSection(sepal_map), 'description': msg('geostatistics.description')},
            {'title': msg('export.title'), 'icon': 'mdi-download', 'content': ExportSection()},
        ],
        right_panel_open=True,
        theme_state=theme_state,
        locales=messages.available_locales(),
        repo_url=REPO_URL,
    )


@solara.component
def StaleLayers(sepal_map):
    """Take a step's layer off the map once its result is cleared by a change upstream."""
    stale = {
        layers.PAIRS: app_state.calibration.value is None,
        layers.FOOTPRINTS: app_state.footprints.value is None,
        layers.AGBD: app_state.map_path.value is None,
        layers.GEOSTATISTICAL: app_state.area_estimate.value is None,
    }

    def remove():
        layers.remove(sepal_map, *[key for key, cleared in stale.items() if cleared])

    solara.use_effect(remove, list(stale.values()))
