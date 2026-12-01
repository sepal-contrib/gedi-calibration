"""The app's layers on the SepalMap, each under a stable key so drawing it again replaces it."""
import ipyleaflet as ipl

PLOTS = 'plots'
PAIRS = 'pairs'
FOOTPRINTS = 'footprints'
AGBD = 'agbd'
GEOSTATISTICAL = 'geostatistical'


def show_points(sepal_map, key, name, frame, color, radius=4, fit=False):
    """Points of a frame with longitude and latitude columns as a circle-marker layer."""
    sepal_map.remove_layer(key, none_ok=True)
    if frame is None or frame.empty:
        return
    features = [
        {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Point', 'coordinates': [float(x), float(y)]}}
        for x, y in zip(frame['longitude'], frame['latitude'])
    ]
    style = {'color': color, 'fillColor': color, 'fillOpacity': 0.8, 'weight': 1}
    # An explicit style, else SepalMap.add_layer styles every vector as a hollow ring in the theme colour.
    layer = ipl.GeoJSON(
        data={'type': 'FeatureCollection', 'features': features},
        name=name,
        style=style,
        point_style={'radius': radius, **style},
    )
    sepal_map.add_layer(layer, key=key)
    if fit:
        sepal_map.zoom_bounds([frame['longitude'].min(), frame['latitude'].min(),
                               frame['longitude'].max(), frame['latitude'].max()])


def show_image(sepal_map, key, name, url, bounds):
    sepal_map.remove_layer(key, none_ok=True)
    sepal_map.add_layer(ipl.ImageOverlay(url=url, bounds=bounds, name=name), key=key)
    _points_on_top(sepal_map)
    (south, west), (north, east) = bounds
    sepal_map.zoom_bounds([west, south, east, north])


def remove(sepal_map, *keys):
    for key in keys:
        sepal_map.remove_layer(key, none_ok=True)


def view_bounds(sepal_map):
    """The map's visible box as (west, south, east, north), or None before the browser has reported it."""
    if not sepal_map.bounds:
        return None
    (south, west), (north, east) = sepal_map.bounds
    return (west, south, east, north)


def _points_on_top(sepal_map):
    """Keep the point layers above a map image, which the layer control cannot hide."""
    points = [layer for layer in sepal_map.layers if isinstance(layer, ipl.GeoJSON)]
    sepal_map.layers = tuple(layer for layer in sepal_map.layers if layer not in points) + tuple(points)
