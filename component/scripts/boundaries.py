"""Administrative units from Natural Earth 1:10m: countries (level 0) by their ADM0_A3 code and first-level units
(level 1) by ISO 3166-2 code. Each file is downloaded once into `WORK_DIR/boundaries`."""
import functools
import urllib.request

import geopandas as gpd

from component.parameter import WORK_DIR

ADMIN0_URL = 'https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip'
ADMIN1_URL = 'https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip'


def countries():
    """(code, name) of every country, by name."""
    frame = _admin0()
    return sorted(zip(frame['ADM0_A3'], frame['NAME']), key=lambda item: item[1])


def admin1_units(country):
    """(code, name) of the country's first-level units, by name; empty for an unknown country."""
    frame = _admin1(country)
    return sorted(zip(frame['code'], frame['name']), key=lambda item: item[1])


def region(country, admin1=None):
    """The country, or one of its first-level units, as one polygon in EPSG:4326. Raises ValueError for an unknown
    code."""
    if admin1:
        frame = _admin1(country)
        match = frame.loc[frame['code'] == admin1]
    else:
        frame = _admin0()
        match = frame.loc[frame['ADM0_A3'] == country.upper()]
    if match.empty:
        raise ValueError(admin1 or country)
    return match.union_all()


@functools.cache
def _admin0():
    return gpd.read_file(_downloaded(ADMIN0_URL))[['ADM0_A3', 'NAME', 'geometry']]


def _admin1(country):
    frame = _all_admin1()
    return frame.loc[frame['adm0_a3'] == country.upper()]


@functools.cache
def _all_admin1():
    frame = gpd.read_file(_downloaded(ADMIN1_URL))[['adm0_a3', 'adm1_code', 'iso_3166_2', 'name', 'geometry']]
    iso = frame['iso_3166_2'].fillna('')
    clashing = iso.duplicated(keep=False) | ~iso.str.contains('-', regex=False)
    return frame.assign(code=iso.where(~clashing, frame['adm1_code']))


def _downloaded(url):
    path = WORK_DIR / 'boundaries' / url.rsplit('/', 1)[1]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + '.part')
        urllib.request.urlretrieve(url, part)
        part.replace(path)
    return path
