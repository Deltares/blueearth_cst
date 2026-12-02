# config/basemap/

`natural_earth_50m.gpkg` — the only geographic data committed to this
repository. It exists so the overview maps' **locator inset** can say where in the
world a basin is without a network call.

## Spatial-sheet backgrounds

The spatial renderer requests adapted OpenFreeMap Positron backgrounds on first use and saves the completed geographic images under `data/spatial/_engine/plots/positron/`. The extent, layer selection, place names and style revision identify a cache entry. The main canvas and elevation locator have separate entries. Cached renders work offline. On a cache miss, rendering needs internet access and a Chromium browser accessible to Playwright. If either is unavailable, the renderer reports the fallback and uses a plain main background and the bundled Natural Earth locator. The scientific layers and point keys are rendered in both modes.

The rendered image credits OpenFreeMap, OpenMapTiles and OpenStreetMap contributors. The adapted Positron design is © MapTiler and OpenMapTiles contributors, derived from CARTO Positron. [Style licence](https://github.com/openmaptiles/positron-gl-style/blob/master/LICENSE.md) · [OpenStreetMap copyright](https://www.openstreetmap.org/copyright)

## Provenance

| | |
|---|---|
| Source | Natural Earth, 1:50m scale — <https://www.naturalearthdata.com/> |
| Layers | `ne_50m_land`, `ne_50m_admin_0_boundary_lines_land`, `ne_50m_populated_places_simple` |
| Licence | Public domain. No attribution required, though the project credits it. |
| CRS | EPSG:4326 |
| Retrieved | 2026-08-03 from `https://naciscdn.org/naturalearth/50m/...` |

## Layers in the GeoPackage

| Layer | Geometry | Features | Columns kept |
|---|---|---|---|
| `land` | Polygon | 1420 | geometry only — its boundary IS the coastline, so no separate coastline layer is stored |
| `borders` | LineString | 390 | geometry only |
| `places` | Point | 1251 | `name`, `pop_max`, `scalerank` |
| `country_parts` | Polygon | 288 | `name`; individual land components of the 1:110m admin-0 countries for country framing |

`scalerank` is Natural Earth's own prominence ranking, 0 being most prominent;
`shared/map_classes.py` filters on it so a locator does not fill with town names.

## Rebuilding it

Only needed to move to a different Natural Earth release. Download the three
zips from the URL above, unpack, then:

```python
import geopandas as gpd
from pathlib import Path

ne, out = Path("<unpacked>"), Path("config/basemap/natural_earth_50m.gpkg")
out.unlink(missing_ok=True)
gpd.read_file(ne / "ne_50m_land.shp")[["geometry"]].to_file(
    out, layer="land", driver="GPKG")
gpd.read_file(ne / "ne_50m_admin_0_boundary_lines_land.shp")[["geometry"]].to_file(
    out, layer="borders", driver="GPKG", mode="a")
gpd.read_file(ne / "ne_50m_populated_places_simple.shp")[
    ["name", "pop_max", "scalerank", "geometry"]].to_file(
    out, layer="places", driver="GPKG", mode="a")
```

Append the locator country layer from Natural Earth's [1:110m countries archive](https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip):

```python
parts = gpd.read_file("ne_110m_admin_0_countries.zip", columns=["NAME_EN"]).explode(index_parts=False)
parts.rename(columns={"NAME_EN": "name"}).to_file(out, layer="country_parts", driver="GPKG", mode="a")
```

The GeoPackage retains only the attributes used by the locator and place selection.
