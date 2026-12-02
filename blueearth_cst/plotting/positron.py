"""Case-local, offline-reusable OpenFreeMap backgrounds for spatial sheets."""

import base64
import hashlib
import io
import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import requests
from filelock import FileLock
from PIL import Image
from playwright.sync_api import Error as BrowserError
from playwright.sync_api import sync_playwright

_STYLE = "https://tiles.openfreemap.org/styles/positron"
_SCRIPT = "https://unpkg.com/maplibre-gl@5.6.1/dist/maplibre-gl.js"
_SCRIPT_SHA256 = "b5a34e6930ff937dbbb9eec8892cffb80ba473cce88ae5ca8c4654432f5f0ebc"
_RENDER = """async ([style, bounds]) => {
    const map = new maplibregl.Map({container:'map',style,bounds,interactive:false,
        attributionControl:false,canvasContextAttributes:{preserveDrawingBuffer:true},fadeDuration:0});
    const errors = [];
    map.on('error', event => errors.push(String(event.error)));
    const idle = () => Promise.race([new Promise(ok => map.once('idle',ok)),
        new Promise((_,fail)=>setTimeout(()=>fail(Error('Positron render timed out')),30000))]);
    await idle();
    if (map.getLayer('label_city')) {
        const cities = map.queryRenderedFeatures({layers:['label_city']});
        cities.sort((a,b)=>(a.properties.rank ?? 100)-(b.properties.rank ?? 100));
        const names = [...new Set(cities.map(f=>f.properties.name))].slice(0,5);
        map.setFilter('label_city',['all',map.getFilter('label_city'),
                      ['in',['get','name'],['literal',names]]]);
        await idle();
    }
    if (errors.length || !map.isStyleLoaded()) throw Error(errors.join(' ') || 'Incomplete style');
    return [map.getCanvas().toDataURL(),map.getBounds().toArray()];
}"""


def _render(extent, locator, names, label_area):
    west, east, south, north = extent
    response = requests.get(_STYLE, timeout=10)
    response.raise_for_status()
    style = response.json()
    keep = {"background", "water", "boundary_2", "boundary_disputed"}
    if not locator:
        keep.update(
            ("park", "landuse_residential", "waterway", "boundary_3", "label_city")
        )
    style["layers"] = [s for s in style["layers"] if s["id"] in keep]
    for layer in style["layers"]:
        if layer["type"] == "symbol":
            layer["filter"] = [
                "all",
                layer["filter"],
                [
                    "!",
                    [
                        "any",
                        *[
                            [
                                "in",
                                ["downcase", ["coalesce", ["get", field], ""]],
                                ["literal", list(names)],
                            ]
                            for field in ("name", "name:en")
                        ],
                    ],
                ],
            ]
            if label_area is not None:
                layer["filter"].append(["within", label_area])
            layer["layout"]["text-size"] = 12
            layer["layout"]["symbol-avoid-edges"] = True
    response = requests.get(_SCRIPT, timeout=15)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != _SCRIPT_SHA256:
        raise ValueError("MapLibre asset checksum mismatch")
    with sync_playwright() as runtime:
        options = {"args": ["--enable-unsafe-swiftshader"], "chromium_sandbox": True}
        executable = next(
            (
                p
                for name in ("chromium", "google-chrome", "chromium-browser")
                if (p := shutil.which(name))
            ),
            None,
        )
        if executable:
            options["executable_path"] = executable
        elif os.name == "nt":
            options["channel"] = "msedge"
        browser = runtime.chromium.launch(**options)
        page = browser.new_page(
            viewport={"width": 920, "height": 550}, device_scale_factor=2
        )
        page.set_content(
            '<style>*{margin:0}#map{width:920px;height:550px}</style><div id="map"></div>'
        )
        page.add_script_tag(content=response.text)
        png, bounds = page.evaluate(_RENDER, [style, [[west, south], [east, north]]])
    image = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(png.split(",")[1]))).convert("RGB")
    )
    (left, bottom), (right, top) = bounds
    h, w = image.shape[:2]
    lon, lat = _centres(extent, w, h)

    def merc(deg):
        return np.arcsinh(np.tan(np.deg2rad(deg)))

    x = ((lon - left) * w / (right - left)).astype(int).clip(0, w - 1)
    y = (
        ((merc(top) - merc(lat)) * h / (merc(top) - merc(bottom)))
        .astype(int)
        .clip(0, h - 1)
    )
    return image[y[:, None], x]


def _centres(extent, width, height):
    west, east, south, north = extent
    return (
        west + (np.arange(width) + 0.5) * (east - west) / width,
        north - (np.arange(height) + 0.5) * (north - south) / height,
    )


def _read_cached(path):
    try:
        with Image.open(path) as image:
            return np.array(image.convert("RGB"))
    except (FileNotFoundError, OSError):
        return None


def background(cache_dir, extent, *, locator=False, names=(), label_area=None):
    """Read a complete cached RGB image first; populate it atomically on a miss."""
    west, east, south, north = extent
    if not (-180 <= west < east <= 180 and -85 < south < north < 85):
        warnings.warn(
            "Outside Positron coverage; using the offline map background.", stacklevel=2
        )
        return None
    key = hashlib.sha256(
        json.dumps([3, extent, locator, names, label_area]).encode()
    ).hexdigest()[:24]
    path = Path(cache_dir) / f"{key}.png"
    try:
        cached = _read_cached(path)
        if cached is not None:
            return cached
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=90):
            cached = _read_cached(path)
            if cached is not None:
                return cached
            pixels = _render(extent, locator, names, label_area)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                pending = Path(tmp.name)
            try:
                Image.fromarray(pixels).save(pending, format="PNG")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
            return pixels
    except (
        OSError,
        ValueError,
        BrowserError,
        requests.RequestException,
        KeyError,
    ) as exc:
        warnings.warn(
            f"Positron unavailable; using offline map background ({type(exc).__name__}: {str(exc).partition(chr(10))[0]}).",
            stacklevel=2,
        )
        return None


def outside_raster(pixels, extent, raster):
    """Make the basemap transparent over all retained basin cells, including nodata."""
    if pixels is None:
        return None
    height, width = pixels.shape[:2]
    lon, lat = _centres(extent, width, height)

    def cells(edges, coords):
        edges = np.asarray(edges)
        indices = np.searchsorted(np.sort(edges), coords) - 1
        valid = (indices >= 0) & (indices < len(edges) - 1)
        indices = indices.clip(0, len(edges) - 2)
        return (indices if edges[-1] > edges[0] else len(edges) - 2 - indices), valid

    ix, x_valid = cells(raster.longitude_edges, lon)
    iy, y_valid = cells(raster.latitude_edges, lat)
    mask = (
        np.isfinite(raster.values)
        if raster.inside is None
        else np.asarray(raster.inside)
    )
    inside = x_valid & y_valid[:, None] & mask[iy[:, None], ix]
    return np.dstack((pixels, (~inside).astype("uint8") * 255))
