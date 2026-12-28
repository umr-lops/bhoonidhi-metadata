"""Interactive footprint map of the HTML report (Leaflet, inlined in the page).

NISAR repeats the same track/frame grid every cycle, so the catalog is grouped by frame: one
polygon per (track, direction, frame), carrying its granule counts per mode and product. The
page then holds a few thousand polygons instead of one per granule, and stays light as the
catalog grows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import shapely
import shapely.geometry

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

#: Lower bounds of the granule-count classes, with a single-hue light-to-dark ramp.
_CLASSES: list[tuple[int, str]] = [
    (1, "#84b9f3"),
    (5, "#519ced"),
    (10, "#257de0"),
    (20, "#1b64be"),
    (40, "#0e3d7e"),
]


def _outline(shape: Any) -> list[list[float]] | None:
    """The ``[lat, lon]`` outer ring of a footprint, centered within +/-180 degrees.

    Only the first exterior ring is kept: near the dateline the source repeats the same
    footprint, shifted by 360 degrees, as an extra ring.
    """
    if isinstance(shape, shapely.geometry.MultiPolygon):
        shape = shape.geoms[0]
    if not isinstance(shape, shapely.geometry.Polygon) or shape.is_empty:
        return None
    coords = list(shape.exterior.coords)[:-1]
    middle = (min(c[0] for c in coords) + max(c[0] for c in coords)) / 2
    shift = -360.0 * ((middle + 180.0) // 360.0)
    return [[round(c[1], 3), round(c[0] + shift, 3)] for c in coords]


def _exterior_area(shape: Any) -> float:
    if isinstance(shape, shapely.geometry.MultiPolygon):
        shape = shape.geoms[0]
    if not isinstance(shape, shapely.geometry.Polygon) or shape.is_empty:
        return -1.0
    return float(shapely.geometry.Polygon(shape.exterior).area)


def build_map_data(catalog: pd.DataFrame) -> dict[str, Any]:
    """Group the catalog by track/direction/frame into a compact JSON-ready document.

    Args:
        catalog: the combined catalog frame.

    Returns:
        ``{"modes": [...], "products": [...], "frames": [[track, direction, frame, outline,
        [[mode, product, count, first_day, last_day], ...]], ...]}`` where ``mode`` and
        ``product`` are indices. The outline is the largest footprint of the frame. Granules
        whose name does not follow the NISAR convention are grouped by their exact geometry.
    """
    frame = pd.DataFrame(
        {
            "geometry": catalog["geometry"],
            "granule_id": catalog["granule_id"].astype(str),
            "day": pd.to_datetime(catalog["start_time"], utc=True).dt.strftime("%Y-%m-%d"),
            "mode": catalog["beam_mode"].fillna("unknown").astype(str),
            "product": catalog["product_type"].fillna("unknown").astype(str),
        }
    ).dropna(subset=["geometry", "day"])
    modes = [str(m) for m in frame["mode"].value_counts().index]
    products = sorted(str(p) for p in frame["product"].unique())
    if frame.empty:
        return {"modes": [], "products": [], "frames": []}

    shapes = shapely.from_wkt(frame["geometry"].astype(str).to_numpy(), on_invalid="ignore")
    frame["shape"] = shapes
    frame["area"] = [_exterior_area(shape) for shape in shapes]
    names = frame["granule_id"].str.extract(
        r"^NISAR_[^_]+_[^_]+_[^_]+_(?P<cycle>\d+)_(?P<track>\d+)_(?P<direction>[AD])_(?P<frame>\d+)_"
    )
    named = names["frame"].notna()
    frame["track"] = names["track"].fillna("")
    frame["direction"] = names["direction"].fillna("")
    frame["number"] = names["frame"].fillna("")
    frame["key"] = (frame["track"] + "_" + frame["direction"] + "_" + frame["number"]).where(
        named, frame["geometry"].astype(str)
    )

    counts: dict[str, list[list[Any]]] = {}
    grouped = frame.groupby(["key", "mode", "product"], sort=True)["day"]
    for (key, mode, product), row in grouped.agg(["size", "min", "max"]).iterrows():
        counts.setdefault(str(key), []).append(
            [
                modes.index(str(mode)),
                products.index(str(product)),
                int(row["size"]),
                str(row["min"]),
                str(row["max"]),
            ]
        )
    largest = frame.sort_values("area", ascending=False, kind="stable").drop_duplicates("key")
    frames: list[list[Any]] = []
    for record in largest.itertuples(index=False):
        outline = _outline(record.shape)
        if outline is not None:
            frames.append(
                [record.track, record.direction, record.number, outline, counts[str(record.key)]]
            )
    return {"modes": modes, "products": products, "frames": frames}


def render_map(catalog: pd.DataFrame) -> str:
    """The interactive map as an HTML fragment (Leaflet, data and styles inlined).

    Only the OpenStreetMap background tiles are fetched by the browser; without network the
    bundled land outline still shows.
    """
    document = build_map_data(catalog)
    if not document["frames"]:
        return '<p class="empty">No footprint to display.</p>'
    document["classes"] = _CLASSES
    land = json.loads((_ASSETS_DIR / "land_110m.geojson").read_text(encoding="utf-8"))
    return (
        f"<style>{(_ASSETS_DIR / 'leaflet.css').read_text(encoding='utf-8')}</style>\n"
        f"<script>{(_ASSETS_DIR / 'leaflet.js').read_text(encoding='utf-8')}</script>\n"
        f"{_CONTROLS}"
        f'<script type="application/json" id="fp-data">{_json(document)}</script>\n'
        f'<script type="application/json" id="fp-land">{_json(land)}</script>\n'
        f"<script>{_SCRIPT}</script>\n"
    )


def _json(value: Any) -> str:
    """Compact JSON that is safe inside a ``<script>`` element."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


_CONTROLS = """<div class="fp-controls">
<label>Mode <select id="fp-mode"><option value="">All modes</option></select></label>
<label>Product <select id="fp-product"><option value="">All products</option></select></label>
<label>Pass <select id="fp-pass"><option value="">Both</option>
<option value="A">Ascending</option><option value="D">Descending</option></select></label>
<button type="button" id="fp-reset">Reset view</button>
<span id="fp-count" aria-live="polite"></span>
</div>
<div id="fp-map" role="application" aria-label="Map of the NISAR S-band frames"></div>
<p class="fp-note">One polygon per track / pass / frame, colored by number of granules. Zoom with
the wheel or the +/− buttons; click a frame for its details.</p>
"""

_SCRIPT = """
(function () {
  const data = JSON.parse(document.getElementById('fp-data').textContent);
  const land = JSON.parse(document.getElementById('fp-land').textContent);
  const el = id => document.getElementById(id);
  const map = L.map('fp-map', {preferCanvas: true, minZoom: 1, maxZoom: 13});
  map.createPane('land').style.zIndex = 150;
  L.geoJSON(land, {pane: 'land', interactive: false, renderer: L.canvas({pane: 'land'}),
    style: {color: '#b9c0ca', weight: 1, fillColor: '#e6e9ee', fillOpacity: 1}}).addTo(map);
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19, opacity: 0.75, referrerPolicy: 'strict-origin-when-cross-origin',
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
  }).addTo(map);
  L.control.scale({imperial: false}).addTo(map);

  data.modes.forEach((m, i) => el('fp-mode').add(new Option(m, i)));
  data.products.forEach((p, i) => el('fp-product').add(new Option(p, i)));
  const color = n => data.classes.filter(c => n >= c[0]).pop()[1];
  const legend = L.control({position: 'bottomright'});
  legend.onAdd = () => {
    const div = L.DomUtil.create('div', 'fp-legend');
    div.innerHTML = '<b>Granules per frame</b>' + data.classes.map((c, i) => {
      const next = data.classes[i + 1];
      return '<div><i style="background:' + c[1] + '"></i>' +
        (next ? c[0] + '–' + (next[0] - 1) : c[0] + ' or more') + '</div>';
    }).join('');
    return div;
  };
  legend.addTo(map);

  const text = s => {
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
  };
  const popup = (f, rows) => {
    const title = f[0] ? 'Track ' + f[0] + ' · ' + (f[1] === 'A' ? 'ascending' : 'descending') +
      ' · frame ' + f[2] : 'Footprint';
    return '<b>' + text(title) + '</b><table><tr><th>Mode</th><th>Product</th><th>Granules</th>' +
      '<th>First</th><th>Last</th></tr>' + rows.map(r => '<tr><td>' + text(data.modes[r[0]]) +
      '</td><td>' + text(data.products[r[1]]) + '</td><td>' + r[2] + '</td><td>' + r[3] +
      '</td><td>' + r[4] + '</td></tr>').join('') + '</table>';
  };
  const layer = L.featureGroup().addTo(map);
  const draw = () => {
    const mode = el('fp-mode').value, product = el('fp-product').value, pass = el('fp-pass').value;
    layer.clearLayers();
    let granules = 0;
    const shown = [];
    data.frames.forEach(f => {
      if (pass && f[1] !== pass) return;
      const rows = f[4].filter(r => (mode === '' || r[0] === +mode) &&
        (product === '' || r[1] === +product));
      const n = rows.reduce((sum, r) => sum + r[2], 0);
      if (n) { shown.push([n, f, rows]); granules += n; }
    });
    shown.sort((a, b) => a[0] - b[0]);
    shown.forEach(([n, f, rows]) => {
      L.polygon(f[3], {color: color(n), weight: 1, fillColor: color(n), fillOpacity: 0.35})
        .bindPopup(() => popup(f, rows), {maxWidth: 520}).addTo(layer);
    });
    el('fp-count').textContent = shown.length.toLocaleString('en') + ' frames, ' +
      granules.toLocaleString('en') + ' granules';
  };
  const reset = () => map.setView([15, 20], 2);
  ['fp-mode', 'fp-product', 'fp-pass'].forEach(id => el(id).addEventListener('change', draw));
  el('fp-reset').addEventListener('click', reset);
  reset();
  draw();
})();
"""


__all__ = ["build_map_data", "render_map"]
