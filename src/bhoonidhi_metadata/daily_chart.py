"""Interactive stacked bar chart of the daily acquisition counts, for the HTML report.

The counts are computed here and embedded as JSON; a small script without any dependency draws
them as SVG in the browser (choice of the stacked attribute, day/week/month bins, zoom, details).
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import numpy as np
import pandas as pd

#: Series colors, assigned in this fixed order (colorblind-safe between neighbors).
_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
_OTHER_COLOR = "#8a93a0"

#: Catalog attributes that can be stacked: label shown in the page, column of the catalog.
_ATTRIBUTES = (
    ("Beam / mode", "beam_mode"),
    ("Polarization", "polarization"),
    ("Product type", "product_type"),
)


def polarization_label(value: object) -> str | None:
    """A channel combination as text (e.g. ``HH/HV``), or ``None`` when there is none."""
    if isinstance(value, str):
        return value or None
    # Parquet list columns come back as numpy arrays.
    if isinstance(value, (list, tuple, np.ndarray)):
        return "/".join(str(item) for item in value) or None
    return None


def build_daily_data(catalog: pd.DataFrame) -> dict[str, Any]:
    """Count the granules per UTC day and per value of each stackable attribute.

    Args:
        catalog: combined catalog frame; ``start_time`` gives the day.

    Returns:
        ``{"start": first day, "days": number of days, "attributes": [{"label", "series"}]}``.
        Each series has a ``name``, a ``color`` and one count per day, zeros included, so the
        series of an attribute add up to the daily totals. Beyond eight values, the rarest ones
        are summed as ``Other``.
    """
    empty: dict[str, Any] = {"start": None, "days": 0, "attributes": []}
    if catalog.empty or "start_time" not in catalog.columns:
        return empty
    known = catalog[catalog["start_time"].notna()]
    if known.empty:
        return empty
    days = known["start_time"].dt.date
    first: dt.date = days.min()
    offsets = np.array([(day - first).days for day in days], dtype=int)
    length = int(offsets.max()) + 1

    attributes: list[dict[str, Any]] = []
    for label, column in _ATTRIBUTES:
        if column not in known.columns:
            continue
        names = known[column].map(polarization_label) if column == "polarization" else known[column]
        values = names.astype(object).where(names.notna(), "Unknown").astype(str).to_numpy()
        attributes.append({"label": label, "series": _series(values, offsets, length)})
    return {"start": first.isoformat(), "days": length, "attributes": attributes}


def _series(values: Any, offsets: Any, length: int) -> list[dict[str, Any]]:
    """The colored daily counts of each distinct value, in alphabetical order."""
    names, totals = np.unique(values, return_counts=True)
    kept = [str(name) for name in names]
    if len(kept) > len(_COLORS):
        # Eight colors at most: the last one gives way to the gray "Other".
        largest = np.argsort(-totals, kind="stable")[: len(_COLORS) - 1]
        kept = [str(names[index]) for index in sorted(largest)]
    series = [
        {
            "name": name,
            "color": color,
            "counts": np.bincount(offsets[values == name], minlength=length).tolist(),
        }
        for name, color in zip(kept, _COLORS, strict=False)
    ]
    rest = ~np.isin(values, kept)
    if rest.any():
        counts = np.bincount(offsets[rest], minlength=length).tolist()
        series.append({"name": "Other", "color": _OTHER_COLOR, "counts": counts})
    return series


def render_daily_chart(catalog: pd.DataFrame) -> str:
    """The interactive chart as a self-contained HTML fragment."""
    document = build_daily_data(catalog)
    if not document["attributes"]:
        return '<p class="empty">No per-day data available.</p>'
    data = json.dumps(document, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (
        f"<style>{_STYLE}</style>\n{_CONTROLS}"
        f'<script type="application/json" id="dc-data">{data}</script>\n'
        f"<script>{_SCRIPT}</script>\n"
    )


_STYLE = """
.dc-controls { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center;
               font-size: 14px; }
.dc-controls select, .dc-controls button { font: inherit; padding: 3px 8px; }
#dc-legend { display: flex; flex-wrap: wrap; gap: 6px; margin: 12px 0 4px; }
#dc-legend button { font: inherit; font-size: 13px; color: #222; background: #fff; cursor: pointer;
                    border: 1px solid #cfd5dc; border-radius: 4px; padding: 3px 8px; }
#dc-legend button[aria-pressed="false"] { color: #6b7480; text-decoration: line-through; }
#dc-legend i { display: inline-block; width: 12px; height: 12px; border-radius: 2px;
               margin-right: 6px; vertical-align: -1px; }
#dc-legend button[aria-pressed="false"] i { opacity: .25; }
#dc-plot { position: relative; }
#dc-plot svg { display: block; width: 100%; cursor: crosshair; touch-action: pan-y; }
#dc-plot text { font-size: 12px; fill: #5a6472; }
#dc-tip { position: absolute; top: 8px; pointer-events: none; background: #fff; font-size: 12px;
          border: 1px solid #cfd5dc; border-radius: 4px; padding: 8px 10px; white-space: nowrap;
          box-shadow: 0 2px 8px rgba(0,0,0,.12); }
#dc-tip table { width: auto; font-size: 12px; }
#dc-tip td { border: 0; padding: 1px 0 1px 10px; }
#dc-tip td:first-child { padding-left: 0; }
#dc-tip td.n { text-align: right; font-variant-numeric: tabular-nums; }
#dc-tip i { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
            margin-right: 6px; }
"""

_CONTROLS = """<div class="dc-controls">
<label>Stack by <select id="dc-attribute"></select></label>
<label>Group by <select id="dc-bin"><option value="day">Day</option>
<option value="week">Week</option><option value="month">Month</option></select></label>
<label>Period <select id="dc-period"><option value="0">All</option>
<option value="90">Last 90 days</option><option value="30">Last 30 days</option>
<option value="zoom" hidden>Zoom</option></select></label>
<button type="button" id="dc-reset">Reset</button>
<span id="dc-count" aria-live="polite"></span>
</div>
<div id="dc-legend" role="group" aria-label="Series shown"></div>
<div id="dc-plot"></div>
<p class="fp-note">Granules by UTC start day. Click a legend entry to hide or show it; drag across
the chart to zoom.</p>
"""

_SCRIPT = """
(function () {
  const data = JSON.parse(document.getElementById('dc-data').textContent);
  const el = id => document.getElementById(id);
  const DAY = 86400000, start = Date.parse(data.start + 'T00:00:00Z');
  const date = i => new Date(start + i * DAY);
  const iso = i => date(i).toISOString().slice(0, 10);
  const num = n => n.toLocaleString('en');
  const plot = el('dc-plot'), NS = 'http://www.w3.org/2000/svg';
  const H = 340, M = {left: 52, right: 8, top: 12, bottom: 28};
  let range = [0, data.days - 1], hidden = new Set();

  const node = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    if (parent) parent.appendChild(n);
    return n;
  };
  const html = (tag, parent, text) => {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  };
  const swatch = (parent, color) => { html('i', parent).style.background = color; };
  const attribute = () => data.attributes[+el('dc-attribute').value];

  // Bins: [first day, last day], cut at the limits of the shown period.
  const bins = () => {
    const unit = el('dc-bin').value, out = [];
    for (let i = range[0]; i <= range[1]; i++) {
      const d = date(i);
      const first = unit === 'day' || (unit === 'week' ? d.getUTCDay() === 1
        : d.getUTCDate() === 1);
      if (first || !out.length) out.push([i, i]); else out[out.length - 1][1] = i;
    }
    return out;
  };
  const sum = (counts, bin) => {
    let s = 0;
    for (let i = bin[0]; i <= bin[1]; i++) s += counts[i];
    return s;
  };
  const step = (max, n) => {
    const raw = Math.max(1, max / n), p = Math.pow(10, Math.floor(Math.log10(raw)));
    return [1, 2, 5, 10].map(k => k * p).find(s => s >= raw);
  };

  const legend = () => {
    const box = el('dc-legend');
    box.textContent = '';
    attribute().series.forEach(s => {
      const b = html('button', box);
      b.type = 'button';
      b.setAttribute('aria-pressed', !hidden.has(s.name));
      swatch(b, s.color);
      b.appendChild(document.createTextNode(s.name));
      b.addEventListener('click', () => {
        if (!hidden.delete(s.name)) hidden.add(s.name);
        b.setAttribute('aria-pressed', !hidden.has(s.name));
        draw();
      });
    });
  };

  const draw = () => {
    const series = attribute().series.filter(s => !hidden.has(s.name));
    const list = bins(), width = Math.max(320, plot.clientWidth);
    const values = list.map(b => series.map(s => sum(s.counts, b)));
    const totals = values.map(v => v.reduce((a, c) => a + c, 0));
    const max = Math.max(1, ...totals), tick = step(max, 5), top = Math.ceil(max / tick) * tick;
    const w = width - M.left - M.right, h = H - M.top - M.bottom, slot = w / list.length;
    const y = v => M.top + h - v / top * h, x = i => M.left + i * slot;
    plot.textContent = '';
    const svg = node('svg', {viewBox: '0 0 ' + width + ' ' + H, height: H, role: 'img',
      'aria-label': 'Stacked bars: granules per ' + el('dc-bin').value + ' by ' +
        attribute().label}, plot);
    for (let v = 0; v <= top; v += tick) {
      node('line', {x1: M.left, x2: width - M.right, y1: y(v), y2: y(v),
        stroke: v ? '#e6e9ee' : '#8a93a0'}, svg);
      node('text', {x: M.left - 8, y: y(v) + 4, 'text-anchor': 'end'}, svg).textContent = num(v);
    }
    // Date labels: month starts on long daily or weekly periods, else regularly spaced bins.
    const days = range[1] - range[0] + 1, unit = el('dc-bin').value;
    const months = unit !== 'month' && days > 70;
    let last = -1e9;
    list.forEach((b, i) => {
      const newMonth = i > 0 && iso(b[0]).slice(0, 7) !== iso(list[i - 1][0]).slice(0, 7);
      const px = x(i) + slot / 2;
      if ((months && !newMonth) || px - last < 76 || px > width - 34) return;
      last = px;
      node('line', {x1: px, x2: px, y1: M.top + h, y2: M.top + h + 5, stroke: '#8a93a0'}, svg);
      node('text', {x: px, y: H - 8, 'text-anchor': 'middle'}, svg).textContent =
        months || unit === 'month' ? iso(b[0]).slice(0, 7) : iso(b[0]);
    });
    const cursor = node('rect', {y: M.top, height: h, width: slot, fill: '#10233f',
      'fill-opacity': 0.08, visibility: 'hidden'}, svg);
    const gap = slot > 8 ? 2 : slot > 3 ? 1 : 0, bar = Math.min(48, slot - gap);
    values.forEach((v, i) => {
      let base = 0;
      v.forEach((n, k) => {
        if (!n) return;
        const y1 = y(base + n), size = y(base) - y1, cut = base && size > 3 ? 1 : 0;
        node('rect', {x: x(i) + (slot - bar) / 2, y: y1, width: bar,
          height: size - cut, fill: series[k].color, 'class': 'dc-bar'}, svg);
        base += n;
      });
    });
    const brush = node('rect', {y: M.top, height: h, fill: '#2370cd', 'fill-opacity': 0.15,
      visibility: 'hidden'}, svg);
    el('dc-count').textContent = num(totals.reduce((a, c) => a + c, 0)) + ' granules, ' +
      iso(range[0]) + ' to ' + iso(range[1]);

    const tip = html('div', plot);
    tip.id = 'dc-tip';
    tip.hidden = true;
    const at = e => {
      const box = svg.getBoundingClientRect();
      const px = (e.clientX - box.left) * width / box.width;
      return Math.max(0, Math.min(list.length - 1, Math.floor((px - M.left) / slot)));
    };
    const show = i => {
      const b = list[i];
      cursor.setAttribute('x', x(i));
      cursor.setAttribute('visibility', 'visible');
      tip.textContent = '';
      html('b', tip, b[0] === b[1] ? iso(b[0]) : iso(b[0]) + ' to ' + iso(b[1]));
      const table = html('table', tip);
      const row = (name, n, color) => {
        const tr = html('tr', table), td = html('td', tr);
        if (color) swatch(td, color);
        td.appendChild(document.createTextNode(name));
        html('td', tr, num(n)).className = 'n';
      };
      // Same order as the stack, from top to bottom.
      series.map((s, k) => [s, values[i][k]]).reverse().forEach(([s, n]) => {
        if (n) row(s.name, n, s.color);
      });
      row('Total', totals[i]);
      tip.hidden = false;
      const left = (x(i) + slot) * svg.clientWidth / width;
      const flip = left + tip.offsetWidth + 12 > plot.clientWidth;
      tip.style.left = Math.max(0, flip ? left - slot - tip.offsetWidth - 8 : left + 8) + 'px';
    };
    let from = null;
    svg.addEventListener('pointerdown', e => {
      if (e.pointerType === 'touch') { show(at(e)); return; }
      from = at(e);
      svg.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    svg.addEventListener('pointermove', e => {
      const i = at(e);
      show(i);
      if (from === null) return;
      const a = Math.min(from, i), b = Math.max(from, i);
      brush.setAttribute('x', x(a));
      brush.setAttribute('width', (b - a + 1) * slot);
      brush.setAttribute('visibility', a === b ? 'hidden' : 'visible');
    });
    svg.addEventListener('pointerup', e => {
      if (from === null) return;
      const i = at(e), a = Math.min(from, i), b = Math.max(from, i);
      from = null;
      if (a === b) return;
      range = [list[a][0], list[b][1]];
      el('dc-period').value = 'zoom';
      draw();
    });
    svg.addEventListener('pointercancel', () => {
      from = null;
      brush.setAttribute('visibility', 'hidden');
    });
    svg.addEventListener('pointerleave', () => {
      tip.hidden = true;
      cursor.setAttribute('visibility', 'hidden');
    });
  };

  data.attributes.forEach((a, i) => el('dc-attribute').add(new Option(a.label, i)));
  const period = () => {
    const n = +el('dc-period').value;
    range = [n ? Math.max(0, data.days - n) : 0, data.days - 1];
    draw();
  };
  el('dc-attribute').addEventListener('change', () => { hidden = new Set(); legend(); draw(); });
  el('dc-bin').addEventListener('change', draw);
  el('dc-period').addEventListener('change', period);
  el('dc-reset').addEventListener('click', () => {
    hidden = new Set();
    el('dc-period').value = '0';
    el('dc-bin').value = 'day';
    legend();
    period();
  });
  let size = plot.clientWidth;
  window.addEventListener('resize', () => {
    if (plot.clientWidth !== size) { size = plot.clientWidth; draw(); }
  });
  legend();
  draw();
})();
"""


__all__ = ["build_daily_data", "polarization_label", "render_daily_chart"]
