# bhoonidhi-metadata

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Python library and CLI to collect **NISAR S-band (SSAR) SAR acquisition metadata** from the
[Bhoonidhi (NRSc) STAC API](https://bhoonidhi-api.nrsc.gov.in) and export it as **daily Parquet
catalogs**, plus a set of read-only analysis subcommands (HTML report, cyclone colocation,
dashboard index page).

This is the S-band counterpart of the sibling project [`metadata-asf`] (NISAR L-band, via the
Alaska Satellite Facility API). The two catalogs share an identical 9-column Parquet schema so
they can be cross-matched row by row.

[`metadata-asf`]: https://github.com/umr-lops/metadata-asf

## Scope

- Provider: **Bhoonidhi (NRSc)**, through its STAC `POST /data/search` endpoint.
- Mission: **NISAR** (S-band).
- Products collected: **L1 — RSLC** and **L2 — GSLC** (collections `NISAR_SSAR_RSLC` and
  `NISAR_SSAR_GSLC`).
- Output: one Parquet file per acquisition day, `{mission}_ocean_YYYYMMDD.parquet`.
- Read-only by design: it never downloads products. Authentication is a short-lived OAuth 2.0
  access token cached locally and refreshed automatically.

Out of scope: product download, scientific SAR processing, and any level other than
RSLC/GSLC.

## Installation (development)

```bash
pip install -e ".[dev]"
pre-commit install
```

Python ≥ 3.10 is required. The project uses a `src/` layout with Hatchling as build backend, a
static version (no `hatch-vcs`) and an entry point `bhoonidhi-metadata` registering
`bhoonidhi_metadata.cli:main`.

## Authentication

The Bhoonidhi API authenticates with a `userId`/`password` pair (OAuth 2.0 password grant). The
token manager:

1. fetches an access token (plus a long-lived refresh token) on first use;
2. **caches it in a small JSON file** next to the credentials file (the token endpoint is rate
   limited to 20 requests/hour per IP, so the token is never re-fetched per API call);
3. reuses the cached token while it is valid, proactively refreshing it when it is about to
   expire;
4. re-authenticates once on an HTTP 401 from the data endpoint.

The credentials live in a **dedicated, never-committed YAML file** (see
`credentials.example.yaml`) referenced by the main configuration.

## Usage

### CLI — `harvest`

Query the Bhoonidhi API and write the daily Parquet catalogs:

```bash
bhoonidhi-metadata harvest \
  --mission NISAR \
  --outputdir ./out \
  --log-verbosity INFO \
  --start 2026-07-14 \
  --stop 2026-07-31 \
  --conf config.yaml
```

The window is harvested **sequentially, one day at a time**: each day is searched, extracted and
written to its own Parquet file. A day whose file already exists is skipped, so a partially
finished span can simply be re-run to completion. With `--overwrite`, a re-harvested day's fresh
rows are **merged** into the existing file (union, the fresh row wins a `granule_id` collision)
rather than replacing it, so re-running a day backfills products that arrived late without ever
dropping rows a degraded search no longer returns.

The Bhoonidhi API answers at most 500 items per `search` call and its `rel="next"` pagination
links are unreliable, so a window whose result set hits the 500-item cap is **searched by
splitting the time window in half** and recursing, down to parts of a day when a single day
reaches the cap — no match escapes the result set.

| Option            | Required | Description                                                        |
|-------------------|----------|--------------------------------------------------------------------|
| `--mission`       | no       | Target mission (default: `NISAR`).                                  |
| `--outputdir`     | yes      | Directory where daily Parquet files are written.                    |
| `--log-verbosity` | no       | `DEBUG`, `INFO`, `WARNING` or `ERROR` (default: `INFO`).            |
| `--start`         | yes*     | First day of the window, `YYYY-MM-DD`.                              |
| `--stop`          | no       | Last day of the window, `YYYY-MM-DD` (inclusive; default: `--start`).|
| `--overwrite`     | no       | Re-harvest existing days and merge fresh rows into them.            |
| `--conf`          | no       | YAML configuration file (see `config.example.yaml`).                |

\* `--start` can be omitted only if a window is provided by `--conf` (`date_range`).

Precedence is **CLI > `--conf` file > mission profile defaults**.

### CLI — `report`

Render a self-contained HTML report on a directory of daily Parquet catalogs (read-only, no API
calls). The footprint map is interactive (Leaflet, inlined): zoom, filters by mode / product / pass,
details per frame:

```bash
bhoonidhi-metadata report \
  --catalogdir ./out \
  --outputfile ./out/report.html
```

The report covers the catalog overview (records, daily files, span, busiest day), the daily
acquisition volume, the product/level/beam/polarization mix and footprint geometry quality
(land vs ocean, via the bundled Natural Earth 1:110m land polygon). Matplotlib figures are
rendered server-side and inlined as base64 PNG data URIs, so the single HTML file stands alone.

| Option            | Required | Description                                                        |
|-------------------|----------|--------------------------------------------------------------------|
| `--catalogdir`    | yes      | Directory of daily Parquet files to report on.                     |
| `--outputfile`    | no       | HTML report path (default: `catalog_report.html`).                 |
| `--mission`       | no       | Mission label for the header (default: inferred from the data).    |
| `--log-verbosity` | no       | `DEBUG`, `INFO`, `WARNING` or `ERROR` (default: `INFO`).            |

### CLI — `cyclones`

Colocalize a NISAR catalog with **tropical cyclone tracks** (CyclObs ATCF best tracks) and
render an HTML report (plus an optional CSV):

```bash
bhoonidhi-metadata cyclones \
  --catalogdir ./out \
  --outputfile ./out/cyclone_colocations.html \
  --csv ./out/cyclone_colocations.csv \
  --max-dist-km 1000 \
  --max-dt-hours 72
```

A granule is colocalized with a cyclone when at least one track point is **both** within
`--max-dist-km` of the footprint and within `--max-dt-hours` of the granule center time;
`dtk_min_dist_km` (km) and `dtk_dt_min` (signed, hours) are the minima over these points. The CSV export mirrors the reference
`nisar_datatakes_close_to_tc.csv` columns:
`granule_id, cyclone_name, cyclone_year, sid, datatake_id, dtk_min_dist_km, dtk_dt_min`.

| Option            | Required | Description                                                        |
|-------------------|----------|--------------------------------------------------------------------|
| `--catalogdir`    | yes      | Directory of NISAR daily Parquet files to match against the tracks.|
| `--outputfile`    | no       | HTML report path (default: `cyclone_colocations.html`).            |
| `--csv`           | no       | Optional colocation CSV export.                                    |
| `--tracks-url`    | no       | CyclObs track endpoint (default: `https://cyclobs.ifremer.fr/app/api/track`).|
| `--max-dist-km`   | no       | Spatial threshold in km (default: `1000`).                         |
| `--max-dt-hours`  | no       | Temporal threshold in hours on the \|time offset\| (default: `72`).|

### CLI — `dashboard`

Render a self-contained HTML **index page** over the Ifremer SAR metadata catalogs (BIOMASS,
Sentinel-1, RADARSAT-2, RCM, ALOS-2, NISAR L-band, NISAR S-band). Each catalog is described by a
YAML entry; the page reads the Parquet *metadata* (not the data) to count files, rows and the
date span, and links to each catalog's HTML report when one is configured. An entry may set `pattern` (file
glob, default `*.parquet`) when a directory mixes several families of files, e.g.
`biomass_l1b_raw_*.parquet`.

```bash
bhoonidhi-metadata dashboard \
  --config dashboard.yaml \
  --outputfile ./out/metadata_index.html
```

### Python API

The public, versioned API (stable contract, see `AGENTS.md` section 7):

```python
import datetime as dt
from pathlib import Path

from bhoonidhi_metadata import search, extract, export
from bhoonidhi_metadata.config import config_from_yaml

# 1. Build an authenticated client from a validated Config.
config = config_from_yaml(Path("config.yaml"))
client = search.build_client(config)

# 2. Search the Bhoonidhi catalogue for a mission/date window.
items = search.search(client, mission="NISAR", start=dt.date(2026, 7, 14), end=dt.date(2026, 7, 31))

# 3. Normalize the raw STAC items into the project's tabular schema.
df = extract.to_dataframe(items, mission="NISAR")

# 4. Write the daily Parquet catalogs.
written = export.write_daily_parquet(df, output_dir=Path("./out"), mission="NISAR")
```

### Parquet schema (guaranteed)

| Column             | Type        | Content                          |
|--------------------|-------------|----------------------------------|
| `granule_id`       | str         | STAC item id (a NISAR product file name) |
| `platform`         | str         | e.g. `NISAR`                     |
| `geometry`         | str (WKT)   | acquisition footprint            |
| `start_time`       | datetime    | UTC (from `properties.datetime`) |
| `stop_time`        | datetime    | UTC (decoded from the granule name) |
| `polarization`     | list[str]   | e.g. `["VH", "VV"]`              |
| `beam_mode`        | str         | decoded bandwidth + polarization mode |
| `product_type`     | str         | e.g. `RSLC`, `GSLC`              |
| `processing_level` | str         | `L1`, `L2`                       |

This is **identical** to `metadata-asf`. Files are written with the PyArrow engine, Snappy
compression and no index; every timestamp is UTC. Any schema change implies a major version
bump plus migration notes (see `AGENTS.md`, section 7).

## Adding a mission

A mission is fully described by a profile in `src/bhoonidhi_metadata/profiles/`. Adding one
amounts to: creating the module, registering it in the `MISSIONS` dict and adding tests. The
core code (search, extract, export) never changes — see `AGENTS.md`, section 3.

## Development

```bash
make install          # editable install + dev dependencies
make test             # pytest
make check-codestyle  # ruff + black --check
make mypy             # mypy --strict on src/ and tests/
```

Integration tests performing real Bhoonidhi API calls opt in explicitly: `pytest -m integration`.

## License

MIT — see [LICENSE](LICENSE).
