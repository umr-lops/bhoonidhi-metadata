"""bhoonidhi-metadata: NISAR S-band metadata from the Bhoonidhi (NRSc) STAC API.

Public API (stable contract for downstream consumers, see ``AGENTS.md``):

* :mod:`bhoonidhi_metadata.search` — query the Bhoonidhi API for a mission/date window.
* :mod:`bhoonidhi_metadata.extract` — normalize raw items into a tabular DataFrame.
* :mod:`bhoonidhi_metadata.export` — write the daily Parquet catalogs.
* :mod:`bhoonidhi_metadata.profiles` — per-mission static description.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
