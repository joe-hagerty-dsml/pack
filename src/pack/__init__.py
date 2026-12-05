"""pack - performance monitoring and predictive maintenance for grid-scale storage.

A battery energy storage system reports tens of thousands of points a second
and almost none of them are diagnostic on their own. Turning that into a
statement about asset health needs three things this package keeps separate:
a **topology** that makes a tag interpretable, **physics** that says what a
healthy system should be doing, and **statistics** on the residual between
the two.

=============================  ==================================================
:mod:`pack.sku`                battery products and their series-parallel structure
:mod:`pack.telemetry`          the signal contract: units, quality, deadbands
:mod:`pack.physics`            open-circuit voltage, equivalent circuit, thermal, ageing
=============================  ==================================================
"""

from pack.sku import BatterySKU, CellSpec, Chemistry, Topology, get_sku, list_skus
from pack.telemetry import PointName, Quality, Signal, TelemetryFrame, signal

__version__ = "0.1.0"
__all__ = [
    "BatterySKU",
    "CellSpec",
    "Chemistry",
    "Topology",
    "get_sku",
    "list_skus",
    "TelemetryFrame",
    "PointName",
    "Quality",
    "Signal",
    "signal",
]
