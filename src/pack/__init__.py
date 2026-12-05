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
:mod:`pack.equipment`          a component database in the style of SAM's CEC libraries
:mod:`pack.physics`            open-circuit voltage, equivalent circuit, thermal, ageing
:mod:`pack.simulate`           a site simulator with injectable faults
:mod:`pack.dispatch`           coupling asset health to how the asset is dispatched
=============================  ==================================================
"""

from pack.equipment import EquipmentDatabase, SandiaPCS, default_database
from pack.simulate import Fault, FaultKind, SimulationResult, SiteSimulator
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
    "SandiaPCS",
    "EquipmentDatabase",
    "default_database",
    "SiteSimulator",
    "SimulationResult",
    "Fault",
    "FaultKind",
]
