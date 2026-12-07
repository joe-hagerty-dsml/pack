"""Battery system SKUs, and the topology that makes telemetry interpretable.

A SCADA tag called ``RACK_03_CELL_117_V`` means nothing without knowing how
many cells are in a rack, how racks map to enclosures, what chemistry the cell
is and what its nominal voltage window should be. Every diagnostic downstream
of raw telemetry depends on that structure, and getting it wrong is not a
cosmetic error: a cell-imbalance detector that assumes 416 cells per rack when
the SKU has 384 will read the first 32 cells of the next rack as outliers of
the current one.

So the topology is data, declared once, and everything else is derived.

**On the figures in this catalog.** They are nominal values transcribed from
public datasheets and conference material, and datasheets are marketing
documents: they quote beginning-of-life capacity at a reference temperature
and C-rate, they change between product revisions without changing the
product name, and they round. Treat them as *defaults for a plausible system
of that type*, not as the specification of the unit in your yard.

The commissioned values - measured capacity at the acceptance test, the
as-built rack count, the actual cell supplier for that production run - come
from the project documentation and should be passed explicitly. Every
constructor here accepts overrides for exactly that reason, and
:meth:`BatterySKU.describe` prints the provenance so a report can never
silently present a datasheet number as a measurement.

References
----------
IEC 62933-5-2:2020, *Electrical energy storage systems - Part 5-2: Safety
requirements for grid-integrated EES systems - Electrochemical-based systems*.

IEEE 1679.1-2017, *Guide for the Characterization and Evaluation of Lithium-
Based Batteries in Stationary Applications*.

MESA-ESS / SunSpec Alliance, *Energy Storage System Information Model*.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal

__all__ = [
    "Chemistry",
    "CellFormat",
    "ThermalManagement",
    "CellSpec",
    "Topology",
    "BatterySKU",
    "CATALOG",
    "get_sku",
    "list_skus",
]


class Chemistry(StrEnum):
    """Cathode chemistry, which sets almost every behavior that matters here.

    The distinction is not a label. LFP and NMC differ in open-circuit voltage
    shape, degradation mechanism, thermal runaway onset, and - critically for
    this package - in whether state of charge is observable from voltage at
    all. See :mod:`pack.physics.ocv`.
    """

    LFP = "LFP"
    """Lithium iron phosphate. Dominant in grid storage since roughly 2021:
    cheaper, longer cycle life, far higher thermal runaway onset (~270 C vs
    ~210 C), and no cobalt. The cost is a punishingly flat OCV curve."""

    NMC = "NMC"
    """Lithium nickel manganese cobalt oxide. Higher energy density, sloped
    OCV that makes voltage-based SOC estimation tractable, and a lower
    thermal runaway onset. Common in older grid installations and where
    footprint is constrained."""

    LTO = "LTO"
    """Lithium titanate anode. Very long cycle life and high power, low energy
    density, expensive. Appears in high-cycle frequency-regulation duty."""

    NCA = "NCA"
    """Nickel cobalt aluminium. Rare in grid storage; included because some
    early repurposed-automotive installations use it."""


class CellFormat(StrEnum):
    """Mechanical format, which drives thermal behavior and failure modes.

    Prismatic cells conduct heat well through their large faces and swell
    predictably against a fixed compression fixture; cylindrical cells have
    poor radial conduction and a well-characterized venting path; pouch cells
    swell freely and delaminate.
    """

    PRISMATIC = "prismatic"
    CYLINDRICAL = "cylindrical"
    POUCH = "pouch"


class ThermalManagement(StrEnum):
    """How heat leaves the enclosure.

    This decides what the thermal telemetry *means*. On an air-cooled system
    the module temperature spread across a rack is large and a gradient is
    normal; on a liquid-cooled system the same spread is a symptom.
    """

    AIR_FORCED = "forced_air"
    LIQUID = "liquid"
    IMMERSION = "immersion"
    PASSIVE = "passive"


@dataclass(frozen=True)
class CellSpec:
    """One cell, which is the only object in a BESS with real physics.

    Everything above this - module, rack, enclosure, site - is series-parallel
    bookkeeping plus thermal coupling. Getting the cell right is what makes a
    pack model worth running.

    Parameters
    ----------
    chemistry, cell_format:
        See :class:`Chemistry` and :class:`CellFormat`.
    capacity_ah:
        Nameplate capacity at the reference condition, typically C/3 at 25 C.
        Real beginning-of-life capacity is usually 1-3% above nameplate,
        because manufacturers bin conservatively.
    nominal_v:
        Mean discharge voltage. Used for energy bookkeeping, never for SOC.
    v_min, v_max:
        Manufacturer voltage limits. The BMS will generally act well before
        these, at its own configured thresholds.
    mass_kg:
        Cell mass, for thermal capacitance.
    specific_heat_j_per_kg_k:
        Lumped specific heat. 1000-1100 J/(kg K) is typical for a prismatic
        lithium-ion cell; the value is a composite of the active materials,
        electrolyte and casing, not a property of any one of them.
    internal_resistance_ohm:
        DC resistance at 50% SOC, 25 C, beginning of life. Strongly dependent
        on both temperature and state of charge, which is the reason
        :mod:`pack.physics.ecm` models it rather than treating it as a
        constant.
    """

    chemistry: Chemistry
    cell_format: CellFormat
    capacity_ah: float
    nominal_v: float
    v_min: float
    v_max: float
    mass_kg: float
    specific_heat_j_per_kg_k: float = 1050.0
    internal_resistance_ohm: float = 0.5e-3
    entropic_coeff_v_per_k: float = -0.2e-3
    """dU/dT at 50% SOC, in volts per kelvin. Sets the reversible heat term in
    the Bernardi equation, which changes sign between charge and discharge and
    is why a cell can absorb heat while charging at low rate."""

    def __post_init__(self) -> None:
        if self.capacity_ah <= 0:
            raise ValueError("capacity_ah must be positive")
        if not self.v_min < self.nominal_v < self.v_max:
            raise ValueError(
                f"require v_min < nominal_v < v_max, got "
                f"{self.v_min} / {self.nominal_v} / {self.v_max}"
            )
        if self.mass_kg <= 0 or self.specific_heat_j_per_kg_k <= 0:
            raise ValueError("mass and specific heat must be positive")
        if self.internal_resistance_ohm <= 0:
            raise ValueError("internal_resistance_ohm must be positive")

    @property
    def energy_wh(self) -> float:
        """Nominal energy, capacity times mean discharge voltage."""
        return self.capacity_ah * self.nominal_v

    @property
    def thermal_capacitance_j_per_k(self) -> float:
        """Heat required to raise the cell by one kelvin."""
        return self.mass_kg * self.specific_heat_j_per_kg_k

    @property
    def thermal_time_constant_s(self) -> float:
        """Rough lumped time constant against a 2 W/K cell-to-coolant path.

        Order-of-magnitude only, and the reason it is here: a cell with a
        multi-minute thermal time constant cannot produce the sub-second
        temperature excursions that a mis-scaled sensor reading will show, so
        this is a cheap plausibility check on thermal telemetry.
        """
        return self.thermal_capacitance_j_per_k / 2.0


@dataclass(frozen=True)
class Topology:
    """Series-parallel structure from cell to site.

    The convention here is strict and worth stating, because vendors are not
    consistent about it:

    ``cell -> module -> rack -> enclosure -> site``

    A *module* is the smallest field-replaceable unit and the smallest level
    at which temperature is usually measured. A *rack* (sometimes "string") is
    a series stack of modules with its own contactor, fuse and BMS slave. An
    *enclosure* is the container with its own thermal management and PCS
    connection. A *site* is everything behind one point of interconnection.
    """

    cells_series_per_module: int
    cells_parallel_per_module: int
    modules_per_rack: int
    racks_per_enclosure: int
    enclosures: int = 1

    def __post_init__(self) -> None:
        for name, value in (
            ("cells_series_per_module", self.cells_series_per_module),
            ("cells_parallel_per_module", self.cells_parallel_per_module),
            ("modules_per_rack", self.modules_per_rack),
            ("racks_per_enclosure", self.racks_per_enclosure),
            ("enclosures", self.enclosures),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")

    @property
    def cells_per_module(self) -> int:
        return self.cells_series_per_module * self.cells_parallel_per_module

    @property
    def cells_series_per_rack(self) -> int:
        return self.cells_series_per_module * self.modules_per_rack

    @property
    def cells_per_rack(self) -> int:
        return self.cells_per_module * self.modules_per_rack

    @property
    def cells_per_enclosure(self) -> int:
        return self.cells_per_rack * self.racks_per_enclosure

    @property
    def total_cells(self) -> int:
        return self.cells_per_enclosure * self.enclosures

    @property
    def total_racks(self) -> int:
        return self.racks_per_enclosure * self.enclosures

    @property
    def total_modules(self) -> int:
        return self.total_racks * self.modules_per_rack


@dataclass(frozen=True)
class BatterySKU:
    """A battery system product, with the topology its telemetry assumes.

    Parameters
    ----------
    name, manufacturer:
        Identification, used in reports and in SCADA point prefixes.
    cell:
        The :class:`CellSpec`.
    topology:
        The :class:`Topology`.
    rated_power_mw, rated_energy_mwh:
        Nameplate AC ratings at the point of connection, beginning of life.
        Note these are **AC** and the cell stack is DC - the difference is the
        PCS and the auxiliary load, accounted for by
        :class:`pack.equipment.SandiaPCS` and :attr:`aux_load_kw`.
    thermal:
        How the enclosure rejects heat.
    aux_load_kw_per_mwh:
        Auxiliary draw - thermal management, controls, fire system - per MWh
        of installed energy, at moderate ambient. This is the single most
        under-modeled term in BESS revenue analysis: it runs continuously,
        it scales with ambient temperature, and over a year it is a
        meaningful fraction of round-trip losses.
    datasheet_confidence:
        How much the catalog figures should be trusted. ``"published"`` means
        transcribed from a vendor datasheet; ``"estimated"`` means inferred
        from product class where the vendor does not publish the detail;
        ``"commissioned"`` is reserved for values a user supplies from their
        own acceptance test.
    notes:
        Anything a reader needs to interpret the numbers.
    """

    name: str
    manufacturer: str
    cell: CellSpec
    topology: Topology
    rated_power_mw: float
    rated_energy_mwh: float
    thermal: ThermalManagement
    aux_load_kw_per_mwh: float = 2.5
    pcs_efficiency_nominal: float = 0.985
    datasheet_confidence: Literal["published", "estimated", "commissioned"] = "estimated"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.rated_power_mw <= 0 or self.rated_energy_mwh <= 0:
            raise ValueError("ratings must be positive")
        if not 0.5 < self.pcs_efficiency_nominal <= 1.0:
            raise ValueError("pcs_efficiency_nominal must lie in (0.5, 1]")

        # A stack cannot deliver more AC energy than it holds as DC. When this
        # fires it is almost always one of three things: a cell count that
        # does not match the as-built rack, a nameplate quoted as DC being
        # entered as AC, or a vendor figure that is beginning-of-life at a
        # C-rate nobody operates at. All three are worth catching here rather
        # than as a negative loss term three modules downstream.
        if self.dc_energy_mwh < self.rated_energy_mwh:
            raise ValueError(
                f"{self.manufacturer} {self.name}: topology holds "
                f"{self.dc_energy_mwh:.3f} MWh of DC energy but the AC nameplate is "
                f"{self.rated_energy_mwh:.3f} MWh. A stack cannot deliver more than it "
                "holds - check the cell count, and check whether the nameplate is "
                "quoted DC rather than AC."
            )

    # ------------------------------------------------------------------
    @property
    def duration_h(self) -> float:
        """Energy over power. The number the market actually trades."""
        return self.rated_energy_mwh / self.rated_power_mw

    @property
    def dc_energy_mwh(self) -> float:
        """Installed DC energy implied by the cell count and nameplate.

        Compare it against :attr:`rated_energy_mwh`. A healthy design carries
        5-15% more DC energy than it sells AC, covering PCS losses, the
        unusable SOC window and end-of-warranty degradation. A ratio near 1.0
        means the AC rating is only achievable at beginning of life, which
        shows up three years later as a capacity guarantee dispute.
        """
        return self.topology.total_cells * self.cell.energy_wh / 1e6

    @property
    def dc_oversize_ratio(self) -> float:
        """Installed DC energy divided by the AC nameplate."""
        return self.dc_energy_mwh / self.rated_energy_mwh

    @property
    def c_rate(self) -> float:
        """Continuous C-rate at nameplate power."""
        return self.rated_power_mw / self.rated_energy_mwh

    @property
    def cell_current_at_rated_a(self) -> float:
        """Per-cell current at nameplate power, the number that sets heating.

        Two divisions, and both are routinely skipped. Racks sit in *parallel*
        on the DC bus, so the bus voltage is one rack's series stack and the
        site current divides between the racks; within a rack it divides again
        between the parallel cell strings. Heat generation goes as
        :math:`I^2 R` *per cell*, so getting either factor wrong is squared in
        the implied heating.

        >>> t = get_sku("generic_lfp_20ft").topology
        >>> (t.total_racks, t.cells_parallel_per_module)
        (10, 1)
        """
        bus_v = self.topology.cells_series_per_rack * self.cell.nominal_v
        if bus_v <= 0:  # pragma: no cover - guarded by Topology validation
            raise ValueError("degenerate topology")
        site_current = self.rated_power_mw * 1e6 / bus_v
        rack_current = site_current / self.topology.total_racks
        return rack_current / self.topology.cells_parallel_per_module

    @property
    def aux_load_kw(self) -> float:
        """Continuous auxiliary draw at moderate ambient."""
        return self.aux_load_kw_per_mwh * self.rated_energy_mwh

    def with_commissioned(self, **overrides) -> BatterySKU:
        """A copy carrying measured values, marked as commissioned.

        The point of the marking: once a report mixes datasheet and measured
        figures, nobody downstream can tell which is which, and the datasheet
        number inevitably becomes the one that gets quoted.

        >>> sku = get_sku("generic_lfp_20ft").with_commissioned(
        ...     rated_energy_mwh=3.72, notes="Acceptance test 2026-03-14"
        ... )
        >>> sku.datasheet_confidence
        'commissioned'
        """
        overrides.setdefault("datasheet_confidence", "commissioned")
        return replace(self, **overrides)

    def describe(self) -> str:
        t = self.topology
        lines = [
            f"{self.manufacturer} {self.name}",
            f"  rating        {self.rated_power_mw:.2f} MW / {self.rated_energy_mwh:.2f} MWh "
            f"({self.duration_h:.2f} h, {self.c_rate:.2f} C)",
            f"  chemistry     {self.cell.chemistry.value} {self.cell.cell_format.value}, "
            f"{self.cell.capacity_ah:.0f} Ah, {self.cell.nominal_v:.2f} V nominal",
            f"  topology      {t.cells_series_per_module}s{t.cells_parallel_per_module}p "
            f"per module x {t.modules_per_rack} modules x {t.racks_per_enclosure} racks "
            f"x {t.enclosures} enclosures",
            f"                {t.total_cells:,} cells, {t.total_racks:,} racks, "
            f"{t.cells_series_per_rack} in series per rack",
            f"  DC installed  {self.dc_energy_mwh:.2f} MWh "
            f"({self.dc_oversize_ratio:.2f}x the AC nameplate)",
            f"  thermal       {self.thermal.value}, auxiliary {self.aux_load_kw:.0f} kW continuous",
            f"  figures are   {self.datasheet_confidence}",
        ]
        if self.notes:
            lines.append(f"  note          {self.notes}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------
# Representative configurations spanning the grid-storage market. The
# *structure* is the contribution here; the numbers are nominal and every one
# of them should be replaced with commissioned values before a figure derived
# from them is reported. See the module docstring.
#
# Where a vendor does not publish cell-level detail - most do not - the cell
# is a plausible member of that chemistry and format class, chosen so the
# cell count multiplies out to roughly the published system energy. That
# consistency is deliberate: a topology that does not reproduce the nameplate
# is worse than no topology at all, because it silently biases every
# per-cell quantity derived from it.

_LFP_280 = CellSpec(
    chemistry=Chemistry.LFP,
    cell_format=CellFormat.PRISMATIC,
    capacity_ah=280.0,
    nominal_v=3.2,
    v_min=2.5,
    v_max=3.65,
    mass_kg=5.4,
    specific_heat_j_per_kg_k=1050.0,
    internal_resistance_ohm=0.25e-3,
    entropic_coeff_v_per_k=-0.12e-3,
)
"""The 280 Ah prismatic LFP cell that dominated grid storage from about 2021.
Near-identical cells are produced by CATL, EVE, REPT and Hithium."""

_LFP_314 = CellSpec(
    chemistry=Chemistry.LFP,
    cell_format=CellFormat.PRISMATIC,
    capacity_ah=314.0,
    nominal_v=3.2,
    v_min=2.5,
    v_max=3.65,
    mass_kg=5.7,
    specific_heat_j_per_kg_k=1050.0,
    internal_resistance_ohm=0.22e-3,
    entropic_coeff_v_per_k=-0.12e-3,
)
"""The 314 Ah successor, standard in 5 MWh-class enclosures from 2023."""

_NMC_94 = CellSpec(
    chemistry=Chemistry.NMC,
    cell_format=CellFormat.PRISMATIC,
    capacity_ah=94.0,
    nominal_v=3.68,
    v_min=2.7,
    v_max=4.15,
    mass_kg=2.1,
    specific_heat_j_per_kg_k=1000.0,
    internal_resistance_ohm=0.9e-3,
    entropic_coeff_v_per_k=-0.25e-3,
)
"""A prismatic NMC cell of the generation common in 2017-2020 installations.
Included because a monitoring platform meets these systems in the field far
more often than the product literature would suggest."""

_LTO_30 = CellSpec(
    chemistry=Chemistry.LTO,
    cell_format=CellFormat.PRISMATIC,
    capacity_ah=30.0,
    nominal_v=2.3,
    v_min=1.5,
    v_max=2.8,
    mass_kg=0.9,
    specific_heat_j_per_kg_k=1100.0,
    internal_resistance_ohm=1.1e-3,
    entropic_coeff_v_per_k=-0.05e-3,
)
"""Lithium titanate, for high-cycle frequency-regulation duty."""


CATALOG: dict[str, BatterySKU] = {
    "generic_lfp_20ft": BatterySKU(
        name="20 ft LFP enclosure, 3.7 MWh class",
        manufacturer="generic",
        cell=_LFP_280,
        topology=Topology(
            cells_series_per_module=52,
            cells_parallel_per_module=1,
            modules_per_rack=9,
            racks_per_enclosure=10,
            enclosures=1,
        ),
        rated_power_mw=1.85,
        rated_energy_mwh=3.72,
        thermal=ThermalManagement.LIQUID,
        aux_load_kw_per_mwh=2.4,
        pcs_efficiency_nominal=0.986,
        datasheet_confidence="estimated",
        notes="Representative 2h liquid-cooled 20 ft container on 280 Ah LFP.",
    ),
    "generic_lfp_5mwh": BatterySKU(
        name="20 ft LFP enclosure, 5 MWh class",
        manufacturer="generic",
        cell=_LFP_314,
        topology=Topology(
            cells_series_per_module=52,
            cells_parallel_per_module=1,
            modules_per_rack=10,
            racks_per_enclosure=10,
            enclosures=1,
        ),
        rated_power_mw=2.31,
        rated_energy_mwh=4.62,
        thermal=ThermalManagement.LIQUID,
        aux_load_kw_per_mwh=2.2,
        pcs_efficiency_nominal=0.988,
        datasheet_confidence="estimated",
        notes=(
            "The 2023-generation enclosure built on 314 Ah LFP. Vendors "
            "market this class by its DC energy (5.22 MWh here); the AC "
            "figure is what the point of connection can actually deliver."
        ),
    ),
    "generic_lfp_megapack": BatterySKU(
        name="Integrated LFP megapack, 3.9 MWh class",
        manufacturer="generic",
        cell=_LFP_280,
        topology=Topology(
            cells_series_per_module=48,
            cells_parallel_per_module=2,
            modules_per_rack=5,
            racks_per_enclosure=9,
            enclosures=1,
        ),
        rated_power_mw=1.73,
        rated_energy_mwh=3.46,
        thermal=ThermalManagement.LIQUID,
        aux_load_kw_per_mwh=2.6,
        pcs_efficiency_nominal=0.985,
        datasheet_confidence="estimated",
        notes=(
            "Integrated enclosure with the inverter inside the same unit, so "
            "the AC rating already includes conversion."
        ),
    ),
    "generic_nmc_legacy": BatterySKU(
        name="Air-cooled NMC enclosure, 2.8 MWh class",
        manufacturer="generic",
        cell=_NMC_94,
        topology=Topology(
            cells_series_per_module=14,
            cells_parallel_per_module=2,
            modules_per_rack=22,
            racks_per_enclosure=12,
            enclosures=1,
        ),
        rated_power_mw=1.14,
        rated_energy_mwh=2.28,
        thermal=ThermalManagement.AIR_FORCED,
        aux_load_kw_per_mwh=4.5,
        pcs_efficiency_nominal=0.978,
        datasheet_confidence="estimated",
        notes=(
            "Air-cooled NMC of the 2018-2020 generation. Higher auxiliary "
            "load and a much wider module temperature spread than liquid "
            "cooling - normal here, a symptom elsewhere."
        ),
    ),
    "generic_lto_fastcycle": BatterySKU(
        name="LTO high-cycle enclosure, 1.1 MWh class",
        manufacturer="generic",
        cell=_LTO_30,
        topology=Topology(
            cells_series_per_module=20,
            cells_parallel_per_module=8,
            modules_per_rack=14,
            racks_per_enclosure=8,
            enclosures=1,
        ),
        rated_power_mw=2.20,
        rated_energy_mwh=1.10,
        thermal=ThermalManagement.LIQUID,
        aux_load_kw_per_mwh=6.0,
        pcs_efficiency_nominal=0.980,
        datasheet_confidence="estimated",
        notes="2 C continuous, for frequency regulation rather than arbitrage.",
    ),
}


def list_skus() -> list[str]:
    """Catalog keys, for discovery."""
    return sorted(CATALOG)


def get_sku(key: str) -> BatterySKU:
    """Look up a catalog SKU by key.

    >>> get_sku("generic_lfp_5mwh").topology.total_cells
    5200
    """
    try:
        return CATALOG[key]
    except KeyError:
        raise KeyError(f"unknown SKU {key!r}; available: {list_skus()}") from None
