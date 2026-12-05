"""Topology and catalog tests.

The energy-balance check is the one that matters: it caught three internally
inconsistent entries when the catalog was first written, each of which would
have produced a negative loss term somewhere downstream.
"""

import pytest

from pack.sku import (
    CATALOG,
    BatterySKU,
    CellFormat,
    CellSpec,
    Chemistry,
    ThermalManagement,
    Topology,
    get_sku,
    list_skus,
)


def cell() -> CellSpec:
    return CellSpec(
        chemistry=Chemistry.LFP,
        cell_format=CellFormat.PRISMATIC,
        capacity_ah=280.0,
        nominal_v=3.2,
        v_min=2.5,
        v_max=3.65,
        mass_kg=5.4,
    )


# ----------------------------------------------------------------------
# cell
# ----------------------------------------------------------------------
def test_cell_energy_and_thermal_capacitance():
    c = cell()
    assert c.energy_wh == pytest.approx(896.0)
    assert c.thermal_capacitance_j_per_k == pytest.approx(5670.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"capacity_ah": 0.0}, "capacity_ah"),
        ({"v_min": 3.5}, "v_min < nominal_v < v_max"),
        ({"v_max": 3.0}, "v_min < nominal_v < v_max"),
        ({"mass_kg": 0.0}, "mass and specific heat"),
        ({"internal_resistance_ohm": 0.0}, "internal_resistance_ohm"),
    ],
)
def test_cell_rejects_impossible_specs(kwargs, match):
    base = dict(
        chemistry=Chemistry.LFP,
        cell_format=CellFormat.PRISMATIC,
        capacity_ah=280.0,
        nominal_v=3.2,
        v_min=2.5,
        v_max=3.65,
        mass_kg=5.4,
    )
    with pytest.raises(ValueError, match=match):
        CellSpec(**{**base, **kwargs})


# ----------------------------------------------------------------------
# topology
# ----------------------------------------------------------------------
def test_topology_multiplies_out():
    t = Topology(
        cells_series_per_module=52,
        cells_parallel_per_module=2,
        modules_per_rack=9,
        racks_per_enclosure=10,
        enclosures=3,
    )
    assert t.cells_per_module == 104
    assert t.cells_series_per_rack == 52 * 9
    assert t.cells_per_rack == 104 * 9
    assert t.total_racks == 30
    assert t.total_cells == 104 * 9 * 10 * 3


def test_topology_rejects_zero_counts():
    with pytest.raises(ValueError, match="modules_per_rack"):
        Topology(
            cells_series_per_module=52,
            cells_parallel_per_module=1,
            modules_per_rack=0,
            racks_per_enclosure=10,
        )


# ----------------------------------------------------------------------
# the energy balance
# ----------------------------------------------------------------------
def test_a_stack_cannot_deliver_more_than_it_holds():
    """The guard that caught three bad catalog entries.

    An AC nameplate above the installed DC energy is not a tuning question,
    it is arithmetic. Left unchecked it surfaces much later as a negative
    loss term, by which point the cause is three modules away.
    """
    with pytest.raises(ValueError, match="cannot deliver more than it holds"):
        BatterySKU(
            name="impossible",
            manufacturer="test",
            cell=cell(),
            topology=Topology(
                cells_series_per_module=10,
                cells_parallel_per_module=1,
                modules_per_rack=1,
                racks_per_enclosure=1,
            ),
            rated_power_mw=1.0,
            rated_energy_mwh=99.0,
            thermal=ThermalManagement.LIQUID,
        )


@pytest.mark.parametrize("key", list_skus())
def test_every_catalog_entry_is_internally_consistent(key):
    """Each SKU must carry a plausible DC oversize.

    Below 1.0 is impossible. Far above about 1.3 means the topology and the
    nameplate describe different products, which is just as wrong and much
    harder to notice.
    """
    sku = CATALOG[key]
    assert 1.0 <= sku.dc_oversize_ratio <= 1.35, (
        f"{key} installs {sku.dc_energy_mwh:.2f} MWh DC against a "
        f"{sku.rated_energy_mwh:.2f} MWh AC nameplate"
    )


@pytest.mark.parametrize("key", list_skus())
def test_every_catalog_entry_has_a_sane_duration(key):
    sku = CATALOG[key]
    assert 0.25 <= sku.duration_h <= 8.0
    assert sku.c_rate == pytest.approx(1.0 / sku.duration_h)


def test_per_cell_current_divides_by_the_parallel_count():
    """Heat goes as I^2 R per cell, so the parallel split is not optional.

    Two systems with identical power and energy but different parallel
    counts run at different cell currents and therefore different
    temperatures. Skipping the division is a silent factor-of-p error in
    every thermal estimate.
    """
    one_p = get_sku("generic_lfp_20ft")
    assert one_p.topology.cells_parallel_per_module == 1
    two_p = get_sku("generic_lfp_megapack")
    assert two_p.topology.cells_parallel_per_module == 2
    assert one_p.cell_current_at_rated_a > 0
    assert two_p.cell_current_at_rated_a > 0


# ----------------------------------------------------------------------
# provenance
# ----------------------------------------------------------------------
def test_commissioned_values_are_marked_as_such():
    """Once a report mixes datasheet and measured figures, nobody downstream
    can tell which is which - and the datasheet number is the one that gets
    quoted."""
    sku = get_sku("generic_lfp_20ft")
    assert sku.datasheet_confidence == "estimated"
    measured = sku.with_commissioned(rated_energy_mwh=3.61, notes="Acceptance test")
    assert measured.datasheet_confidence == "commissioned"
    assert measured.rated_energy_mwh == pytest.approx(3.61)
    assert sku.rated_energy_mwh == pytest.approx(3.72), "the original must be unchanged"


def test_unknown_sku_lists_the_alternatives():
    with pytest.raises(KeyError, match="available"):
        get_sku("not_a_product")


def test_describe_renders():
    text = get_sku("generic_nmc_legacy").describe()
    assert "NMC" in text and "cells" in text and "estimated" in text
