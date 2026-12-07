"""Equipment database tests, in the style of SAM's CEC libraries."""

import numpy as np
import pytest

from pack.equipment import (
    EquipmentDatabase,
    PCSOperatingPoint,
    SandiaPCS,
    default_database,
    fit_sandia_from_efficiency_curve,
)

CURVE = {0.05: 0.900, 0.10: 0.950, 0.20: 0.972, 0.30: 0.980, 0.50: 0.985, 0.75: 0.986, 1.00: 0.984}


def fitted(paco=2_000_000.0) -> SandiaPCS:
    pts = [PCSOperatingPoint(dc_power_w=f * paco / e, efficiency=e) for f, e in CURVE.items()]
    return fit_sandia_from_efficiency_curve(
        pts, name="test", manufacturer="t", paco_w=paco, vdco_v=1200.0, pnt_w=250.0
    )


def test_a_converter_cannot_be_a_source():
    with pytest.raises(ValueError, match="below paco_w"):
        SandiaPCS(
            name="x",
            manufacturer="y",
            paco_w=1e6,
            pdco_w=9e5,
            vdco_v=1000,
            pso_w=100,
            c0=-1e-8,
            c1=0,
            c2=0,
            c3=0,
        )


def test_non_negative_curvature_is_rejected():
    with pytest.raises(ValueError, match="curvature"):
        SandiaPCS(
            name="x",
            manufacturer="y",
            paco_w=1e6,
            pdco_w=1.02e6,
            vdco_v=1000,
            pso_w=100,
            c0=1e-8,
            c1=0,
            c2=0,
            c3=0,
        )


def test_efficiency_collapses_at_low_load():
    """Fixed self-consumption, not a curve shape. A battery on regulation
    duty lives here, and a flat-efficiency assumption misses it entirely."""
    pcs = fitted()
    curve = pcs.efficiency_curve(np.array([0.02, 0.05, 0.5]))
    assert curve["efficiency"][0] < curve["efficiency"][1] < curve["efficiency"][2]
    assert curve["efficiency"][0] < 0.85


def test_below_self_consumption_the_unit_consumes():
    pcs = fitted()
    assert float(pcs.ac_from_dc(pcs.pso_w * 0.5)) < 0


def test_dc_from_ac_inverts_ac_from_dc():
    pcs = fitted()
    dc = np.array([1e5, 5e5, 1e6, 2e6])
    np.testing.assert_allclose(pcs.dc_from_ac(pcs.ac_from_dc(dc)), dc, rtol=1e-9)


def test_output_is_clipped_at_the_rating():
    pcs = fitted()
    assert float(pcs.ac_from_dc(1e9)) == pytest.approx(pcs.paco_w)


def test_charging_is_less_efficient_than_discharging():
    """Rectification is not the inverse of inversion, and assuming it is
    flatters round-trip efficiency."""
    pcs = fitted()
    ac = 1e6
    discharge_dc = float(pcs.dc_from_ac(ac))
    charge_dc = float(pcs.charge_dc_from_ac(ac))
    assert charge_dc < ac, "charging must deliver less DC than the AC drawn"
    assert (ac / discharge_dc) > (charge_dc / ac)


def test_the_fit_reproduces_the_curve_it_was_given():
    pcs = fitted()
    out = pcs.efficiency_curve(np.array(list(CURVE)))
    np.testing.assert_allclose(out["efficiency"], list(CURVE.values()), atol=0.01)
    assert pcs.provenance == "fitted"


def test_the_fit_refuses_points_that_are_not_one_converter():
    pts = [
        PCSOperatingPoint(dc_power_w=1e5, efficiency=0.50),
        PCSOperatingPoint(dc_power_w=5e5, efficiency=0.99),
        PCSOperatingPoint(dc_power_w=1e6, efficiency=0.40),
        PCSOperatingPoint(dc_power_w=2e6, efficiency=0.98),
    ]
    with pytest.raises(ValueError):
        fit_sandia_from_efficiency_curve(pts, name="x", manufacturer="y", paco_w=2e6, vdco_v=1200)


def test_efficiency_as_a_percentage_is_caught():
    with pytest.raises(ValueError, match="fraction"):
        PCSOperatingPoint(dc_power_w=1e6, efficiency=98.5)


# ----------------------------------------------------------------------
# the library
# ----------------------------------------------------------------------
def test_bundled_library_loads_and_is_consistent():
    db = default_database()
    assert len(db) >= 5
    for pcs in db.pcs.values():
        assert 0.90 < pcs.cec_weighted_efficiency() < 1.0
        assert pcs.provenance == "representative"


def test_cec_weighted_differs_from_the_headline():
    """The weighting exists because peak efficiency is unrepresentative."""
    pcs = default_database().get("2 MW utility PCS")
    assert pcs.cec_weighted_efficiency() != pytest.approx(pcs.nominal_efficiency, abs=1e-4)


def test_energy_weighting_exposes_the_oversizing_penalty():
    """A converter twice the size of its duty loses several points on a
    low-load profile, where fixed self-consumption dominates."""
    db = default_database()
    rng = np.random.default_rng(0)
    regulation = 1.85e6 * rng.uniform(0.0, 0.12, 4000)
    small = db.energy_weighted_efficiency("2 MW utility PCS", regulation)
    large = db.energy_weighted_efficiency("3.6 MW integrated PCS", regulation)
    assert small - large > 0.04, "oversizing should cost multiple points on this duty"


def test_duty_profile_changes_the_selection():
    """Two duties, same site rating, different right answer.

    A unit chosen on a single operating point - or worse, on the headline CEC
    figure - is the largest adequate one, which is correct for full-power
    arbitrage and costs several points on a low-load regulation duty where
    fixed self-consumption dominates.
    """
    db = default_database()
    rng = np.random.default_rng(0)
    regulation = 1.85e6 * rng.uniform(0.0, 0.12, 4000)
    arbitrage = np.where(rng.random(4000) < 0.5, 1.8e6, -1.8e6)

    for_regulation = db.best_for(1850, headroom=1.0, duty_profile_w=regulation)
    for_arbitrage = db.best_for(1850, headroom=1.0, duty_profile_w=arbitrage)
    at_a_point = db.best_for(1850, headroom=1.0)

    assert for_regulation.name != for_arbitrage.name, "the duty should decide"
    assert for_regulation.paco_w < for_arbitrage.paco_w
    for chosen in (for_regulation, for_arbitrage, at_a_point):
        assert chosen.paco_w >= 1.85e6

    # Choosing without a duty profile picks the arbitrage answer, and on
    # regulation duty that choice is expensive.
    assert at_a_point.name == for_arbitrage.name
    penalty = db.energy_weighted_efficiency(
        for_regulation, regulation
    ) - db.energy_weighted_efficiency(at_a_point, regulation)
    assert penalty > 0.05, "the point-based choice should cost multiple points here"


def test_round_trip_through_json(tmp_path):
    db = default_database()
    path = db.to_json(tmp_path / "lib.json")
    again = EquipmentDatabase.from_json(path)
    assert again.names() == db.names()


def test_cec_csv_rejects_a_file_that_is_not_the_database(tmp_path):
    bad = tmp_path / "nope.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="does not look like the CEC"):
        EquipmentDatabase.from_cec_csv(bad)


def test_asking_for_more_than_the_library_holds_says_so():
    with pytest.raises(ValueError, match="no PCS in the library reaches"):
        default_database().best_for(50_000)
