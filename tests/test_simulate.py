"""Simulator tests.

The simulator is the measurement instrument for every detector in this
package, so these assert that the physics it produces is physics - limits
respected, energy accounted, faults distinguishable - rather than that the
numbers match a previous run.
"""

import numpy as np
import pytest

from pack.simulate import Fault, FaultKind, Instrumentation, SiteSimulator
from pack.telemetry import PointName, Quality


def profile(days=1, dt_min=1):
    n = int(days * 24 * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0
    h = hours % 24
    return np.where((h > 17) & (h < 21), 900e3, np.where((h > 10) & (h < 14), -900e3, 0.0))


def sim(**kw) -> SiteSimulator:
    return SiteSimulator(seed=3, **kw)


# ----------------------------------------------------------------------
# physics
# ----------------------------------------------------------------------
def test_cells_stay_inside_their_voltage_window():
    """A pack is limited by its weakest cell, not its mean. Without that
    constraint the simulator drives cells to 2.4 V and reports a round-trip
    efficiency no asset achieves."""
    s = sim()
    r = s.run(profile(), dt_s=60.0, ambient_c=28.0, soc0=0.4)
    cell = s.sku.cell
    assert r.cell_voltage.min() > cell.v_min
    assert r.cell_voltage.max() < cell.v_max


def test_state_of_charge_respects_the_bms_window():
    s = sim()
    r = s.run(profile(), dt_s=60.0, soc0=0.5)
    assert r.cell_soc.min() >= s.soc_min - 0.02
    assert r.cell_soc.max() <= s.soc_max + 0.02


def test_power_is_curtailed_rather_than_violating_a_limit():
    """Asking for more than the pack can deliver must reduce the delivered
    power, not produce an impossible state."""
    s = sim()
    hungry = np.full(600, 1.8e6)
    r = s.run(hungry, dt_s=60.0, soc0=0.2)
    assert float(np.sum(r.ac_power_w)) < float(np.sum(hungry))
    assert r.cell_soc.min() >= s.soc_min - 0.02


def test_round_trip_is_not_reported_for_an_unclosed_window():
    """Efficiency over an interval that ends at a different state of charge
    measures inventory change, not efficiency - it once read 145%."""
    s = sim()
    r = s.run(profile(), dt_s=60.0, soc0=0.4)
    assert abs(r.stored_energy_change_wh()) > 0
    assert np.isnan(r.round_trip_efficiency())
    assert "not measurable" in r.describe()


def test_a_closed_window_gives_a_plausible_round_trip():
    s = sim()
    n = 24 * 60
    hours = np.arange(n) / 60.0
    power = np.where(
        (hours >= 2) & (hours < 6), -375e3, np.where((hours >= 17) & (hours < 21), 327.1e3, 0.0)
    )
    r = s.run(power, dt_s=60.0, ambient_c=28.0, soc0=0.5)
    rte = r.round_trip_efficiency(tolerance=0.05)
    assert 0.70 < rte < 0.92, f"got {rte}"


def _closed_cycle_efficiency(discharge_w, discharge_h, window_h, ambient_c=28.0):
    """Bisect for the charge power that closes the window, then report both
    round-trip figures: with the auxiliary load inside, and without.

    Bisection rather than a hand-tuned number because the charge power that
    closes a window is a function of the losses being measured, so it cannot
    be written down in advance.
    """
    s = sim()
    hours = np.arange(int(window_h * 60)) / 60.0
    charge_h = 1.5 * discharge_h

    def duty(charge_w):
        return np.where(
            hours < discharge_h,
            discharge_w,
            np.where(
                (hours > discharge_h + 1) & (hours < discharge_h + 1 + charge_h), -charge_w, 0.0
            ),
        )

    # Eleven halvings of a 750 kW bracket leaves under a kilowatt of
    # uncertainty, which over a three-hour charge is a fraction of a percent
    # of throughput - well inside the tolerance round_trip_efficiency applies.
    lo, hi = 0.2 * discharge_w, 1.2 * discharge_w
    for _ in range(11):
        mid = 0.5 * (lo + hi)
        drift = s.run(duty(mid), dt_s=60.0, ambient_c=ambient_c, soc0=0.5).stored_energy_change_wh()
        lo, hi = (mid, hi) if drift < 0 else (lo, mid)

    r = s.run(duty(0.5 * (lo + hi)), dt_s=60.0, ambient_c=ambient_c, soc0=0.5)
    dt = 60.0
    out = float(np.sum(np.maximum(r.ac_power_w, 0.0))) * dt / 3600.0
    into = float(np.sum(np.maximum(-r.ac_power_w, 0.0))) * dt / 3600.0
    inventory = r.stored_energy_change_wh()
    including = r.round_trip_efficiency()
    assert not np.isnan(including), "the bisection should have closed the window"
    return out / (into - inventory), including


def test_the_auxiliary_penalty_is_set_by_the_duty_not_the_hardware():
    """The number quoted in the README and in theory section 5.1.

    Thermal management runs whether or not the battery cycles, so the same
    enclosure loses a couple of points on a tight cycle and many more on a
    shallow one spread over a day. The excluding-auxiliary figure - which is
    what a datasheet quotes - barely distinguishes the two.
    """
    tight_excl, tight_incl = _closed_cycle_efficiency(750e3, 2.0, 8)
    slow_excl, slow_incl = _closed_cycle_efficiency(750e3, 2.0, 24)
    shallow_excl, shallow_incl = _closed_cycle_efficiency(185e3, 2.0, 24)

    assert tight_excl == pytest.approx(slow_excl, abs=0.005), (
        "the excluding-auxiliary figure should barely move between the two"
    )
    assert tight_excl - tight_incl < 0.03
    assert 0.05 < slow_excl - slow_incl < 0.09
    assert shallow_excl - shallow_incl > 0.12, "the shallow duty should be far worse"
    assert shallow_incl < slow_incl < tight_incl


def test_auxiliary_load_is_a_material_share_of_losses():
    """Omitting it is the usual reason a quoted round trip beats the meter."""
    s = sim()
    n = 24 * 60
    hours = np.arange(n) / 60.0
    power = np.where(
        (hours >= 2) & (hours < 6), -375e3, np.where((hours >= 17) & (hours < 21), 327.1e3, 0.0)
    )
    r = s.run(power, dt_s=60.0, ambient_c=28.0, soc0=0.5)
    dt = 60.0
    out = float(np.sum(np.maximum(r.ac_power_w, 0))) * dt / 3.6e9
    into = float(np.sum(np.maximum(-r.ac_power_w, 0))) * dt / 3.6e9
    without_aux = out / into
    with_aux = r.round_trip_efficiency(tolerance=0.05)
    assert without_aux - with_aux > 0.03, "auxiliary load should cost several points"


def test_manufacturing_spread_produces_real_imbalance():
    """A pack of identical cells cannot reproduce the behavior every
    imbalance diagnostic keys on."""
    s = sim()
    r = s.run(profile(), dt_s=60.0, soc0=0.5)
    spread_mv = 1000.0 * float(np.ptp(r.cell_voltage[int(np.argmax(r.ac_power_w))]))
    assert 2.0 < spread_mv < 200.0


def test_cells_at_the_hot_end_of_a_rack_run_hotter():
    """Position along the coolant path is a predictor of ageing, which is
    why the gradient is modelled rather than averaged away."""
    s = sim()
    r = s.run(profile(), dt_s=60.0, ambient_c=30.0, soc0=0.5)
    per_rack = s.sku.topology.cells_per_rack
    final = r.cell_temperature_c[-1][:per_rack]
    assert final[-1] > final[0]


def test_integration_is_stable_at_a_coarse_step():
    s = sim()
    fine = s.run(profile(dt_min=1), dt_s=60.0, soc0=0.5)
    coarse = s.run(profile(dt_min=15), dt_s=900.0, soc0=0.5)
    assert np.isfinite(coarse.cell_voltage).all()
    assert abs(float(coarse.cell_soc[-1].mean()) - float(fine.cell_soc[-1].mean())) < 0.08


# ----------------------------------------------------------------------
# faults
# ----------------------------------------------------------------------
def target_index(s: SiteSimulator, rack=2, module=3, cell=7) -> int:
    t = s.sku.topology
    return rack * t.cells_per_rack + module * t.cells_per_module + cell


def run_with(kind, severity, **kw):
    s = sim()
    f = Fault(
        kind=kind,
        onset_s=6 * 3600,
        severity=severity,
        ramp_s=3 * 3600,
        rack=2,
        module=3,
        cell=7,
        **kw,
    )
    base = s.run(profile(days=2), dt_s=60.0, ambient_c=25.0, soc0=0.5)
    faulted = s.run(profile(days=2), dt_s=60.0, ambient_c=25.0, soc0=0.5, faults=[f])
    return s, base, faulted, target_index(s)


def test_resistance_growth_shows_under_load_and_not_at_rest():
    """The discriminator against a sense-wire offset, which looks identical
    in a single sample."""
    s, base, bad, tgt = run_with(FaultKind.CELL_RESISTANCE_GROWTH, 3.0)
    load = int(np.argmax(bad.ac_power_w))
    rest = int(np.argmax((np.abs(bad.ac_power_w) < 1) & (np.arange(bad.time_s.size) > 36 * 60)))
    dv_load = bad.cell_voltage[load, tgt] - base.cell_voltage[load, tgt]
    dv_rest = bad.cell_voltage[rest, tgt] - base.cell_voltage[rest, tgt]
    assert dv_load < -0.005, "must sag under load"
    assert abs(dv_rest) < abs(dv_load) / 2.0, "and recover at rest"


def test_a_soft_short_drains_charge_at_rest():
    """The precursor to thermal runaway, and nearly invisible under load
    because the leakage is small against the operating current."""
    s, base, bad, tgt = run_with(FaultKind.CELL_SELF_DISCHARGE, 0.9)
    drift = bad.cell_soc[-1, tgt] - base.cell_soc[-1, tgt]
    assert drift < -0.02


def test_capacity_fade_moves_state_of_charge_not_resistance():
    s, base, bad, tgt = run_with(FaultKind.CELL_CAPACITY_FADE, 0.25)
    assert abs(bad.cell_soc[-1, tgt] - base.cell_soc[-1, tgt]) > 0.02
    np.testing.assert_allclose(
        bad.cell_resistance_ohm[-1, tgt], base.cell_resistance_ohm[-1, tgt], rtol=0.05
    )


def test_a_sense_offset_leaves_the_true_state_untouched():
    """An instrument fault, not a battery fault. It must appear in telemetry
    and nowhere else, or a detector cannot learn to tell them apart."""
    s, base, bad, tgt = run_with(FaultKind.VOLTAGE_SENSE_OFFSET, 0.02)
    np.testing.assert_allclose(bad.cell_voltage, base.cell_voltage, atol=1e-9)
    offset_channels = [c for c in bad.telemetry.channels if "RACK02.MOD03" in c and "voltage" in c]
    assert offset_channels, "the affected module must be instrumented"


def test_a_stuck_sensor_is_marked_stale():
    s = sim()
    f = Fault(
        kind=FaultKind.THERMAL_SENSOR_STUCK, onset_s=3600, severity=1.0, rack=1, module=0, cell=0
    )
    r = s.run(profile(), dt_s=60.0, soc0=0.5, faults=[f])
    temps = r.telemetry.select("module_temperature")
    assert np.any(temps.quality & int(Quality.STALE))


def test_coolant_degradation_raises_temperature():
    s = sim()
    f = Fault(kind=FaultKind.COOLANT_DEGRADATION, onset_s=3600, severity=0.5, ramp_s=3600, rack=4)
    base = s.run(profile(), dt_s=60.0, ambient_c=30.0, soc0=0.5)
    bad = s.run(profile(), dt_s=60.0, ambient_c=30.0, soc0=0.5, faults=[f])
    per = s.sku.topology.cells_per_rack
    sl = slice(4 * per, 5 * per)
    assert bad.cell_temperature_c[-1, sl].mean() > base.cell_temperature_c[-1, sl].mean()


def test_a_fault_targeting_nothing_is_an_error():
    s = sim()
    with pytest.raises(ValueError, match="outside"):
        s.run(
            profile(),
            dt_s=60.0,
            faults=[
                Fault(kind=FaultKind.CELL_RESISTANCE_GROWTH, onset_s=0, severity=2.0, rack=999)
            ],
        )


def test_fault_ramp_is_gradual():
    f = Fault(kind=FaultKind.CELL_RESISTANCE_GROWTH, onset_s=100.0, severity=2.0, ramp_s=100.0)
    assert float(f.progress(50.0)) == 0.0
    assert float(f.progress(150.0)) == pytest.approx(0.5)
    assert float(f.progress(500.0)) == 1.0


# ----------------------------------------------------------------------
# instrumentation
# ----------------------------------------------------------------------
def test_telemetry_is_quantized_and_noisy_relative_to_truth():
    """A detector developed against clean state does not survive contact."""
    s = sim()
    r = s.run(profile(), dt_s=60.0, soc0=0.5)
    v = r.telemetry.select("cell_voltage").values[:, 0]
    v = v[np.isfinite(v)]  # comms dropouts write NaN, which is not a quantization level
    steps = np.diff(np.unique(np.round(v, 6)))
    assert steps.min() >= s.instrumentation.voltage_lsb_v - 1e-9


def test_comms_dropouts_take_a_whole_rack():
    """A lost gateway makes a cross-sectional comparison at that timestamp
    meaningless, not merely noisier."""
    s = SiteSimulator(seed=5, instrumentation=Instrumentation(comms_dropout_rate=0.01))
    r = s.run(profile(), dt_s=60.0, soc0=0.5)
    lost = (r.telemetry.quality & int(Quality.COMMS_LOST)) != 0
    assert lost.any()
    rack0 = [i for i, c in enumerate(r.telemetry.channels) if "RACK00" in c]
    rows = np.flatnonzero(lost[:, rack0[0]])
    if rows.size:
        assert lost[rows[0], rack0].all(), "the whole rack block should drop together"


def test_telemetry_samples_one_cell_per_module():
    """What real BMS hardware does, and the reason the hottest cell is never
    the one being measured."""
    s = sim()
    r = s.run(profile(), dt_s=60.0, soc0=0.5)
    n_voltage = r.telemetry.select("cell_voltage").n_channels
    assert n_voltage == s.sku.topology.total_modules
    assert n_voltage < r.n_cells


def test_the_tag_names_the_cell_that_is_actually_instrumented():
    """The tag has to say which cell it is, not which sample it was.

    Numbering the channels by sample ordinal produces tags like
    ``RACK02.MOD03.CELL021`` for what is in fact cell 0 of that module, and
    anyone injecting a fault at the cell the tag names is then watching a
    different cell entirely.
    """
    s = sim()
    r = s.run(profile(), dt_s=60.0, soc0=0.5)
    for channel in r.telemetry.select("cell_voltage").channels:
        assert PointName.parse(channel).cell == 0

    tag = "SITE.ENC01.RACK02.MOD03.CELL000.cell_voltage"
    assert tag in r.telemetry.channels
    offset = 0.02
    faulted = s.run(
        profile(),
        dt_s=60.0,
        soc0=0.5,
        faults=[
            Fault(
                kind=FaultKind.VOLTAGE_SENSE_OFFSET,
                onset_s=0.0,
                severity=offset,
                rack=2,
                module=3,
                cell=0,
            )
        ],
    )
    # nan-aware: comms dropouts punch holes in both series.
    moved = faulted.telemetry[tag] - r.telemetry[tag]
    assert np.nanmedian(moved) == pytest.approx(offset, abs=2e-3)


def test_a_fault_on_an_uninstrumented_cell_does_not_reach_telemetry():
    """A real limit on what any monitoring system can do, and the reason the
    sampling is modeled at all. One cell in fifty-two is measured, so a fault
    on one of the other fifty-one is present in the plant and absent from the
    archive until it is bad enough to move the rack."""
    s = sim()
    base = s.run(profile(), dt_s=60.0, soc0=0.5)
    faulted = s.run(
        profile(),
        dt_s=60.0,
        soc0=0.5,
        faults=[
            Fault(
                kind=FaultKind.VOLTAGE_SENSE_OFFSET,
                onset_s=0.0,
                severity=0.05,
                rack=2,
                module=3,
                cell=7,
            )
        ],
    )
    tag = "SITE.ENC01.RACK02.MOD03.CELL000.cell_voltage"
    assert np.allclose(faulted.telemetry[tag], base.telemetry[tag], equal_nan=True)
