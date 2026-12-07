"""Physics tests.

Most of these assert a property that must hold for the model to be the model
it claims to be - a sign, a conservation, an identifiability - rather than a
number that happened to come out of a previous run.
"""

import numpy as np
import pytest

from pack.physics.degradation import DegradationModel, calendar_fade, combine_fade, cycle_fade
from pack.physics.ecm import ECMParameters, TheveninECM, identify_from_pulse
from pack.physics.ocv import lfp_ocv, lto_ocv, nmc_ocv, ocv_for
from pack.physics.thermal import LumpedThermal, bernardi_heat, coolant_effectiveness
from pack.sku import Chemistry, get_sku


# ======================================================================
# open-circuit voltage
# ======================================================================
def test_ocv_is_monotonic_for_every_chemistry():
    """A non-monotonic curve makes the inverse multi-valued, so it is
    rejected at construction rather than producing a silently wrong SOC."""
    for curve in (lfp_ocv(), nmc_ocv(), lto_ocv()):
        assert np.all(np.diff(curve.voltage) > 0)


def test_ocv_inverts_itself():
    curve = nmc_ocv()
    z = np.linspace(0.05, 0.95, 19)
    np.testing.assert_allclose(curve.invert(curve(z)), z, atol=1e-3)


def test_lfp_has_a_plateau_and_nmc_does_not():
    """The central fact about LFP monitoring, asserted rather than assumed."""
    lo, hi = lfp_ocv().plateau_bounds()
    assert hi - lo > 0.5, "LFP should be flat across most of the usable range"
    nmc_lo, nmc_hi = nmc_ocv().plateau_bounds()
    assert np.isnan(nmc_lo) or (nmc_hi - nmc_lo) < 0.2


def test_lfp_plateau_destroys_soc_observability():
    """With a realistic 5 mV error, LFP mid-plateau SOC is uncertain by many
    percent while NMC is uncertain by about one."""
    lfp = lfp_ocv().soc_uncertainty_from_voltage(0.5, voltage_sigma_v=0.005)
    nmc = nmc_ocv().soc_uncertainty_from_voltage(0.5, voltage_sigma_v=0.005)
    assert float(lfp) > 0.04
    assert float(nmc) < 0.015
    assert float(lfp) > 4 * float(nmc)


def test_lfp_hysteresis_is_comparable_to_the_whole_plateau_rise():
    """Why direction matters more than position on this chemistry."""
    curve = lfp_ocv()
    plateau_rise = float(curve(0.9) - curve(0.2))
    assert curve.hysteresis_v > 0.2 * plateau_rise


def test_ocv_clamps_rather_than_extrapolating():
    curve = lfp_ocv()
    assert float(curve(1.5)) == pytest.approx(float(curve(1.0)))
    assert float(curve(-0.5)) == pytest.approx(float(curve(0.0)))


def test_entropic_coefficient_is_available_and_small():
    curve = lfp_ocv()
    assert abs(float(curve.dudt(0.5))) < 1e-3


def test_ocv_for_dispatches_on_chemistry():
    assert ocv_for(Chemistry.LFP).chemistry is Chemistry.LFP
    assert ocv_for(Chemistry.NMC).chemistry is Chemistry.NMC


# ======================================================================
# equivalent circuit
# ======================================================================
def params() -> ECMParameters:
    return ECMParameters(r0_ohm=0.25e-3, r1_ohm=0.18e-3, c1_farad=4000.0)


def test_resistance_rises_when_cold_and_at_the_rails():
    p = params()
    assert float(p.resistance(0.0, 0.5)) > 1.8 * float(p.resistance(25.0, 0.5))
    assert float(p.resistance(25.0, 0.05)) > float(p.resistance(25.0, 0.5))


def test_normalizing_undoes_the_correction():
    """The operation that makes resistance trendable across seasons."""
    p = params()
    measured = float(p.resistance(5.0, 0.2))
    assert p.normalize_to_reference(measured, 5.0, 0.2) == pytest.approx(p.r0_ohm)


def test_discharge_pulls_terminal_voltage_below_open_circuit():
    model = TheveninECM(ocv=lfp_ocv(), params=params(), capacity_ah=280.0)
    out = model.simulate(np.full(50, 140.0), dt_s=1.0, soc0=0.5)
    assert np.all(out["voltage"] < float(lfp_ocv()(0.5)))


def test_hysteresis_is_a_state_not_a_switch():
    """Modelled as an instantaneous flip, hysteresis puts its full width into
    the first sample after any current step - indistinguishable from an ohmic
    drop, and enough to inflate a pulse-identified resistance by half."""
    model = TheveninECM(ocv=lfp_ocv(), params=params(), capacity_ah=280.0)
    out = model.simulate(np.full(100, 140.0), dt_s=1.0, soc0=0.5)
    h = out["hysteresis"]
    assert abs(h[0]) < 0.05, "the state should barely have moved after one sample"
    assert h[-1] < h[0], "and should slew toward the discharge branch"
    assert h[-1] > -1.0


def test_coulomb_counting_conserves_charge():
    model = TheveninECM(ocv=lfp_ocv(), params=params(), capacity_ah=100.0, coulombic_efficiency=1.0)
    # 100 A for 1800 s = 50 Ah out of 100 Ah
    out = model.simulate(np.full(1800, 100.0), dt_s=1.0, soc0=0.9)
    assert out["soc"][-1] == pytest.approx(0.9 - 0.5 + 100.0 / 360000.0, abs=1e-3)


def test_simulation_is_independent_of_step_size():
    """Exact zero-order-hold integration, so a model fitted on one-second
    data runs unchanged on coarser archives."""
    model = TheveninECM(ocv=lfp_ocv(), params=params(), capacity_ah=280.0)
    fine = model.simulate(np.full(600, 140.0), dt_s=0.1, soc0=0.5)
    coarse = model.simulate(np.full(60, 140.0), dt_s=1.0, soc0=0.5)
    assert coarse["voltage"][-1] == pytest.approx(fine["voltage"][-1], abs=2e-4)


# ----------------------------------------------------------------------
# pulse identification: what a coarse archive can and cannot see
# ----------------------------------------------------------------------
def pulse(dt: float):
    model = TheveninECM(ocv=lfp_ocv(), params=params(), capacity_ah=280.0)
    i = np.concatenate([np.zeros(max(2, int(5 / dt))), np.full(max(8, int(10 / dt)), 140.0)])
    out = model.simulate(i, dt_s=dt, soc0=0.5, temperature_c=25.0)
    t = np.arange(i.size) * dt
    return t, out["voltage"], i


def test_fast_sampling_recovers_the_time_constant():
    t, v, i = pulse(0.05)
    r = identify_from_pulse(t, v, i, ocv=lfp_ocv(), capacity_ah=280.0, soc0=0.5)
    assert r.tau1_s == pytest.approx(params().tau1_s, rel=0.05)
    assert not r.r0_is_sampling_limited


def test_the_total_resistance_survives_any_cadence_but_the_split_does_not():
    """The result that decides what a monitoring platform should trend.

    Past the charge-transfer time constant the first post-step sample has
    already absorbed most of the RC response, so R0 and R1 trade against each
    other without bound - but their sum is untouched. Trend the sum.
    """
    truth_total = params().r0_ohm + params().r1_ohm
    r0_errors = []
    for dt in (0.05, 0.25, 1.0):
        t, v, i = pulse(dt)
        r = identify_from_pulse(t, v, i, ocv=lfp_ocv(), capacity_ah=280.0, soc0=0.5)
        assert r.r_total_ohm == pytest.approx(truth_total, rel=0.02), f"total at dt={dt}"
        r0_errors.append(abs(r.r0_ohm / params().r0_ohm - 1.0))
    assert r0_errors[-1] > 0.4, "R0 alone should be badly biased at 1 s cadence"
    assert r0_errors[0] < 0.1


def test_sampling_limitation_is_flagged():
    t, v, i = pulse(1.0)
    r = identify_from_pulse(t, v, i, ocv=lfp_ocv(), capacity_ah=280.0, soc0=0.5)
    assert r.r0_is_sampling_limited
    assert "sampling-limited" in r.summary()


def test_a_flat_tail_at_coarse_cadence_is_still_sampling_limited():
    """The case that is easiest to report backwards.

    By two seconds the relaxation has finished between samples, so there is no
    tail left to fit and the exponential branch never runs. That is the *most*
    contaminated reading of all - the voltage jump now contains the whole RC
    response - and it must not come back looking like a clean ohmic
    measurement. The sum still survives, which is the whole point of trending
    it.
    """
    t, v, i = pulse(2.0)
    r = identify_from_pulse(t, v, i, ocv=lfp_ocv(), capacity_ah=280.0, soc0=0.5)
    assert np.isnan(r.tau1_s), "no tail should have been fitted at this cadence"
    assert r.r0_is_sampling_limited
    assert r.r0_ohm / params().r0_ohm > 1.4, "r0 has absorbed the charge-transfer branch"
    assert r.r_total_ohm == pytest.approx(params().r0_ohm + params().r1_ohm, rel=0.02)


def test_removing_the_ocv_trajectory_fixes_the_time_constant():
    """Without it the exponential fit absorbs the discharge drift and reports
    a time constant several times too long."""
    t, v, i = pulse(0.1)
    raw = identify_from_pulse(t, v, i)
    fixed = identify_from_pulse(t, v, i, ocv=lfp_ocv(), capacity_ah=280.0, soc0=0.5)
    assert fixed.tau1_s == pytest.approx(params().tau1_s, rel=0.1)
    assert raw.tau1_s > 1.5 * fixed.tau1_s


def test_a_window_with_no_step_is_rejected():
    t = np.arange(20.0)
    with pytest.raises(ValueError, match="no identifiable step"):
        identify_from_pulse(t, np.full(20, 3.2), np.zeros(20))


# ======================================================================
# thermal
# ======================================================================
def test_reversible_heat_changes_sign_with_current_direction():
    """The term that an I-squared-R model omits, and the reason a pack can
    come off a slow charge cooler than it went on."""
    dudt = -0.12e-3
    dis = bernardi_heat(100.0, 0.05, 25.0, dudt)
    chg = bernardi_heat(-100.0, 0.05, 25.0, dudt)
    assert dis["reversible_w"] > 0, "discharge heats"
    assert chg["reversible_w"] < 0, "charge cools"
    assert dis["irreversible_w"] == pytest.approx(chg["irreversible_w"])


def test_a_low_rate_charge_can_be_net_endothermic():
    cell = get_sku("generic_lfp_20ft").cell
    i = 0.2 * cell.capacity_ah
    eta = i * cell.internal_resistance_ohm
    h = bernardi_heat(-i, eta, 25.0, float(lfp_ocv().dudt(0.5)))
    assert h["total_w"] < 0


def test_reversible_term_dominates_at_low_rate_and_not_at_high():
    """Its ratio to the irreversible term scales as 1/I, so a model keeping
    only I-squared-R is missing the dominant term at low C-rate."""
    cell = get_sku("generic_lfp_20ft").cell
    dudt = float(lfp_ocv().dudt(0.5))
    ratios = []
    for crate in (0.2, 1.0):
        i = crate * cell.capacity_ah
        h = bernardi_heat(i, i * cell.internal_resistance_ohm, 25.0, dudt)
        ratios.append(abs(h["reversible_w"]) / h["irreversible_w"])
    assert ratios[0] > 2.0
    assert ratios[1] < 1.0


def test_thermal_node_reaches_the_analytic_steady_state():
    node = LumpedThermal(thermal_capacitance_j_per_k=5000.0, conductance_w_per_k=2.0)
    out = node.simulate(np.full(20000, 10.0), dt_s=10.0, ambient_c=20.0)
    assert out.temperature_c[-1] == pytest.approx(20.0 + 10.0 / 2.0, abs=1e-6)
    assert node.step_rise_k(10.0) == pytest.approx(5.0)


def test_thermal_integration_is_step_size_independent():
    node = LumpedThermal(thermal_capacitance_j_per_k=5000.0, conductance_w_per_k=2.0)
    fine = node.simulate(np.full(6000, 10.0), dt_s=1.0, ambient_c=20.0)
    coarse = node.simulate(np.full(60, 10.0), dt_s=100.0, ambient_c=20.0)
    assert coarse.temperature_c[-1] == pytest.approx(fine.temperature_c[-1], abs=1e-6)


def test_conductance_is_recovered_from_quasi_steady_operation():
    node = LumpedThermal(thermal_capacitance_j_per_k=5670.0, conductance_w_per_k=1.1)
    t = np.arange(4000) * 60.0
    q = 5.0 + 3.0 * np.sin(2 * np.pi * t / (12 * 3600))
    out = node.simulate(q, dt_s=60.0, ambient_c=25.0)
    est = coolant_effectiveness(out.temperature_c, q, np.full(t.size, 25.0))
    assert est["conductance_w_per_k"] == pytest.approx(1.1, rel=0.05)


def test_conductance_estimate_refuses_a_window_without_heat():
    with pytest.raises(ValueError, match="cannot be estimated"):
        coolant_effectiveness(np.full(50, 25.0), np.zeros(50), np.full(50, 25.0))


# ======================================================================
# degradation
# ======================================================================
def test_fade_grows_with_time_temperature_and_state_of_charge():
    assert calendar_fade(365, 25, 0.5) > calendar_fade(100, 25, 0.5)
    assert calendar_fade(365, 35, 0.5) > calendar_fade(365, 25, 0.5)
    assert calendar_fade(365, 25, 0.9) > calendar_fade(365, 25, 0.5)


def test_cycle_fade_grows_with_throughput_depth_and_rate():
    assert cycle_fade(2e5, 0.8, 0.5) > cycle_fade(1e5, 0.8, 0.5)
    assert cycle_fade(1e5, 0.9, 0.5) > cycle_fade(1e5, 0.5, 0.5)
    assert cycle_fade(1e5, 0.8, 1.0) > cycle_fade(1e5, 0.8, 0.25)


def test_mechanisms_combine_in_quadrature_not_linearly():
    """Both consume the same stock of cyclable lithium, so the damages add,
    not the fades. Adding fades directly overstates the total by 41% when
    the two are equal."""
    assert float(combine_fade(0.1, 0.1)) == pytest.approx(np.sqrt(0.02))
    assert float(combine_fade(0.1, 0.1)) < 0.1 + 0.1
    assert float(combine_fade(0.1, 0.0)) == pytest.approx(0.1)


def test_default_rates_give_a_plausible_grid_lifetime():
    """A model whose defaults retire a battery in five years is not a
    starting point, it is a liability."""
    years = (
        DegradationModel()
        .project(np.arange(0, 365 * 20, 30.0), temperature_c=25.0, soc_mean=0.5)
        .years_to(0.80)
    )
    assert 8.0 < years < 20.0


def test_hotter_operation_shortens_life_substantially():
    days = np.arange(0, 365 * 20, 30.0)
    mdl = DegradationModel()
    cool = mdl.project(days, temperature_c=20.0, soc_mean=0.5).years_to(0.80)
    hot = mdl.project(days, temperature_c=35.0, soc_mean=0.5).years_to(0.80)
    assert hot < 0.6 * cool


def test_resting_at_a_lower_state_of_charge_helps():
    days = np.arange(0, 365 * 20, 30.0)
    mdl = DegradationModel()
    low = mdl.project(days, temperature_c=25.0, soc_mean=0.5).years_to(0.80)
    high = mdl.project(days, temperature_c=25.0, soc_mean=0.9).years_to(0.80)
    assert high < low


def test_the_mechanism_split_is_unidentifiable_at_constant_duty():
    """Calendar damage goes as t and cycle damage as throughput, which under
    fixed duty *is* t times a constant - the design columns are the same
    vector and least squares returns an arbitrary point on the ridge.

    The fit must say so rather than invent a split.
    """
    days = np.arange(0, 365 * 12, 30.0)
    observed = DegradationModel(k_calendar=0.0030, k_cycle=2.4e-4).project(
        days, temperature_c=25.0, soc_mean=0.6
    )
    fitted = DegradationModel().fit(
        days, observed.capacity_fraction, temperature_c=25.0, soc_mean=0.6
    )
    assert fitted.split_identifiable is False
    assert fitted.fit_condition_number > 1e6
    # The total is still reproduced, which is the part that was identifiable.
    again = fitted.project(days, temperature_c=25.0, soc_mean=0.6)
    np.testing.assert_allclose(again.capacity_fraction, observed.capacity_fraction, atol=2e-3)
    assert "not identifiable" in again.summary()


def test_a_temperature_swing_makes_the_split_identifiable():
    """The two mechanisms have different activation energies, so a seasonal
    swing separates them - and then both constants are recovered."""
    days = np.arange(0, 365 * 12, 30.0)
    temps = 25.0 + 10.0 * np.sin(2 * np.pi * days / 365.25)
    truth = DegradationModel(k_calendar=0.0030, k_cycle=2.4e-4)
    observed = truth.project(days, temperature_c=temps, soc_mean=0.6)
    fitted = DegradationModel().fit(
        days, observed.capacity_fraction, temperature_c=temps, soc_mean=0.6
    )
    assert fitted.split_identifiable is True
    assert fitted.fit_condition_number < 1e6
    assert fitted.k_calendar == pytest.approx(truth.k_calendar, rel=0.05)
    assert fitted.k_cycle == pytest.approx(truth.k_cycle, rel=0.05)


def test_projection_past_the_fitted_range_is_flagged():
    days = np.arange(0, 365 * 5, 30.0)
    observed = DegradationModel().project(days)
    fitted = DegradationModel().fit(days, observed.capacity_fraction)
    far = fitted.project(np.arange(0, 365 * 20, 30.0))
    assert far.extrapolated_beyond_fit
    assert "extrapolated" in far.summary()


def test_the_knee_is_warned_about_rather_than_extrapolated_through():
    mdl = DegradationModel()
    assert mdl.knee_warning(0.95) is None
    assert "approaching" in (mdl.knee_warning(0.78) or "")
    assert "well past the knee" in (mdl.knee_warning(0.60) or "")


def test_resistance_rises_faster_than_capacity_falls():
    mdl = DegradationModel()
    assert float(mdl.resistance_fraction(0.80)) > 1.0 + (1.0 - 0.80)


def test_fit_rejects_a_capacity_history_that_is_not_a_fraction():
    with pytest.raises(ValueError, match="fraction of beginning-of-life"):
        DegradationModel().fit(np.arange(10.0), np.full(10, 280.0))
