"""Dispatch coupling tests.

Skipped wholesale when ``arb`` is absent: the optimizer is an optional
dependency and the physics must install and test without it.
"""

import numpy as np
import pytest

from pack.physics.degradation import DegradationModel
from pack.sku import get_sku

arb = pytest.importorskip("arb", reason="dispatch coupling needs the dispatch extra")

from pack.dispatch import (  # noqa: E402
    closed_loop_dispatch,
    derated_spec,
    marginal_degradation_cost,
)

SKU = get_sku("generic_lfp_20ft")
MODEL = DegradationModel()


def prices(hours=24 * 14, seed=0):
    rng = np.random.default_rng(seed)
    h = np.arange(hours)
    p = 35 + 30 * np.sin(2 * np.pi * (h % 24 - 8) / 24) + rng.normal(0, 9, hours)
    return p + (rng.random(hours) < 0.004) * rng.exponential(500, hours)


# ----------------------------------------------------------------------
# pricing
# ----------------------------------------------------------------------
def test_degradation_costs_more_when_hot():
    cool = marginal_degradation_cost(MODEL, SKU, temperature_c=10.0)
    hot = marginal_degradation_cost(MODEL, SKU, temperature_c=40.0)
    assert hot.usd_per_mwh > cool.usd_per_mwh


def test_marginal_cost_already_excludes_calendar_fade():
    """The marginal cost is a derivative with respect to throughput, and
    calendar damage does not move with throughput - so it drops out of the
    derivative on its own.

    Discounting it again by ``1 - calendar_share`` removes it twice. That
    bug was in this module, it made the marginal cost *fall* with
    temperature, and the resulting claim - that heat makes cycling cheaper -
    was reported as a finding before it was caught.
    """
    p = marginal_degradation_cost(MODEL, SKU, temperature_c=35.0)
    assert p.avoidable_usd_per_mwh == pytest.approx(p.usd_per_mwh)


def test_heat_raises_both_the_damage_and_the_marginal_cost():
    """Cycle fade is itself Arrhenius, so a cycle run hot costs more. The
    calendar *share* rises too, but that is a diagnostic about where the
    life is going, not a discount on the cycle."""
    cool = marginal_degradation_cost(MODEL, SKU, temperature_c=10.0)
    hot = marginal_degradation_cost(MODEL, SKU, temperature_c=40.0)
    assert hot.calendar_share > cool.calendar_share
    assert hot.usd_per_mwh > cool.usd_per_mwh


def test_fully_allocated_always_exceeds_marginal():
    """Square-root fade is concave in throughput, so the average cost over a
    horizon is always above the marginal cost at the end of it. Charging the
    average against a marginal decision under-dispatches the asset."""
    for temperature in (10.0, 25.0, 40.0):
        p = marginal_degradation_cost(MODEL, SKU, temperature_c=temperature)
        assert p.fully_allocated_usd_per_mwh > 2.0 * p.usd_per_mwh


def test_deeper_cycles_cost_more():
    shallow = marginal_degradation_cost(MODEL, SKU, depth_of_discharge=0.3)
    deep = marginal_degradation_cost(MODEL, SKU, depth_of_discharge=0.9)
    assert deep.usd_per_mwh > shallow.usd_per_mwh
    assert deep.avoidable_usd_per_mwh > shallow.avoidable_usd_per_mwh


def test_cost_scales_with_replacement_price():
    cheap = marginal_degradation_cost(MODEL, SKU, replacement_cost_usd_per_kwh=100.0)
    dear = marginal_degradation_cost(MODEL, SKU, replacement_cost_usd_per_kwh=300.0)
    assert dear.usd_per_mwh == pytest.approx(3.0 * cheap.usd_per_mwh, rel=1e-6)


def test_a_stricter_end_of_life_raises_the_cost():
    lenient = marginal_degradation_cost(MODEL, SKU, end_of_life=0.60)
    strict = marginal_degradation_cost(MODEL, SKU, end_of_life=0.85)
    assert strict.usd_per_mwh > lenient.usd_per_mwh


def test_avoidable_is_never_above_the_total():
    p = marginal_degradation_cost(MODEL, SKU, temperature_c=32.0)
    assert 0.0 <= p.avoidable_usd_per_mwh <= p.usd_per_mwh
    assert "unavoidable" in p.summary()


def test_invalid_replacement_cost_is_rejected():
    with pytest.raises(ValueError, match="replacement_cost"):
        marginal_degradation_cost(MODEL, SKU, replacement_cost_usd_per_kwh=0.0)


# ----------------------------------------------------------------------
# derating
# ----------------------------------------------------------------------
def test_state_of_health_scales_usable_energy():
    full = derated_spec(SKU, state_of_health=1.0)
    aged = derated_spec(SKU, state_of_health=0.85)
    assert aged.energy_mwh == pytest.approx(0.85 * full.energy_mwh)
    assert aged.power_mw == full.power_mw, "power is inverter-limited, not capacity-limited"


def test_round_trip_efficiency_is_split_symmetrically():
    spec = derated_spec(SKU, round_trip_efficiency=0.872)
    assert spec.round_trip == pytest.approx(0.872, rel=1e-9)
    assert spec.eta_charge == pytest.approx(spec.eta_discharge)


def test_an_impossible_efficiency_is_rejected():
    with pytest.raises(ValueError, match="round_trip_efficiency"):
        derated_spec(SKU, round_trip_efficiency=1.4)


def test_an_impossible_soc_window_is_rejected():
    with pytest.raises(ValueError, match="soc_min < soc_max"):
        derated_spec(SKU, soc_min=0.9, soc_max=0.2)


# ----------------------------------------------------------------------
# the loop
# ----------------------------------------------------------------------
def test_the_loop_converges_to_a_fixed_point():
    """The right degradation charge depends on how deeply the battery will
    cycle, and how deeply it cycles depends on the charge. Picking one up
    front and optimizing once answers a question nobody asked."""
    r = closed_loop_dispatch(prices(), SKU, MODEL, temperature_c=30.0)
    assert r.converged
    assert r.iterations <= 12
    assert r.cycle_cost_usd_per_mwh > 0


def test_the_fixed_point_is_self_consistent():
    """At convergence the assumed cost equals the cost the schedule causes."""
    r = closed_loop_dispatch(prices(), SKU, MODEL, temperature_c=30.0, tolerance=0.02)
    last = r.history[-1]
    assert abs(last["proposed"] - r.cycle_cost_usd_per_mwh) < 0.05


def test_pricing_degradation_reduces_throughput():
    """And the revenue given up was being paid for with asset life."""
    p = prices()
    spec = derated_spec(SKU, state_of_health=0.88, round_trip_efficiency=0.872)
    free = arb.perfect_foresight(p, spec, soc0=0.5, terminal_soc=0.5, cycle_cost=0.0)
    priced = closed_loop_dispatch(
        p, SKU, MODEL, state_of_health=0.88, round_trip_efficiency=0.872, temperature_c=30.0
    )
    assert priced.throughput_mwh < float(np.sum(free.discharge_mw))
    assert priced.revenue_usd < float(free.revenue)


def test_charging_calendar_damage_suppresses_dispatch():
    """Calendar fade happens whether or not the asset cycles, so including
    it in a *marginal* cost under-dispatches. The difference is usually
    large enough to change the schedule."""
    p = prices()
    avoidable = closed_loop_dispatch(p, SKU, MODEL, temperature_c=35.0, use_avoidable_only=True)
    everything = closed_loop_dispatch(p, SKU, MODEL, temperature_c=35.0, use_avoidable_only=False)
    assert everything.cycle_cost_usd_per_mwh > avoidable.cycle_cost_usd_per_mwh
    assert everything.throughput_mwh <= avoidable.throughput_mwh


def test_an_aged_asset_is_dispatched_within_its_real_capacity():
    p = prices()
    aged = closed_loop_dispatch(p, SKU, MODEL, state_of_health=0.80)
    healthy = closed_loop_dispatch(p, SKU, MODEL, state_of_health=1.0)
    assert aged.throughput_mwh < healthy.throughput_mwh


def test_a_degenerate_price_series_is_rejected():
    with pytest.raises(ValueError, match="at least two price periods"):
        closed_loop_dispatch(np.array([40.0]), SKU, MODEL)
