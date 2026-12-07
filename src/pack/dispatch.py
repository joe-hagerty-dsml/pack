r"""Closing the loop between asset health and how the asset is dispatched.

A dispatch optimizer and a monitoring platform usually run in different
systems, with different owners, and never speak. The optimizer assumes a
nameplate battery and a flat degradation charge; the monitoring platform
measures a battery that is three years old, down 7% on capacity, hotter at
one end than the other, and ageing at a rate that depends on exactly the
decisions the optimizer is making. Each is solving its half correctly and
the pair is wrong.

This module is the coupling, in three pieces.

**A degradation cost that is not a constant.**
:func:`marginal_degradation_cost` derives the dollar cost of a megawatt-hour
of throughput from the physics in :mod:`pack.physics.degradation` - at the
temperature, state of charge, depth and rate the cycle will actually run at.
That is the number :func:`arb.dispatch.dispatch` wants for ``cycle_cost``,
and today it is almost always a single figure someone picked. The dependence
is strong enough to change decisions: the same cycle costs roughly twice as
much in August as in February on an air-cooled site, which is precisely when
the price spreads that tempt it are widest.

**A battery spec that reflects the asset, not the datasheet.**
:func:`derated_spec` turns measured state of health, measured round-trip
efficiency and the observed usable state-of-charge window into an
``arb.BatterySpec``. Optimizing a three-year-old asset against its nameplate
over-commits it, and the resulting schedule is infeasible in exactly the
hours it matters.

**A loop.** :func:`closed_loop_dispatch` alternates: price the degradation
from current conditions, optimize against it, simulate the physics of the
resulting schedule, re-price. It converges quickly and the fixed point is
the self-consistent answer - the schedule whose assumed degradation cost
equals the degradation it actually causes.

.. note::
   ``arb`` is an optional dependency. Everything here that does not need the
   optimizer works without it; the functions that do raise a clear
   ImportError naming the extra.

References
----------
Xu, B., Oudalov, A., Ulbig, A., Andersson, G., & Kirschen, D. S. (2018).
Modeling of lithium-ion battery degradation for cell life assessment. *IEEE
Transactions on Smart Grid*, 9(2), 1131-1140.

Shi, Y., Xu, B., Wang, D., & Zhang, B. (2018). Using battery storage for peak
shaving and frequency regulation: Joint optimization for superlinear gains.
*IEEE Transactions on Power Systems*, 33(3), 2882-2894.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pack.physics.degradation import DegradationModel
from pack.sku import BatterySKU

__all__ = [
    "DegradationPricing",
    "marginal_degradation_cost",
    "derated_spec",
    "closed_loop_dispatch",
    "LoopResult",
]


def _require_arb():
    try:
        import arb
    except ImportError as exc:  # pragma: no cover - exercised by the extras test
        raise ImportError(
            "dispatch coupling needs the optimizer: pip install 'pack[dispatch]' "
            "(which installs arb). The physics in pack.physics works without it."
        ) from exc
    return arb


@dataclass(frozen=True)
class DegradationPricing:
    """What a megawatt-hour of throughput costs, and what drove the number."""

    usd_per_mwh: float
    """Marginal cost of a megawatt-hour of throughput.

    Already net of calendar fade, and that is worth being precise about
    because it is easy to discount twice. The number is
    :math:`\\partial Q_{\\text{total}} / \\partial A_h`, and since
    :math:`Q_{\\text{total}} = \\sqrt{Q_{\\text{cal}}^2 + Q_{\\text{cyc}}^2}`
    the derivative carries a factor :math:`Q_{\\text{cyc}}/Q_{\\text{total}}`
    - calendar damage does not move with throughput, so it drops out of the
    derivative on its own. This is the economically correct ``cycle_cost``
    for :func:`arb.dispatch.dispatch`.
    """
    calendar_share: float
    """Fraction of the accumulated *damage* that is calendar rather than cycle.

    A diagnostic, not a discount. Calendar damage accrues whether or not the
    battery cycles, so it is already absent from :attr:`usd_per_mwh`;
    multiplying by ``1 - calendar_share`` on top of that removes it a second
    time and under-prices throughput by a factor of
    :math:`Q_{\\text{cyc}}^2/Q_{\\text{total}}^2`. What the share is good for
    is reading how much of the asset's life is being consumed by ageing that
    no dispatch decision can influence.
    """
    temperature_c: float
    soc_mean: float
    depth_of_discharge: float
    c_rate: float
    replacement_cost_usd_per_mwh: float
    fully_allocated_usd_per_mwh: float = float("nan")
    """Replacement cost spread over the horizon's throughput, calendar fade
    included.

    An *average* cost rather than a marginal one: total life consumed divided
    by total energy moved. This is the common industry construction - amortize
    the pack over its warranted throughput - and it is the figure
    ``use_avoidable_only=False`` selects in
    :func:`closed_loop_dispatch`. Because square-root fade is concave in
    throughput it is always at least twice the marginal cost, so charging it
    against a marginal decision systematically under-dispatches the asset.
    """

    @property
    def avoidable_usd_per_mwh(self) -> float:
        """The part a dispatch decision can actually avoid.

        Identical to :attr:`usd_per_mwh`, which is already a marginal
        derivative and therefore already excludes calendar fade. Kept as a
        name because "avoidable" is what the number means, and because the
        distinction that matters is against
        :attr:`fully_allocated_usd_per_mwh`, not against the total damage.
        """
        return self.usd_per_mwh

    def summary(self) -> str:
        return (
            f"{self.usd_per_mwh:.2f} USD/MWh marginal at {self.temperature_c:.0f} C, "
            f"{100 * self.soc_mean:.0f}% SOC, {100 * self.depth_of_discharge:.0f}% depth, "
            f"{self.c_rate:.2f} C; {100 * self.calendar_share:.0f}% of the damage is calendar "
            f"and therefore unavoidable, already excluded here. Fully allocated "
            f"{self.fully_allocated_usd_per_mwh:.2f}."
        )


def marginal_degradation_cost(
    model: DegradationModel,
    sku: BatterySKU,
    *,
    replacement_cost_usd_per_kwh: float = 180.0,
    temperature_c: float = 25.0,
    soc_mean: float = 0.5,
    depth_of_discharge: float = 0.8,
    c_rate: float | None = None,
    cycles_per_day: float = 1.0,
    horizon_years: float = 10.0,
    end_of_life: float = 0.70,
) -> DegradationPricing:
    r"""Price a megawatt-hour of throughput from the physics.

    The calculation, which is a numerical derivative rather than a formula
    because the fade model is not invertible in closed form:

    1. Project capacity over ``horizon_years`` at the stated conditions.
    2. Perturb the daily throughput slightly and re-project.
    3. The change in life consumed, divided by the change in throughput,
       times the replacement cost, is the marginal cost per megawatt-hour.

    Doing it numerically matters because the square-root fade law makes the
    marginal cost **decline with age** - the first cycle on a new asset
    consumes more life than the ten-thousandth. A constant ``cycle_cost``
    cannot represent that, and the usual practice of calibrating one to a
    warranty endpoint systematically over-charges early years and
    under-charges late ones.

    Parameters
    ----------
    replacement_cost_usd_per_kwh:
        Installed cost of replacement energy. The single most consequential
        input and the one with the widest uncertainty - it has moved by more
        than a factor of two in five years, so treat any resulting dispatch
        recommendation as conditional on it.
    end_of_life:
        Capacity fraction defining a consumed asset. 0.70 is a common
        contractual threshold; 0.80 is a common operational one, and which
        you choose moves the cost by around 40%.

    Because the derivative is taken through
    :math:`Q = \sqrt{Q_{\text{cal}}^2 + Q_{\text{cyc}}^2}`, calendar fade
    falls out of it without having to be subtracted: it does not vary with
    throughput, so it contributes nothing to
    :math:`\partial Q/\partial A_h` beyond the
    :math:`Q_{\text{cyc}}/Q` factor it already imposes. Discounting the
    result by the calendar share *again* is the easy mistake here, and it
    under-prices throughput several-fold.

    Returns
    -------
    DegradationPricing
        The marginal cost, the fully-allocated average cost beside it, and
        the damage split as a diagnostic.
    """
    if replacement_cost_usd_per_kwh <= 0:
        raise ValueError("replacement_cost_usd_per_kwh must be positive")
    if not 0.0 < end_of_life < 1.0:
        raise ValueError("end_of_life must be a capacity fraction in (0, 1)")
    if c_rate is None:
        c_rate = sku.c_rate

    days = np.linspace(1.0, horizon_years * 365.25, 400)
    capacity_ah = sku.cell.capacity_ah

    def life_consumed(cycles: float) -> float:
        projection = model.project(
            days,
            temperature_c=temperature_c,
            soc_mean=soc_mean,
            cycles_per_day=cycles,
            depth_of_discharge=depth_of_discharge,
            c_rate=c_rate,
            capacity_ah=capacity_ah,
        )
        fade = 1.0 - float(projection.capacity_fraction[-1])
        return fade / (1.0 - end_of_life)

    bump = 0.02 * cycles_per_day
    base = life_consumed(cycles_per_day)
    perturbed = life_consumed(cycles_per_day + bump)

    # Throughput added by the perturbation, over the horizon, in MWh.
    energy_per_cycle_mwh = depth_of_discharge * sku.rated_energy_mwh
    extra_mwh = bump * energy_per_cycle_mwh * horizon_years * 365.25
    if extra_mwh <= 0:  # pragma: no cover - guarded by positive inputs
        raise ValueError("degenerate perturbation")

    replacement_total = replacement_cost_usd_per_kwh * 1e3 * sku.rated_energy_mwh
    usd_per_mwh = (perturbed - base) * replacement_total / extra_mwh

    projection = model.project(
        days,
        temperature_c=temperature_c,
        soc_mean=soc_mean,
        cycles_per_day=cycles_per_day,
        depth_of_discharge=depth_of_discharge,
        c_rate=c_rate,
        capacity_ah=capacity_ah,
    )
    cal = float(projection.calendar_fade[-1])
    cyc = float(projection.cycle_fade[-1])
    share = cal**2 / (cal**2 + cyc**2) if (cal or cyc) else 0.0

    # The average-cost counterpart: all the life consumed over the horizon,
    # calendar included, spread over all the energy moved.
    total_mwh = cycles_per_day * energy_per_cycle_mwh * horizon_years * 365.25
    fully_allocated = base * replacement_total / total_mwh if total_mwh > 0 else float("nan")

    return DegradationPricing(
        usd_per_mwh=float(usd_per_mwh),
        calendar_share=float(share),
        temperature_c=temperature_c,
        soc_mean=soc_mean,
        depth_of_discharge=depth_of_discharge,
        c_rate=float(c_rate),
        replacement_cost_usd_per_mwh=replacement_cost_usd_per_kwh * 1e3,
        fully_allocated_usd_per_mwh=float(fully_allocated),
    )


def derated_spec(
    sku: BatterySKU,
    *,
    state_of_health: float = 1.0,
    round_trip_efficiency: float | None = None,
    soc_min: float = 0.05,
    soc_max: float = 0.95,
):
    """Build an ``arb.BatterySpec`` describing the asset as it is now.

    Three corrections, each of which an optimizer run against the nameplate
    gets wrong in the expensive direction:

    **Capacity.** Scaled by measured state of health. Committing a
    three-year-old asset to its nameplate energy produces a schedule that is
    infeasible in the evening peak, which is the hour it was committed for.

    **Efficiency.** ``arb`` takes one-way efficiencies, so a measured
    AC-to-AC round trip is split symmetrically as its square root. That is
    an approximation - charging is consistently the worse direction - but it
    preserves the round trip, which is the quantity the revenue depends on.

    **The usable window.** The state-of-charge limits the BMS actually
    enforces, which are narrower than the datasheet and narrow further as
    the pack ages and the weakest cell reaches its limit sooner.
    """
    arb = _require_arb()
    if not 0.0 < state_of_health <= 1.2:
        raise ValueError("state_of_health must be a fraction of beginning-of-life capacity")
    if not 0.0 <= soc_min < soc_max <= 1.0:
        raise ValueError("require 0 <= soc_min < soc_max <= 1")

    rte = (
        round_trip_efficiency
        if round_trip_efficiency is not None
        else (sku.pcs_efficiency_nominal**2 * 0.92)
    )
    if not 0.0 < rte <= 1.0:
        raise ValueError("round_trip_efficiency must lie in (0, 1]")
    one_way = float(np.sqrt(rte))

    return arb.BatterySpec(
        power_mw=sku.rated_power_mw,
        energy_mwh=sku.rated_energy_mwh * state_of_health,
        eta_charge=one_way,
        eta_discharge=one_way,
        soc_min=soc_min,
        soc_max=soc_max,
    )


def _representative_depth(soc_series: np.ndarray) -> float:
    """Energy-weighted mean cycle depth of a state-of-charge path.

    The fade model takes one representative depth, and the obvious candidate
    - the peak-to-trough range of the whole path - is only right when the
    window holds exactly one cycle. Over a week of two-cycle days it reports
    the single widest excursion and charges every cycle at that depth, which
    on a square-root-in-depth law overstates the cost.

    Rainflow counting gives the actual depth distribution instead, and the
    cycles are weighted by the energy each moves - :math:`\\sum c d^2 /
    \\sum c d` - because energy moved is what ``cycle_fade`` multiplies
    against.
    """
    if soc_series.size < 2:
        return 0.8
    try:
        from arb.degradation import rainflow_cycles
    except ImportError:  # pragma: no cover - arb is present wherever this runs
        return float(np.ptp(soc_series))

    cycles = rainflow_cycles(soc_series)
    energy = sum(c.count * c.depth for c in cycles)
    if energy <= 0:
        return float(np.ptp(soc_series))
    return sum(c.count * c.depth**2 for c in cycles) / energy


@dataclass(frozen=True)
class LoopResult:
    """The fixed point, and the path taken to it."""

    cycle_cost_usd_per_mwh: float
    revenue_usd: float
    throughput_mwh: float
    iterations: int
    converged: bool
    history: list[dict[str, float]]

    def summary(self) -> str:
        status = "converged" if self.converged else "did NOT converge"
        return (
            f"{status} in {self.iterations} iterations: cycle cost "
            f"{self.cycle_cost_usd_per_mwh:.2f} USD/MWh, revenue "
            f"{self.revenue_usd:,.0f} USD on {self.throughput_mwh:,.1f} MWh discharged"
        )


def closed_loop_dispatch(
    prices_usd_per_mwh: np.ndarray,
    sku: BatterySKU,
    model: DegradationModel,
    *,
    state_of_health: float = 1.0,
    round_trip_efficiency: float | None = None,
    temperature_c: float = 25.0,
    replacement_cost_usd_per_kwh: float = 180.0,
    use_avoidable_only: bool = True,
    max_iterations: int = 12,
    tolerance: float = 0.05,
):
    r"""Dispatch and degradation cost, solved together.

    The circularity this resolves: the right degradation charge depends on
    how deeply and how often the battery will cycle, and how deeply and how
    often it cycles depends on the degradation charge. Picking a charge up
    front and optimizing once answers a question nobody asked.

    The iteration prices degradation from the *realized* depth and cycle
    count of the previous schedule, re-optimizes, and repeats until the cost
    stops moving. It converges in a handful of iterations because the map is
    a contraction over any sensible range - a higher charge means shallower
    cycling, which means a lower charge.

    Parameters
    ----------
    use_avoidable_only:
        Charge the marginal cost of throughput, which excludes calendar fade
        because calendar ageing happens whether or not the asset cycles.
        Setting this ``False`` charges
        :attr:`DegradationPricing.fully_allocated_usd_per_mwh` instead - the
        replacement cost amortized over the horizon's throughput, calendar
        fade included - which reproduces the common industry practice.
        Concave fade makes the allocated figure at least twice the marginal
        one, so the choice is usually large enough to change the schedule.

    Returns
    -------
    LoopResult
    """
    arb = _require_arb()
    prices = np.asarray(prices_usd_per_mwh, dtype=float).ravel()
    if prices.size < 2:
        raise ValueError("need at least two price periods")

    spec = derated_spec(
        sku, state_of_health=state_of_health, round_trip_efficiency=round_trip_efficiency
    )
    cycle_cost = 0.0
    history: list[dict[str, float]] = []
    converged = False
    result = None

    for iteration in range(1, max_iterations + 1):
        result = arb.perfect_foresight(
            prices, spec, soc0=0.5, terminal_soc=0.5, cycle_cost=cycle_cost
        )
        discharged = float(np.sum(result.discharge_mw))
        efc = discharged / spec.energy_mwh if spec.energy_mwh > 0 else 0.0
        hours = prices.size
        cycles_per_day = efc / max(hours / 24.0, 1e-9)

        soc_series = result.soc_mwh / spec.energy_mwh
        depth = float(np.clip(_representative_depth(soc_series), 0.05, 1.0))

        pricing = marginal_degradation_cost(
            model,
            sku,
            replacement_cost_usd_per_kwh=replacement_cost_usd_per_kwh,
            temperature_c=temperature_c,
            soc_mean=float(np.mean(soc_series)) if soc_series.size else 0.5,
            depth_of_discharge=depth,
            cycles_per_day=max(cycles_per_day, 1e-3),
        )
        proposed = (
            pricing.avoidable_usd_per_mwh
            if use_avoidable_only
            else pricing.fully_allocated_usd_per_mwh
        )
        history.append(
            {
                "iteration": float(iteration),
                "cycle_cost": cycle_cost,
                "proposed": proposed,
                "revenue": float(result.revenue),
                "throughput_mwh": discharged,
                "depth": depth,
            }
        )
        if abs(proposed - cycle_cost) < tolerance:
            cycle_cost = proposed
            converged = True
            break
        # Damped update: the map is a contraction but the first step from
        # zero is large, and damping avoids an oscillation that would
        # otherwise take several extra iterations to settle.
        cycle_cost = 0.5 * cycle_cost + 0.5 * proposed

    final = arb.perfect_foresight(prices, spec, soc0=0.5, terminal_soc=0.5, cycle_cost=cycle_cost)
    return LoopResult(
        cycle_cost_usd_per_mwh=float(cycle_cost),
        revenue_usd=float(final.revenue),
        throughput_mwh=float(np.sum(final.discharge_mw)),
        iterations=len(history),
        converged=converged,
        history=history,
    )
