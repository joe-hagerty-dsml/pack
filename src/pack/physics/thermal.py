r"""Heat generation and transport, because temperature drives everything else.

Two reasons a monitoring platform needs a thermal model rather than just a
temperature reading.

**Degradation is exponential in temperature.** Calendar fade roughly doubles
for every 10 K, so a rack running 8 K hotter than its neighbours is ageing at
nearly twice the rate, and the difference between a well-mixed and a poorly
mixed enclosure shows up as a 2:1 spread in end-of-warranty capacity. The
temperature *field*, not the mean, is the quantity that matters.

**A measured temperature is a lagging, smoothed, sparsely sampled view of
it.** Cells have thermal time constants of minutes; sensors are on module
cases, not inside cells; and there is typically one sensor per eight to
sixteen cells. The hottest cell is never the one being measured. A model that
turns current and ambient into an expected temperature lets the *residual* -
measured minus expected - become the diagnostic, and the residual is where
coolant maldistribution, a failing fan and a blocked filter actually live.

Heat generation follows Bernardi et al. (1985):

.. math::

    \dot q = \underbrace{I\,(U - v)}_{\text{irreversible}}
           \;-\; \underbrace{I\,T\,\frac{\partial U}{\partial T}}_{\text{reversible}}

The irreversible term is the overpotential times the current, always
positive, and equals :math:`I^2 R` when the overpotential is purely ohmic.
The reversible term is entropic, **changes sign with current direction**, and
is the reason a cell can cool slightly while charging at low rate. Models
that keep only :math:`I^2 R` are wrong by 10-30% at low C-rate, in a
direction that depends on whether the battery is charging - so the error does
not average out over a cycle, it biases the charge and discharge halves in
opposite directions.

References
----------
Bernardi, D., Pawlikowski, E., & Newman, J. (1985). A general energy balance
for battery systems. *Journal of the Electrochemical Society*, 132(1), 5-12.

Pesaran, A. A. (2002). Battery thermal models for hybrid vehicle simulations.
*Journal of Power Sources*, 110(2), 377-382.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["bernardi_heat", "LumpedThermal", "ThermalResult", "coolant_effectiveness"]


def bernardi_heat(
    current_a: np.ndarray | float,
    overpotential_v: np.ndarray | float,
    temperature_c: np.ndarray | float,
    entropic_coeff_v_per_k: np.ndarray | float,
) -> dict[str, np.ndarray]:
    r"""Heat generation rate per cell, split into its two mechanisms.

    Parameters
    ----------
    current_a:
        Cell current, positive on discharge.
    overpotential_v:
        :math:`U - v`, the magnitude by which terminal voltage departs from
        open-circuit. Signed the same way as the current, so the product is
        always positive.
    temperature_c:
        Cell temperature. Appears linearly in the reversible term, in
        kelvin - a 20 K error there is a 7% error in that term.
    entropic_coeff_v_per_k:
        :math:`\partial U/\partial T`, from :meth:`pack.physics.ocv.OCVCurve.dudt`.

    Returns
    -------
    dict
        ``irreversible_w``, ``reversible_w`` and their sum ``total_w``.

    Notes
    -----
    The reversible term is signed. On discharge with the usual negative
    entropic coefficient it is positive (heating); on charge it is negative
    (cooling), which is why a pack can come off a slow charge cooler than it
    went on.

    Its magnitude relative to the irreversible term scales as :math:`1/I`,
    because the irreversible term grows as :math:`I^2` and the reversible
    one only as :math:`I`. On the catalog LFP cell at 0.2 C the reversible
    term is about **2.5 times** the irreversible one; at 1 C it is around
    60% of it. A model keeping only :math:`I^2R` is therefore not slightly
    wrong at low rate - it has the dominant term missing, with a sign that
    flips between charge and discharge, so the error does not average out
    over a cycle.
    """
    i = np.asarray(current_a, dtype=float)
    eta = np.asarray(overpotential_v, dtype=float)
    t_k = np.asarray(temperature_c, dtype=float) + 273.15
    dudt = np.asarray(entropic_coeff_v_per_k, dtype=float)

    irreversible = np.abs(i * eta)
    # Minus the product, with current positive on discharge. The entropic
    # coefficient is negative over most of the range for both chemistries,
    # so this is positive (heating) on discharge and negative (cooling) on
    # charge - which is the observed behavior and the opposite of what the
    # unsigned form gives.
    reversible = -i * t_k * dudt
    return {
        "irreversible_w": irreversible,
        "reversible_w": reversible,
        "total_w": irreversible + reversible,
    }


@dataclass(frozen=True)
class ThermalResult:
    """Temperature trajectory and the heat that produced it."""

    temperature_c: np.ndarray
    heat_w: np.ndarray
    rejected_w: np.ndarray

    @property
    def peak_c(self) -> float:
        return float(np.max(self.temperature_c))

    @property
    def rise_k(self) -> float:
        """Peak above the starting temperature."""
        return float(np.max(self.temperature_c) - self.temperature_c[0])


@dataclass
class LumpedThermal:
    r"""Single-node thermal model of a cell or module.

    .. math:: C\,\frac{\mathrm{d}T}{\mathrm{d}t} = \dot q - UA\,(T - T_\infty)

    One node is a deliberate choice. A cell has an internal gradient of a few
    kelvin at grid C-rates, and resolving it needs a geometry the monitoring
    system does not have. What a single node *does* give, accurately, is the
    time constant - and the time constant is what makes the residual
    diagnostic work, because a cooling fault changes :math:`UA` and therefore
    shows up as a change in how fast the pack responds, well before it shows
    up as a change in steady-state temperature.

    Parameters
    ----------
    thermal_capacitance_j_per_k:
        :math:`C`. From :attr:`pack.sku.CellSpec.thermal_capacitance_j_per_k`.
    conductance_w_per_k:
        :math:`UA` to the coolant or ambient. The parameter a cooling fault
        moves, and the one :func:`coolant_effectiveness` estimates from data.
    """

    thermal_capacitance_j_per_k: float
    conductance_w_per_k: float

    def __post_init__(self) -> None:
        if self.thermal_capacitance_j_per_k <= 0:
            raise ValueError("thermal_capacitance_j_per_k must be positive")
        if self.conductance_w_per_k <= 0:
            raise ValueError("conductance_w_per_k must be positive")

    @property
    def time_constant_s(self) -> float:
        return self.thermal_capacitance_j_per_k / self.conductance_w_per_k

    def step_rise_k(self, heat_w: float) -> float:
        """Steady-state rise above ambient for a constant heat input."""
        return heat_w / self.conductance_w_per_k

    def simulate(
        self,
        heat_w: np.ndarray,
        dt_s: float,
        ambient_c: np.ndarray | float,
        initial_c: float | None = None,
    ) -> ThermalResult:
        """Integrate the node forward.

        Uses the exact zero-order-hold solution per step, so the result is
        independent of ``dt_s``. With time constants of minutes and archives
        at one second this hardly matters for stability, but it does mean a
        model fitted on one-second data can be run on fifteen-minute data
        without re-tuning.
        """
        q = np.asarray(heat_w, dtype=float).ravel()
        n = q.size
        if n == 0:
            raise ValueError("heat_w must be non-empty")
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        amb = np.broadcast_to(np.asarray(ambient_c, dtype=float), (n,)).astype(float)

        t = np.empty(n)
        rejected = np.empty(n)
        state = float(amb[0] if initial_c is None else initial_c)
        decay = np.exp(-dt_s / self.time_constant_s)

        for k in range(n):
            equilibrium = amb[k] + q[k] / self.conductance_w_per_k
            state = equilibrium + (state - equilibrium) * decay
            t[k] = state
            rejected[k] = self.conductance_w_per_k * (state - amb[k])

        return ThermalResult(temperature_c=t, heat_w=q, rejected_w=rejected)


def coolant_effectiveness(
    temperature_c: np.ndarray,
    heat_w: np.ndarray,
    ambient_c: np.ndarray,
    *,
    min_heat_w: float = 1.0,
) -> dict[str, float]:
    r"""Estimate :math:`UA` from operating data, and say how well it fitted.

    At quasi-steady state the node satisfies
    :math:`\dot q = UA\,(T - T_\infty)`, so a regression of heat against
    temperature rise through the origin recovers the conductance. Tracked
    over months, this is a direct measurement of cooling-system health: a
    fouled heat exchanger, a failing pump or a blocked filter all reduce
    :math:`UA`, and all do so long before the pack gets hot enough to alarm,
    because the control system compensates by working the chiller harder.

    Returns the conductance, the implied steady-state rise at 1 kW, and the
    coefficient of determination.

    A poor fit is itself informative and should not be papered over: it means
    the pack was not near steady state over the window, or that ambient was
    moving faster than the thermal time constant, or that the heat estimate
    is wrong. Check ``r_squared`` before trending ``conductance_w_per_k``.
    """
    q = np.asarray(heat_w, dtype=float).ravel()
    t = np.asarray(temperature_c, dtype=float).ravel()
    amb = np.asarray(ambient_c, dtype=float).ravel()
    if not (q.size == t.size == amb.size):
        raise ValueError("heat, temperature and ambient must be the same length")

    rise = t - amb
    keep = (q > min_heat_w) & np.isfinite(rise) & (rise > 0)
    if keep.sum() < 10:
        raise ValueError(
            f"only {int(keep.sum())} samples have positive heat and positive temperature "
            "rise; a conductance cannot be estimated from this window"
        )

    x, y = rise[keep], q[keep]
    ua = float(x @ y / (x @ x))
    predicted = ua * x
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "conductance_w_per_k": ua,
        "rise_at_1kw_k": 1000.0 / ua if ua > 0 else float("inf"),
        "r_squared": r2,
        "n_samples": float(keep.sum()),
    }
