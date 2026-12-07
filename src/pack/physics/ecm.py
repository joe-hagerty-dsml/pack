r"""Equivalent circuit model: the gap between open-circuit and terminal voltage.

A cell under load does not sit at its open-circuit voltage. The difference is
the overpotential, and for monitoring purposes it decomposes into three
timescales that correspond to three physical processes:

===============  ==================  =========================================
instantaneous    :math:`I R_0`       ohmic: electrolyte, current collectors,
                                     tabs, welds, busbars
seconds          :math:`R_1 C_1`     charge transfer at the electrode surface
minutes          :math:`R_2 C_2`     solid-phase diffusion through the
                                     particles
===============  ==================  =========================================

so the terminal voltage of the first-order (Thevenin) model is

.. math::

    v(t) = U(z) + I R_0 + v_1(t), \qquad
    \dot v_1 = -\frac{v_1}{R_1 C_1} + \frac{I}{C_1}

with the sign convention that **current is positive on discharge**, matching
SCADA practice, so the overpotential subtracts from open-circuit voltage on
discharge and adds on charge.

**Why this is the right model for monitoring**, rather than something
richer: the quantity a predictive-maintenance platform actually needs is the
*growth* of :math:`R_0` over months, because ohmic resistance rise is the
most reliable early indicator of contact degradation, weld fatigue and
electrolyte depletion. A single-state Thevenin model identifies :math:`R_0`
robustly from ordinary dispatch data. A Doyle-Fuller-Newman model identifies
it beautifully from laboratory data and cannot be fitted to a SCADA archive
at all.

**What a one-second archive can and cannot see.** This matters more than any
modelling choice. The ohmic step settles in microseconds, so at a one-second
cadence it is already complete at the first post-step sample - but so is a
large part of the charge-transfer response, whose time constant is often
under a second. An :math:`R_0` identified from one-second data is therefore
*not* the ohmic resistance; it is the ohmic resistance plus however much of
:math:`R_1` has developed within one sample. :func:`identify_from_pulse`
returns both the raw estimate and the sampling-limited bound, and the
documentation says which is which, because the difference is routinely 20%
and is routinely reported as degradation.

References
----------
Plett, G. L. (2015). *Battery Management Systems, Volume I: Battery
Modeling*. Artech House, Chapter 2.

Hu, X., Li, S., & Peng, H. (2012). A comparative study of equivalent circuit
models for Li-ion batteries. *Journal of Power Sources*, 198, 359-367.

Idaho National Laboratory (2010). *Battery Test Manual for Plug-In Hybrid
Electric Vehicles*, INL/EXT-07-12536 - the HPPC pulse procedure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pack.physics.ocv import OCVCurve

__all__ = ["ECMParameters", "TheveninECM", "identify_from_pulse", "PulseIdentification"]

GAS_CONSTANT = 8.314462618
"""J/(mol K)."""

FASTEST_PLAUSIBLE_TAU_S = 0.3
"""Shortest charge-transfer time constant worth expecting in a large cell.

Used only to decide whether a *flat* relaxation tail is evidence or an
artifact. In large-format lithium cells the charge-transfer time constant runs
from a few hundred milliseconds upward. Sampled well below that, a flat tail
really does mean there is no RC branch to resolve. Sampled above it, a flat
tail means only that the response finished before the next sample arrived -
which is the sampling-limited case, not the pure-ohmic one.
"""


@dataclass(frozen=True)
class ECMParameters:
    """Circuit parameters, with the dependences that actually matter.

    Resistance is not a constant. It roughly doubles between 25 C and 0 C and
    rises again at low state of charge, so a monitoring system that compares
    a January resistance against a July baseline will find degradation that
    is not there. Both dependences are modelled here so that
    :meth:`resistance` can normalize a measurement to reference conditions
    before it is trended.

    Parameters
    ----------
    r0_ohm:
        Ohmic resistance at the reference temperature and 50% state of
        charge.
    r1_ohm, c1_farad:
        First RC pair: charge transfer.
    r2_ohm, c2_farad:
        Optional second RC pair: diffusion. ``None`` gives the first-order
        model.
    activation_energy_j_per_mol:
        Arrhenius activation energy for the resistance temperature
        dependence. 20 kJ/mol is representative for a lithium-ion cell over
        the range a grid battery sees; it rises steeply below 0 C as the
        electrolyte approaches its conductivity knee, which this single-term
        form does not capture and which is noted rather than hidden.
    soc_dependence:
        Multiplicative factor on resistance at the extremes of state of
        charge. ``1.0`` means flat; the default raises resistance toward both
        ends, which is the observed behavior.
    """

    r0_ohm: float
    r1_ohm: float
    c1_farad: float
    r2_ohm: float | None = None
    c2_farad: float | None = None
    reference_temperature_c: float = 25.0
    activation_energy_j_per_mol: float = 20_000.0
    soc_dependence: float = 1.6

    def __post_init__(self) -> None:
        if self.r0_ohm <= 0 or self.r1_ohm <= 0 or self.c1_farad <= 0:
            raise ValueError("r0, r1 and c1 must be positive")
        if (self.r2_ohm is None) != (self.c2_farad is None):
            raise ValueError("r2_ohm and c2_farad must be given together or not at all")
        if self.r2_ohm is not None and (self.r2_ohm <= 0 or self.c2_farad <= 0):
            raise ValueError("r2 and c2 must be positive when present")
        if self.soc_dependence < 1.0:
            raise ValueError("soc_dependence is a multiplier at the extremes and must be >= 1")

    @property
    def order(self) -> int:
        """Number of RC pairs."""
        return 1 if self.r2_ohm is None else 2

    @property
    def tau1_s(self) -> float:
        return self.r1_ohm * self.c1_farad

    @property
    def tau2_s(self) -> float | None:
        return None if self.r2_ohm is None else self.r2_ohm * self.c2_farad

    def _arrhenius(self, temperature_c: np.ndarray | float) -> np.ndarray:
        t_k = np.asarray(temperature_c, dtype=float) + 273.15
        t_ref = self.reference_temperature_c + 273.15
        return np.exp(self.activation_energy_j_per_mol / GAS_CONSTANT * (1.0 / t_k - 1.0 / t_ref))

    def _soc_factor(self, soc: np.ndarray | float) -> np.ndarray:
        z = np.clip(np.asarray(soc, dtype=float), 0.0, 1.0)
        # Symmetric U in z, equal to 1 at the midpoint and soc_dependence at
        # the rails. A parabola is crude and adequate: the real shape is
        # chemistry-specific and the correction only needs to be approximately
        # right to stop a seasonal or depth-of-discharge artifact being read
        # as degradation.
        return 1.0 + (self.soc_dependence - 1.0) * (2.0 * z - 1.0) ** 2

    def resistance(
        self,
        temperature_c: np.ndarray | float = 25.0,
        soc: np.ndarray | float = 0.5,
        which: str = "r0",
    ) -> np.ndarray:
        """Resistance corrected to the given temperature and state of charge.

        >>> p = ECMParameters(r0_ohm=0.3e-3, r1_ohm=0.2e-3, c1_farad=3000.0)
        >>> round(float(p.resistance(temperature_c=25.0, soc=0.5)) * 1e3, 4)
        0.3
        """
        base = {"r0": self.r0_ohm, "r1": self.r1_ohm, "r2": self.r2_ohm}[which]
        if base is None:
            raise ValueError(f"this model has no {which}")
        return base * self._arrhenius(temperature_c) * self._soc_factor(soc)

    def normalize_to_reference(
        self, measured_ohm: float, temperature_c: float, soc: float, which: str = "r0"
    ) -> float:
        """Undo the temperature and state-of-charge dependence of a measurement.

        The operation that makes resistance trendable. A measurement taken at
        5 C and 20% state of charge is not comparable with one taken at 30 C
        and 60%; this maps both onto the reference condition so the remaining
        change is degradation rather than weather.
        """
        factor = float(self._arrhenius(temperature_c) * self._soc_factor(soc))
        if factor <= 0:  # pragma: no cover - guarded by construction
            raise ValueError("non-positive correction factor")
        return measured_ohm / factor


@dataclass
class TheveninECM:
    """First- or second-order Thevenin model over an OCV curve.

    Sign convention throughout: **current positive on discharge**, matching
    the SCADA convention in :mod:`pack.telemetry`. Terminal voltage is
    therefore below open-circuit on discharge.
    """

    ocv: OCVCurve
    params: ECMParameters
    capacity_ah: float
    coulombic_efficiency: float = 0.995
    """Charge accepted over charge returned. Below one even for a healthy
    cell, and the shortfall is the charge consumed by side reactions - which
    is to say, by the degradation processes in
    :mod:`pack.physics.degradation`."""
    hysteresis_rate: float = 120.0
    """How fast the hysteresis state slews, per unit of state of charge
    moved.

    Hysteresis is a *state*, not a function of current direction, and the
    distinction is not academic. Modelling it as an instantaneous switch
    makes every current step carry a voltage jump equal to the full
    hysteresis width, which is indistinguishable from an ohmic drop in a
    single measurement - on LFP at 0.5 C that artifact is 18 mV against a
    35 mV ohmic drop, and it inflates every pulse-identified resistance by
    half.

    The one-state model (Plett 2015, section 3.9) evolves it instead:

    .. math:: \\frac{\\mathrm{d}h}{\\mathrm{d}z} = -\\gamma\\,
              \\operatorname{sign}(i)\\,\\bigl(h + \\operatorname{sign}(i)\\bigr)

    so the branch changes over a percent or two of throughput rather than
    instantly. ``hysteresis_rate`` is :math:`\\gamma`; 120 per unit means the
    state traverses most of the way in about 1% of capacity."""

    def __post_init__(self) -> None:
        if self.capacity_ah <= 0:
            raise ValueError("capacity_ah must be positive")
        if not 0.9 < self.coulombic_efficiency <= 1.0:
            raise ValueError("coulombic_efficiency must lie in (0.9, 1]")
        if self.hysteresis_rate < 0:
            raise ValueError("hysteresis_rate must be non-negative")

    # ------------------------------------------------------------------
    def simulate(
        self,
        current_a: np.ndarray,
        dt_s: float,
        soc0: float = 0.5,
        temperature_c: np.ndarray | float = 25.0,
    ) -> dict[str, np.ndarray]:
        """Integrate the model over a current profile.

        Returns terminal voltage, state of charge, the RC branch voltages and
        the instantaneous ohmic loss. The RC states are integrated with the
        exact zero-order-hold solution rather than forward Euler, so the
        result does not depend on the step size - which matters because
        ``dt_s`` is whatever the archive happened to use, and a one-second
        Euler step against a sub-second time constant is unstable.
        """
        i = np.asarray(current_a, dtype=float).ravel()
        n = i.size
        if n == 0:
            raise ValueError("current_a must be non-empty")
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        if not 0.0 <= soc0 <= 1.0:
            raise ValueError("soc0 must lie in [0, 1]")
        temp = np.broadcast_to(np.asarray(temperature_c, dtype=float), (n,)).astype(float)

        z = np.empty(n)
        v = np.empty(n)
        v1 = np.empty(n)
        v2 = np.empty(n) if self.params.order == 2 else np.zeros(n)
        ohmic_w = np.empty(n)
        hyst = np.empty(n)

        charge_capacity_as = self.capacity_ah * 3600.0
        state_z = float(soc0)
        state_v1 = 0.0
        state_v2 = 0.0
        state_h = 0.0  # hysteresis state in [-1, 1]; -1 is the discharge branch

        for k in range(n):
            r0 = float(self.params.resistance(temp[k], state_z, "r0"))
            r1 = float(self.params.resistance(temp[k], state_z, "r1"))
            tau1 = r1 * self.params.c1_farad
            # Exact ZOH update of the RC branch.
            decay1 = np.exp(-dt_s / tau1)
            state_v1 = state_v1 * decay1 + r1 * i[k] * (1.0 - decay1)

            if self.params.order == 2:
                r2 = float(self.params.resistance(temp[k], state_z, "r2"))
                tau2 = r2 * self.params.c2_farad
                decay2 = np.exp(-dt_s / tau2)
                state_v2 = state_v2 * decay2 + r2 * i[k] * (1.0 - decay2)

            # Hysteresis state: slews toward the branch the current is
            # driving, over charge rather than over time.
            dz = abs(i[k]) * dt_s / charge_capacity_as
            if dz > 0 and self.hysteresis_rate > 0:
                target = -1.0 if i[k] > 0 else 1.0
                decay_h = np.exp(-self.hysteresis_rate * dz)
                state_h = state_h * decay_h + target * (1.0 - decay_h)

            u = float(self.ocv(state_z)) + state_h * self.ocv.hysteresis_v
            v[k] = u - i[k] * r0 - state_v1 - state_v2
            z[k] = state_z
            v1[k] = state_v1
            v2[k] = state_v2
            hyst[k] = state_h
            ohmic_w[k] = i[k] ** 2 * r0

            # Coulomb count. Charging (negative current) is debited for
            # coulombic inefficiency; discharge is not.
            eta = 1.0 if i[k] > 0 else self.coulombic_efficiency
            state_z = float(np.clip(state_z - eta * i[k] * dt_s / charge_capacity_as, 0.0, 1.0))

        return {
            "voltage": v,
            "soc": z,
            "v_rc1": v1,
            "v_rc2": v2,
            "hysteresis": hyst,
            "ohmic_loss_w": ohmic_w,
            "overpotential": v1
            + v2
            + i * np.array([float(self.params.resistance(temp[k], z[k], "r0")) for k in range(n)]),
        }

    def dc_resistance(self, temperature_c: float = 25.0, soc: float = 0.5) -> float:
        """Total series resistance at steady state: :math:`R_0 + R_1 (+ R_2)`.

        What a long constant-current hold measures, and what a nameplate
        "DC internal resistance" figure usually means. Distinct from
        :math:`R_0`, and conflating the two is a common source of apparent
        step changes when a monitoring method is switched.
        """
        total = float(self.params.resistance(temperature_c, soc, "r0"))
        total += float(self.params.resistance(temperature_c, soc, "r1"))
        if self.params.order == 2:
            total += float(self.params.resistance(temperature_c, soc, "r2"))
        return total


@dataclass(frozen=True)
class PulseIdentification:
    """What a current step reveals, and how much of it to believe."""

    r0_ohm: float
    """Resistance inferred from the first post-step sample."""
    r1_ohm: float
    c1_farad: float
    tau1_s: float
    r0_is_sampling_limited: bool
    """True when the sampling interval is not short against the fitted time
    constant, meaning ``r0_ohm`` has absorbed part of the RC response and is
    an overestimate of the true ohmic term."""
    r0_upper_bound_ohm: float
    """``r0_ohm``, which is an upper bound on the true ohmic resistance
    whenever the estimate is sampling-limited."""
    sample_interval_s: float
    step_current_a: float
    residual_mv: float
    """RMS fit residual, in millivolts. Above a few millivolts means the
    single-RC form does not describe this pulse - usually because the step
    was not clean, or because a second, slower process is active."""
    r_total_ohm: float = float("nan")
    """``r0 + r1``: the sum, which is what a coarse archive can actually
    measure.

    This is the number to trend, and the reason is worth stating precisely.
    When the sampling interval exceeds the charge-transfer time constant,
    the first post-step sample already contains most of the RC response, so
    the *split* between ohmic and charge-transfer resistance is not
    identifiable - the two trade against each other and the estimator will
    happily report a 55% rise in :math:`R_0` that is entirely an artifact of
    cadence.

    Their sum is unaffected. On the validation case in the test suite, a
    one-second archive recovers ``r_total_ohm`` to within 0.5% of truth while
    ``r0_ohm`` is 55% high. Trend the sum; report the split only when
    :attr:`r0_is_sampling_limited` is false.
    """

    def summary(self) -> str:
        caveat = " (sampling-limited: trend r_total instead)" if self.r0_is_sampling_limited else ""
        return (
            f"R0 {1e3 * self.r0_ohm:.3f} mohm{caveat}; "
            f"R1 {1e3 * self.r1_ohm:.3f} mohm, tau {self.tau1_s:.2f} s; "
            f"R0+R1 {1e3 * self.r_total_ohm:.3f} mohm; "
            f"fit residual {self.residual_mv:.2f} mV on a {self.step_current_a:.0f} A step"
        )


def identify_from_pulse(
    time_s: np.ndarray,
    voltage_v: np.ndarray,
    current_a: np.ndarray,
    *,
    min_step_a: float = 1.0,
    ocv: OCVCurve | None = None,
    capacity_ah: float | None = None,
    soc0: float | None = None,
    hysteresis_rate: float = 120.0,
) -> PulseIdentification:
    r"""Identify :math:`R_0`, :math:`R_1` and :math:`C_1` from a current step.

    The classical pulse method, which is what makes resistance trackable from
    ordinary dispatch rather than from a dedicated test: find a step in
    current, take the instantaneous voltage jump as :math:`I R_0`, and fit
    the exponential relaxation that follows for :math:`R_1` and
    :math:`\tau_1`.

    Parameters
    ----------
    time_s, voltage_v, current_a:
        A window containing exactly one significant current step. Current
        positive on discharge.
    min_step_a:
        Smallest current change treated as a step. Too small and the voltage
        jump is dominated by measurement noise.
    ocv, capacity_ah, soc0, hysteresis_rate:
        Supply these to remove the open-circuit trajectory before fitting.
        **Do supply them.** During a constant-current hold the terminal
        voltage keeps falling as charge leaves the cell, and on a chemistry
        with hysteresis it also drifts as the hysteresis state slews. Neither
        is relaxation, and an exponential fitted to the sum reports a time
        constant several times too long and a charge-transfer resistance
        correspondingly too small. With the trajectory removed, what remains
        is the RC response alone.

        Without them the function still works and is still useful on short
        pulses - the ten-second HPPC pulse exists precisely to keep this
        drift small - but the fitted ``tau1`` should then be read as an
        upper bound.

    Returns
    -------
    PulseIdentification

    Notes
    -----
    **The honest part.** The voltage jump measured between the last
    pre-step sample and the first post-step sample contains the ohmic drop
    *and* whatever the charge-transfer branch managed in one sample interval.
    If :math:`\Delta t \ll \tau_1` the contamination is negligible; a one-
    second archive against a sub-second :math:`\tau_1` is not that case. The
    returned flag says which regime you are in, and the correct reading in
    the contaminated case is that :math:`R_0` is an **upper bound**.

    Reporting the contaminated estimate as ohmic resistance is the single
    most common way a monitoring platform manufactures degradation: the
    contamination grows as the cell cools and :math:`\tau_1` shortens, so the
    artifact has a seasonal shape that looks exactly like ageing.
    """
    t = np.asarray(time_s, dtype=float).ravel()
    v = np.asarray(voltage_v, dtype=float).ravel()
    i = np.asarray(current_a, dtype=float).ravel()
    if not (t.size == v.size == i.size):
        raise ValueError("time, voltage and current must be the same length")
    if t.size < 8:
        raise ValueError("need at least eight samples to identify a pulse")

    di = np.diff(i)
    k = int(np.argmax(np.abs(di)))
    step = float(di[k])
    if abs(step) < min_step_a:
        raise ValueError(
            f"largest current change is {abs(step):.3f} A, below min_step_a={min_step_a}; "
            "this window contains no identifiable step"
        )

    dt = float(np.median(np.diff(t)))
    dv = float(v[k + 1] - v[k])
    r0 = abs(dv / step)

    # Remove the open-circuit trajectory, if we were given enough to compute
    # it. What is left is the overpotential, which is what relaxes.
    v_work = v.copy()
    if ocv is not None and capacity_ah is not None:
        if capacity_ah <= 0:
            raise ValueError("capacity_ah must be positive")
        dt_grid = np.diff(t, prepend=t[0])
        charge_as = capacity_ah * 3600.0
        z = np.clip(
            (soc0 if soc0 is not None else 0.5) - np.cumsum(i * dt_grid) / charge_as, 0.0, 1.0
        )
        h = np.zeros(t.size)
        state = 0.0
        for n_ in range(t.size):
            dz = abs(i[n_]) * dt_grid[n_] / charge_as
            if dz > 0 and hysteresis_rate > 0:
                target = -1.0 if i[n_] > 0 else 1.0
                decay = np.exp(-hysteresis_rate * dz)
                state = state * decay + target * (1.0 - decay)
            h[n_] = state
        v_work = v - (ocv(z) + h * ocv.hysteresis_v)

    # Relaxation after the step: fit v(t) = v_inf - A exp(-(t - t0)/tau)
    tail_t = t[k + 1 :] - t[k + 1]
    tail_v = v_work[k + 1 :]
    if tail_t.size < 5:
        raise ValueError("not enough samples after the step to fit the relaxation")

    v_inf = float(np.mean(tail_v[-max(2, tail_t.size // 5) :]))
    amp = tail_v - v_inf
    sign = np.sign(amp[0]) if amp[0] != 0 else 1.0
    mag = sign * amp
    usable = mag > 1e-6
    if usable.sum() < 4:
        # No measurable relaxation. Two very different situations produce this
        # and they must not be reported the same way. Sampled fast relative to
        # any plausible charge-transfer time constant, a flat tail means there
        # is no RC branch, and r0 is a clean measurement. Sampled slowly, it
        # means the relaxation completed between two samples - so the voltage
        # jump already contains all of it, r0 is really r0 + r1, and nothing
        # in this window can separate them. The second case is the maximally
        # sampling-limited one, and must be flagged as such.
        return PulseIdentification(
            r0_ohm=r0,
            r1_ohm=float("nan"),
            c1_farad=float("nan"),
            tau1_s=float("nan"),
            r0_is_sampling_limited=bool(dt > 0.2 * FASTEST_PLAUSIBLE_TAU_S),
            r0_upper_bound_ohm=r0,
            sample_interval_s=dt,
            step_current_a=step,
            residual_mv=float(1e3 * np.std(amp)),
            r_total_ohm=r0,
        )

    slope, intercept = np.polyfit(tail_t[usable], np.log(mag[usable]), 1)
    tau1 = float(-1.0 / slope) if slope < 0 else float("inf")
    a0 = float(np.exp(intercept))
    r1 = a0 / abs(step)
    c1 = tau1 / r1 if r1 > 0 and np.isfinite(tau1) else float("nan")

    fitted = (
        v_inf + sign * a0 * np.exp(-tail_t / tau1)
        if np.isfinite(tau1)
        else np.full_like(tail_v, v_inf)
    )
    residual_mv = float(1e3 * np.sqrt(np.mean((tail_v - fitted) ** 2)))

    limited = bool(np.isfinite(tau1) and dt > 0.2 * tau1)
    return PulseIdentification(
        r0_ohm=r0,
        r1_ohm=r1,
        c1_farad=c1,
        tau1_s=tau1,
        r0_is_sampling_limited=limited,
        r0_upper_bound_ohm=r0,
        sample_interval_s=dt,
        step_current_a=step,
        residual_mv=residual_mv,
        r_total_ohm=r0 + (r1 if np.isfinite(r1) else 0.0),
    )
