r"""Capacity fade and resistance rise: the thing predictive maintenance predicts.

Lithium-ion cells lose capacity by two broadly separable routes, and keeping
them separate is what makes a degradation model useful for operations rather
than just for curve-fitting.

**Calendar fade** happens whether or not the battery is used. The dominant
mechanism is growth of the solid-electrolyte interphase on the anode, which
consumes cyclable lithium. Growth is diffusion-limited, so thickness goes as
:math:`\sqrt{t}` and the capacity lost goes with it; the rate is Arrhenius in
temperature and increases with state of charge, because a higher anode
potential drives the side reaction harder.

.. math:: Q_{\text{cal}} = k_{\text{cal}}\,
          \exp\!\left(-\frac{E_a}{R}\left(\frac1T - \frac1{T_{\text{ref}}}\right)\right)
          f(z)\,\sqrt{t}

**Cycle fade** is driven by throughput. Mechanisms are mechanical - particle
cracking from the volume change of intercalation, and loss of electrical
contact in the electrode - so the damage accumulates with charge moved and
depends on how deep the cycles are and how fast.

.. math:: Q_{\text{cyc}} = k_{\text{cyc}}\,g(\text{DoD})\,h(C)\,
          \exp\!\left(-\frac{E_{a,\text{cyc}}}{R}\left(\frac1T-\frac1{T_{\text{ref}}}\right)\right)
          \,\sqrt{A_h}

The square root on throughput is not universal and is the honest weak point
of this class of model: LFP is often closer to linear in throughput once SEI
growth saturates, and some cells show a knee where fade accelerates sharply
after a mechanism change. :attr:`DegradationModel.throughput_exponent` makes
the exponent explicit rather than hiding it, and
:meth:`DegradationModel.knee_warning` says when a projection has run past the
range the functional form can be trusted in.

**Why the two must be added in the square-root domain, not the linear one.**
Both mechanisms consume the same finite stock of cyclable lithium, so their
*damage* adds, not their fade. Adding the fades directly double-counts the
overlap and overstates total degradation - by about **41%** over a ten-year
projection at grid duty, which is the difference between passing and failing
a capacity guarantee on paper. The figure is that large precisely because at
grid duty the two mechanisms come out close to equal in magnitude, which is
where the quadrature and linear sums differ most. :func:`combine_fade` does
it correctly, and the test suite pins both the identity and the 41%.

.. warning::
   The coefficients here are representative of the chemistry class, not of
   any particular cell. A degradation model that has not been fitted to the
   cell in question predicts the *shape* of ageing and not its rate. Fit
   ``k_calendar`` and ``k_cycle`` to your own reference performance tests
   before putting a number in front of anyone; :meth:`DegradationModel.fit`
   does that from a capacity history.

References
----------
Vetter, J., et al. (2005). Ageing mechanisms in lithium-ion batteries.
*Journal of Power Sources*, 147(1-2), 269-281.

Wang, J., et al. (2011). Cycle-life model for graphite-LiFePO4 cells.
*Journal of Power Sources*, 196(8), 3942-3948.

Schmalstieg, J., Käbitz, S., Ecker, M., & Sauer, D. U. (2014). A holistic
aging model for Li(NiMnCo)O2 based 18650 lithium-ion batteries. *Journal of
Power Sources*, 257, 325-334.

Smith, K., et al. (2017). Life prediction model for grid-connected Li-ion
battery energy storage system. *American Control Conference*, 4062-4068.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pack.sku import Chemistry

__all__ = [
    "DegradationModel",
    "calendar_fade",
    "cycle_fade",
    "combine_fade",
    "DegradationProjection",
]

GAS_CONSTANT = 8.314462618
SECONDS_PER_DAY = 86_400.0


def _arrhenius(temperature_c: np.ndarray | float, ea: float, t_ref_c: float = 25.0) -> np.ndarray:
    t_k = np.asarray(temperature_c, dtype=float) + 273.15
    return np.exp(-ea / GAS_CONSTANT * (1.0 / t_k - 1.0 / (t_ref_c + 273.15)))


def calendar_fade(
    days: np.ndarray | float,
    temperature_c: np.ndarray | float = 25.0,
    soc: np.ndarray | float = 0.5,
    *,
    k: float = 0.00215,
    activation_energy_j_per_mol: float = 48_000.0,
    soc_exponent: float = 0.55,
    time_exponent: float = 0.5,
) -> np.ndarray:
    r"""Fractional capacity lost to calendar ageing.

    Parameters
    ----------
    days:
        Elapsed time at the given conditions.
    temperature_c, soc:
        Storage conditions. Both matter, though not equally under this
        parameterization: the Arrhenius term roughly doubles the rate per
        10 K, while holding at 90% rather than 50% state of charge adds
        about 20% at the default ``soc_exponent`` of 0.55. Published
        estimates of the state-of-charge sensitivity vary widely and a
        linear-in-``(0.5 + z)`` form - ``soc_exponent=1.0``, which gives the
        40% often quoted - is equally defensible. Fit it.
    k:
        Rate constant, fade fraction at the reference condition after one
        day to the ``time_exponent`` power. Fit it.
    soc_exponent:
        Exponent on state of charge in the acceleration factor. Zero makes
        calendar fade independent of state of charge, which is wrong but
        occasionally convenient.

    Returns
    -------
    numpy.ndarray
        Fractional capacity loss, where 0.2 means 20% lost.

    Notes
    -----
    The practical consequence of the state-of-charge term is the single
    cheapest operational lever a BESS owner has: a battery parked at 90%
    waiting for an evening peak ages measurably faster than one parked at
    50%, and the cost of waiting at a lower state of charge is usually
    nothing at all.
    """
    t = np.maximum(np.asarray(days, dtype=float), 0.0)
    z = np.clip(np.asarray(soc, dtype=float), 0.0, 1.0)
    accel = _arrhenius(temperature_c, activation_energy_j_per_mol)
    soc_factor = (0.5 + z) ** soc_exponent / (0.5 + 0.5) ** soc_exponent
    return k * accel * soc_factor * t**time_exponent


def cycle_fade(
    throughput_ah: np.ndarray | float,
    depth_of_discharge: np.ndarray | float = 0.8,
    c_rate: np.ndarray | float = 0.5,
    temperature_c: np.ndarray | float = 25.0,
    *,
    k: float = 1.87e-4,
    activation_energy_j_per_mol: float = 26_000.0,
    dod_exponent: float = 0.45,
    c_rate_exponent: float = 0.35,
    throughput_exponent: float = 0.5,
) -> np.ndarray:
    r"""Fractional capacity lost to cycling.

    Parameters
    ----------
    throughput_ah:
        Cumulative charge moved, counting one direction only. The convention
        matters: counting both charge and discharge doubles the number and
        halves the apparent rate constant, and the two conventions are mixed
        freely in the literature.
    depth_of_discharge:
        Representative cycle depth, as a fraction. Deeper cycles damage more
        per unit of throughput because the electrode volume change is larger.
    c_rate:
        Representative rate. Higher rates mean larger concentration
        gradients and more mechanical stress.
    """
    ah = np.maximum(np.asarray(throughput_ah, dtype=float), 0.0)
    dod = np.clip(np.asarray(depth_of_discharge, dtype=float), 1e-3, 1.0)
    c = np.maximum(np.asarray(c_rate, dtype=float), 1e-3)
    accel = _arrhenius(temperature_c, activation_energy_j_per_mol)
    return k * accel * dod**dod_exponent * c**c_rate_exponent * ah**throughput_exponent


def combine_fade(calendar: np.ndarray | float, cycle: np.ndarray | float) -> np.ndarray:
    r"""Combine the two mechanisms without double-counting their overlap.

    Both consume the same stock of cyclable lithium, so the quantity that
    adds is the underlying damage, not the resulting fade. With both
    mechanisms following a square-root law the damages are the squares of
    the fades, giving

    .. math:: Q_{\text{total}} = \sqrt{Q_{\text{cal}}^2 + Q_{\text{cyc}}^2}

    Adding the fades linearly instead overstates the total whenever both are
    appreciable, and the overstatement is largest exactly where grid duty
    puts them: equal fades give :math:`2x` against :math:`x\sqrt2`, which is
    **41%** high. The error falls away only when one mechanism dominates - a
    six-to-one split is still 15% high.

    >>> round(float(combine_fade(0.1, 0.1)), 6)
    0.141421
    >>> round((0.1 + 0.1) / float(combine_fade(0.1, 0.1)) - 1, 3)
    0.414
    """
    cal = np.asarray(calendar, dtype=float)
    cyc = np.asarray(cycle, dtype=float)
    return np.sqrt(cal**2 + cyc**2)


@dataclass(frozen=True)
class DegradationProjection:
    """A capacity trajectory, and whether it should be believed."""

    days: np.ndarray
    capacity_fraction: np.ndarray
    calendar_fade: np.ndarray
    cycle_fade: np.ndarray
    extrapolated_beyond_fit: bool = False
    split_identifiable: bool | None = None
    """Carried through from the model. ``False`` means the calendar/cycle
    split shown is the prior rather than a measurement."""

    def years_to(self, threshold: float = 0.80) -> float:
        """Years until capacity first falls below ``threshold``.

        Linearly interpolated between the two bracketing grid points rather
        than snapped to the first one below, so the answer does not depend on
        how coarsely ``days`` was sampled. Returns ``inf`` when the
        projection never reaches the threshold, which is a more useful answer
        than the extrapolated one.
        """
        below = np.flatnonzero(self.capacity_fraction < threshold)
        if below.size == 0:
            return float("inf")
        i = int(below[0])
        if i == 0:
            return float(self.days[0] / 365.25)
        q0, q1 = float(self.capacity_fraction[i - 1]), float(self.capacity_fraction[i])
        t0, t1 = float(self.days[i - 1]), float(self.days[i])
        if q0 == q1:  # pragma: no cover - a flat step cannot straddle the threshold
            return float(t1 / 365.25)
        return float((t0 + (t1 - t0) * (q0 - threshold) / (q0 - q1)) / 365.25)

    def summary(self) -> str:
        end = self.capacity_fraction[-1]
        cal, cyc = self.calendar_fade[-1], self.cycle_fade[-1]
        share = 100 * cal**2 / (cal**2 + cyc**2) if (cal or cyc) else 0.0
        warn = "  [extrapolated past the fitted range]" if self.extrapolated_beyond_fit else ""
        split = (
            f"{share:.0f}% of the damage is calendar"
            if self.split_identifiable is not False
            else "split not identifiable from the fitting history"
        )
        return (
            f"{self.days[-1] / 365.25:.1f} y -> {100 * end:.1f}% capacity "
            f"(calendar {100 * cal:.1f}%, cycle {100 * cyc:.1f}%, {split}); "
            f"80% reached at {self.years_to(0.80):.1f} y{warn}"
        )


@dataclass
class DegradationModel:
    """Calendar plus cycle fade, with the coefficients exposed and fittable.

    Defaults are representative of the chemistry class. They are a starting
    point for a projection and not a substitute for fitting - see the module
    warning.
    """

    chemistry: Chemistry = Chemistry.LFP
    k_calendar: float = 0.00215
    k_cycle: float = 1.87e-4
    calendar_activation_j_per_mol: float = 48_000.0
    cycle_activation_j_per_mol: float = 26_000.0
    soc_exponent: float = 0.55
    dod_exponent: float = 0.45
    c_rate_exponent: float = 0.35
    throughput_exponent: float = 0.5
    resistance_rise_per_fade: float = 3.0
    """Fractional resistance rise per unit of fractional capacity fade. A
    cell that has lost 20% capacity typically shows 40-80% more resistance,
    so values of 2-4 are usual. Resistance is the earlier indicator of the
    two - it moves before capacity does, because contact loss raises
    resistance well before it isolates enough active material to show up as
    lost capacity."""
    fitted_to_days: float | None = None
    """Range of the data the coefficients were fitted to, if any. Projections
    past it are flagged."""
    split_identifiable: bool | None = None
    """Whether the fitting history could separate calendar from cycle fade.

    ``False`` means the two were collinear - the usual case for a single
    site at constant duty - so the *total* was fitted and the split between
    mechanisms is the prior, not a measurement. Do not report a
    "calendar share" from such a fit."""
    fit_condition_number: float | None = None
    """Condition number of the fitting design. Above about 1e6 the split is
    not identifiable; a seasonal temperature swing typically brings it to
    the hundreds."""

    def __post_init__(self) -> None:
        if self.k_calendar < 0 or self.k_cycle < 0:
            raise ValueError("rate constants cannot be negative")
        if not 0 < self.throughput_exponent <= 1.0:
            raise ValueError("throughput_exponent must lie in (0, 1]")

    # ------------------------------------------------------------------
    def project(
        self,
        days: np.ndarray,
        *,
        temperature_c: np.ndarray | float = 25.0,
        soc_mean: np.ndarray | float = 0.5,
        cycles_per_day: float = 1.0,
        depth_of_discharge: float = 0.8,
        c_rate: float = 0.5,
        capacity_ah: float = 280.0,
    ) -> DegradationProjection:
        """Project capacity forward under a duty cycle.

        ``cycles_per_day`` times ``depth_of_discharge`` times ``capacity_ah``
        gives the daily throughput, counted one direction only.
        """
        t = np.asarray(days, dtype=float).ravel()
        if np.any(t < 0):
            raise ValueError("days must be non-negative")
        throughput = cycles_per_day * depth_of_discharge * capacity_ah * t

        cal = calendar_fade(
            t,
            temperature_c,
            soc_mean,
            k=self.k_calendar,
            activation_energy_j_per_mol=self.calendar_activation_j_per_mol,
            soc_exponent=self.soc_exponent,
        )
        cyc = cycle_fade(
            throughput,
            depth_of_discharge,
            c_rate,
            temperature_c,
            k=self.k_cycle,
            activation_energy_j_per_mol=self.cycle_activation_j_per_mol,
            dod_exponent=self.dod_exponent,
            c_rate_exponent=self.c_rate_exponent,
            throughput_exponent=self.throughput_exponent,
        )
        total = combine_fade(cal, cyc)
        return DegradationProjection(
            days=t,
            capacity_fraction=np.clip(1.0 - total, 0.0, 1.0),
            calendar_fade=cal,
            cycle_fade=cyc,
            extrapolated_beyond_fit=bool(
                self.fitted_to_days is not None and t.max() > self.fitted_to_days
            ),
            split_identifiable=self.split_identifiable,
        )

    def resistance_fraction(self, capacity_fraction: np.ndarray | float) -> np.ndarray:
        """Resistance relative to beginning of life, given capacity fade."""
        fade = 1.0 - np.asarray(capacity_fraction, dtype=float)
        return 1.0 + self.resistance_rise_per_fade * fade

    def knee_warning(self, capacity_fraction: float) -> str | None:
        """Whether the projection has run past where the form is trustworthy.

        Square-root models describe the first phase of ageing well and do not
        describe the knee - the point, usually below 80% capacity, where a
        mechanism change (lithium plating, electrolyte depletion, sharp
        contact loss) makes fade accelerate. Projecting a square root through
        a knee produces an answer that is optimistic by years.
        """
        if capacity_fraction < 0.70:
            return (
                f"projection reaches {100 * capacity_fraction:.0f}% capacity, well past the "
                "knee where square-root fade models stop applying; treat the remaining "
                "life as unknown rather than as the number this returns"
            )
        if capacity_fraction < 0.80:
            return (
                f"projection reaches {100 * capacity_fraction:.0f}% capacity and is "
                "approaching the regime where a fade knee may begin; verify against a "
                "reference performance test before relying on it"
            )
        return None

    # ------------------------------------------------------------------
    def fit(
        self,
        days: np.ndarray,
        capacity_fraction: np.ndarray,
        *,
        temperature_c: np.ndarray | float = 25.0,
        soc_mean: np.ndarray | float = 0.5,
        cycles_per_day: float = 1.0,
        depth_of_discharge: float = 0.8,
        c_rate: float = 0.5,
        capacity_ah: float = 280.0,
    ) -> DegradationModel:
        """Fit the two rate constants to an observed capacity history.

        Only ``k_calendar`` and ``k_cycle`` are fitted. The exponents and
        activation energies are held, because a capacity history from a
        single site at one temperature and one duty cycle cannot identify
        them - attempting it produces a model that reproduces the history
        perfectly and extrapolates nonsense. Separating those requires
        cells aged at several temperatures and depths, which is a laboratory
        programme rather than a monitoring task.

        **Pass the temperature history, not its mean.** ``temperature_c``
        and ``soc_mean`` accept arrays aligned with ``days``, and supplying
        the real trajectory is what makes the calendar/cycle split
        identifiable at all: the two mechanisms are perfectly collinear
        under constant conditions and are separated only by the difference
        in their activation energies acting over a temperature swing.
        Passing an annual mean throws that information away and the fit will
        report ``split_identifiable=False``.

        Returns a new model; the original is unchanged.
        """
        t = np.asarray(days, dtype=float).ravel()
        q = np.asarray(capacity_fraction, dtype=float).ravel()
        if t.size != q.size:
            raise ValueError("days and capacity_fraction must be the same length")
        if t.size < 4:
            raise ValueError("need at least four capacity observations to fit")
        if np.any(q > 1.05) or np.any(q <= 0):
            raise ValueError(
                "capacity_fraction must be a fraction of beginning-of-life capacity; "
                "values above 1.05 or at or below 0 indicate a scaling error"
            )

        # Damage is additive in squares, and each mechanism is linear in its
        # own rate constant, so the problem is linear least squares in
        # (k_cal^2, k_cyc^2) against observed total damage squared.
        throughput = cycles_per_day * depth_of_discharge * capacity_ah * t
        unit_cal = calendar_fade(
            t,
            temperature_c,
            soc_mean,
            k=1.0,
            activation_energy_j_per_mol=self.calendar_activation_j_per_mol,
            soc_exponent=self.soc_exponent,
        )
        unit_cyc = cycle_fade(
            throughput,
            depth_of_discharge,
            c_rate,
            temperature_c,
            k=1.0,
            activation_energy_j_per_mol=self.cycle_activation_j_per_mol,
            dod_exponent=self.dod_exponent,
            c_rate_exponent=self.c_rate_exponent,
            throughput_exponent=self.throughput_exponent,
        )
        design = np.column_stack([unit_cal**2, unit_cyc**2])
        target = (1.0 - q) ** 2

        # Can the two mechanisms actually be told apart in this history?
        #
        # They cannot, at constant duty. Calendar damage goes as t and cycle
        # damage goes as throughput, which under a fixed duty cycle *is* t
        # times a constant - so the two design columns are the same vector up
        # to scale and the split is not identifiable at any noise level. A
        # least-squares solve does not fail on this; it returns an arbitrary
        # point on the ridge, which is how a monitoring platform ends up
        # reporting that 97% of ageing is calendar when the data says nothing
        # of the kind.
        #
        # What breaks the collinearity is condition variation. The two
        # mechanisms have different activation energies (48 vs 26 kJ/mol), so
        # a history spanning a seasonal temperature swing separates them;
        # so does a change in duty. The condition number measures exactly
        # that, and below the threshold the split is reported as unavailable
        # rather than invented.
        condition = float(np.linalg.cond(design))
        from dataclasses import replace

        if condition > 1e6:
            # Fit the total only, holding the default ratio between the two.
            unit_total = np.sqrt((self.k_calendar * unit_cal) ** 2 + (self.k_cycle * unit_cyc) ** 2)
            denom = float(unit_total @ unit_total)
            scale = float(unit_total @ (1.0 - q) / denom) if denom > 0 else 1.0
            scale = max(scale, 0.0)
            return replace(
                self,
                k_calendar=self.k_calendar * scale,
                k_cycle=self.k_cycle * scale,
                fitted_to_days=float(t.max()),
                split_identifiable=False,
                fit_condition_number=condition,
            )

        coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
        k_cal2, k_cyc2 = np.maximum(coeffs, 0.0)
        return replace(
            self,
            k_calendar=float(np.sqrt(k_cal2)),
            k_cycle=float(np.sqrt(k_cyc2)),
            fitted_to_days=float(t.max()),
            split_identifiable=True,
            fit_condition_number=condition,
        )
