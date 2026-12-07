r"""Open-circuit voltage, and why LFP state of charge is hard.

Open-circuit voltage is the equilibrium terminal voltage at a given state of
charge once every relaxation has settled. It is the reference that every
other electrical model is written against: terminal voltage is OCV plus the
overpotentials that :mod:`pack.physics.ecm` models, and state of charge
estimated from voltage is OCV inverted.

That inversion is the whole problem, and it is a very different problem for
the two chemistries that matter.

**NMC** has a monotonic, sloped curve: roughly 3.0 V empty to 4.15 V full,
about 1.1 V across the usable window. A 5 mV measurement gives state of
charge to better than a percent. Voltage-based estimation works.

**LFP** has a two-phase plateau. Between roughly 20% and 90% state of charge
the curve moves about 60 mV in total - :math:`\partial U/\partial z` is on the
order of 0.1 V per unit of state of charge, against 1.3 for NMC. With a cell
voltage sensor resolving 1 mV and a real cell-to-cell spread of 10 mV, the
state of charge implied by voltage in the plateau has an uncertainty of tens
of percent. It is not that the estimate is noisy; it is that the measurement
contains almost no information.

This is the reason grid BESS state of charge is coulomb-counted, why it
drifts, and why it has to be re-anchored at the knees - the steep regions
below about 15% and above about 95% where voltage becomes informative again.
A monitoring platform that does not know this will read normal LFP behavior
as a fault: cells whose reported state of charge disagrees by 20% in the
plateau are not imbalanced, they are unobservable.

:meth:`OCVCurve.soc_observability` quantifies it, and
:meth:`OCVCurve.soc_uncertainty_from_voltage` turns a sensor resolution into
the state-of-charge uncertainty it actually buys you.

**Hysteresis.** LFP is also strongly path-dependent: the equilibrium voltage
after charging to a state of charge is tens of millivolts above the voltage
after discharging to the same state. The curve is therefore not a function of
state of charge alone, and a model that ignores this biases every
voltage-derived estimate in the direction of the last thing the battery did.
Both chemistries carry a hysteresis half-width here; it is small for NMC and
not small for LFP.

References
----------
Plett, G. L. (2015). *Battery Management Systems, Volume I: Battery
Modeling*. Artech House. Chapters 2-3.

Barai, A., et al. (2019). A comparison of methodologies for the non-invasive
characterisation of commercial Li-ion cells. *Progress in Energy and
Combustion Science*, 72, 1-31.

Dubarry, M., & Liaw, B. Y. (2009). Identify capacity fading mechanism in a
commercial LiFePO4 cell. *Journal of Power Sources*, 194(1), 541-549.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pack.sku import Chemistry

__all__ = ["OCVCurve", "lfp_ocv", "nmc_ocv", "lto_ocv", "ocv_for"]


@dataclass(frozen=True)
class OCVCurve:
    """A tabulated open-circuit voltage curve with its derivative.

    Parameters
    ----------
    soc:
        Strictly increasing state-of-charge grid on ``[0, 1]``.
    voltage:
        Equilibrium voltage at each grid point, strictly increasing. A
        non-monotonic OCV curve is unphysical for these chemistries and would
        make the inverse multi-valued, so it is rejected.
    hysteresis_v:
        Half-width of the charge/discharge hysteresis loop, in volts. The
        charge curve sits this far above the tabulated mean and the discharge
        curve this far below.
    entropic_coeff:
        :math:`\\partial U/\\partial T` at each grid point, volts per kelvin.
        Drives the reversible heat term in :func:`pack.physics.thermal.bernardi_heat`.
        Negative over most of the range for both chemistries, which is why a
        cell *cools* slightly on low-rate charge.
    chemistry, reference_temperature_c:
        Provenance.
    """

    soc: np.ndarray
    voltage: np.ndarray
    hysteresis_v: float = 0.0
    entropic_coeff: np.ndarray | None = None
    chemistry: Chemistry | None = None
    reference_temperature_c: float = 25.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "soc", np.asarray(self.soc, dtype=float).ravel())
        object.__setattr__(self, "voltage", np.asarray(self.voltage, dtype=float).ravel())
        if self.soc.size != self.voltage.size:
            raise ValueError("soc and voltage must have the same length")
        if self.soc.size < 4:
            raise ValueError("need at least four points to interpolate an OCV curve")
        if np.any(np.diff(self.soc) <= 0):
            raise ValueError("soc grid must strictly increase")
        if np.any(np.diff(self.voltage) <= 0):
            raise ValueError(
                "OCV must strictly increase with state of charge; a non-monotonic curve "
                "makes the inverse multi-valued and is unphysical for these chemistries"
            )
        if self.soc[0] < 0 or self.soc[-1] > 1:
            raise ValueError("soc grid must lie within [0, 1]")
        if self.hysteresis_v < 0:
            raise ValueError("hysteresis_v is a half-width and cannot be negative")
        if self.entropic_coeff is not None:
            ec = np.asarray(self.entropic_coeff, dtype=float).ravel()
            if ec.size != self.soc.size:
                raise ValueError("entropic_coeff must align with the soc grid")
            object.__setattr__(self, "entropic_coeff", ec)

    # ------------------------------------------------------------------
    def __call__(self, soc: np.ndarray | float, direction: int = 0) -> np.ndarray:
        """Equilibrium voltage at a state of charge.

        ``direction`` is ``+1`` for the charge branch, ``-1`` for discharge,
        ``0`` for the mean curve. Outside the tabulated range the curve is
        clamped rather than extrapolated: an OCV model extrapolated past
        full is how a state-of-charge estimator reports 103%.
        """
        z = np.clip(np.asarray(soc, dtype=float), self.soc[0], self.soc[-1])
        v = np.interp(z, self.soc, self.voltage)
        return v + np.sign(direction) * self.hysteresis_v

    def dvdz(self, soc: np.ndarray | float) -> np.ndarray:
        """:math:`\\partial U/\\partial z`, volts per unit state of charge.

        The sensitivity that decides whether voltage says anything about
        state of charge. Computed by central differences on the table, which
        is adequate because the table is dense where the curve bends.
        """
        z = np.clip(np.asarray(soc, dtype=float), self.soc[0], self.soc[-1])
        grad = np.gradient(self.voltage, self.soc)
        return np.interp(z, self.soc, grad)

    def dudt(self, soc: np.ndarray | float) -> np.ndarray:
        """Entropic coefficient at a state of charge, volts per kelvin."""
        if self.entropic_coeff is None:
            return np.zeros_like(np.asarray(soc, dtype=float))
        z = np.clip(np.asarray(soc, dtype=float), self.soc[0], self.soc[-1])
        return np.interp(z, self.soc, self.entropic_coeff)

    def invert(self, voltage: np.ndarray | float, direction: int = 0) -> np.ndarray:
        """State of charge implied by an equilibrium voltage.

        Well posed only where :meth:`dvdz` is appreciable. On LFP in the
        plateau the inverse exists and is nearly meaningless; pair it with
        :meth:`soc_uncertainty_from_voltage` before believing the number.
        """
        v = np.asarray(voltage, dtype=float) - np.sign(direction) * self.hysteresis_v
        v = np.clip(v, self.voltage[0], self.voltage[-1])
        return np.interp(v, self.voltage, self.soc)

    # ------------------------------------------------------------------
    def soc_observability(self, soc: np.ndarray | float) -> np.ndarray:
        """How informative voltage is about state of charge, in V per unit z.

        Simply :meth:`dvdz`, named for what it means. Below roughly
        0.2 V per unit - the LFP plateau - a millivolt-resolution sensor
        cannot resolve state of charge to better than several percent, and
        cell-to-cell manufacturing spread alone exceeds the signal.
        """
        return self.dvdz(soc)

    def soc_uncertainty_from_voltage(
        self, soc: np.ndarray | float, voltage_sigma_v: float = 0.005
    ) -> np.ndarray:
        """State-of-charge uncertainty implied by a voltage measurement error.

        First-order propagation, :math:`\\sigma_z = \\sigma_V / |\\partial U/\\partial z|`.
        Returns 1.0 (the whole range, i.e. no information) where the slope is
        too small to resolve anything.

        The default 5 mV is a realistic figure for a production BMS once
        sensor tolerance, wiring drop and the spread across a rack are
        included - not the 1 mV an ADC datasheet suggests.
        """
        if voltage_sigma_v <= 0:
            raise ValueError("voltage_sigma_v must be positive")
        slope = np.abs(self.dvdz(soc))
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma = np.where(slope > 1e-9, voltage_sigma_v / slope, np.inf)
        return np.minimum(sigma, 1.0)

    def plateau_bounds(self, threshold_v_per_z: float = 0.25) -> tuple[float, float]:
        """The state-of-charge span over which the curve is flat.

        Returns ``(low, high)``, the widest contiguous interval where
        :meth:`dvdz` stays below ``threshold_v_per_z``. For LFP this is the
        region where voltage-based estimation must be abandoned in favour of
        coulomb counting; for NMC it is typically empty or narrow.
        """
        grad = np.abs(np.gradient(self.voltage, self.soc))
        flat = grad < threshold_v_per_z
        if not flat.any():
            return (float("nan"), float("nan"))
        # widest run of True
        best_len, best = 0, (0, 0)
        i = 0
        while i < flat.size:
            if flat[i]:
                j = i
                while j + 1 < flat.size and flat[j + 1]:
                    j += 1
                if j - i + 1 > best_len:
                    best_len, best = j - i + 1, (i, j)
                i = j + 1
            else:
                i += 1
        return (float(self.soc[best[0]]), float(self.soc[best[1]]))


# ----------------------------------------------------------------------
# Chemistry curves
# ----------------------------------------------------------------------
def _curve(points: list[tuple[float, float]], n: int = 401) -> tuple[np.ndarray, np.ndarray]:
    """Densify a sparse set of (soc, voltage) anchors onto a regular grid.

    Shape-preserving cubic (PCHIP) rather than linear. The choice matters for
    more than looks: linear interpolation makes the *derivative* piecewise
    constant, and :meth:`OCVCurve.dvdz` - which decides how much a voltage
    reading says about state of charge - then comes out as a staircase with
    jumps at the anchors. Those jumps are an artifact of the interpolation,
    not a property of the cell.

    PCHIP is the right cubic here because it preserves monotonicity. An
    ordinary spline overshoots near the knees and would produce a
    non-monotonic OCV curve, which :class:`OCVCurve` rejects outright and
    which would make the inverse multi-valued.
    """
    from scipy.interpolate import PchipInterpolator

    z_anchor = np.array([q[0] for q in points], dtype=float)
    v_anchor = np.array([q[1] for q in points], dtype=float)
    z = np.linspace(0.0, 1.0, n)
    return z, PchipInterpolator(z_anchor, v_anchor)(z)


def lfp_ocv(hysteresis_v: float = 0.018) -> OCVCurve:
    """Open-circuit voltage for a graphite/LiFePO4 cell at 25 C.

    The shape is the point: two steep knees separated by a plateau that moves
    about 60 mV across 70% of the usable range. The anchors below reproduce a
    typical 280 Ah prismatic grid cell; individual products differ by a few
    millivolts, which does not change any conclusion drawn from the flatness.

    The default hysteresis half-width of 18 mV is representative. It is of
    the same order as the entire plateau rise, which is worth sitting with:
    on LFP, *whether the cell was last charging or discharging* moves the
    equilibrium voltage by as much as moving it halfway across the plateau.
    """
    z, v = _curve(
        [
            (0.00, 2.500),
            (0.02, 3.010),
            (0.05, 3.160),
            (0.10, 3.205),
            (0.20, 3.230),
            (0.40, 3.258),
            (0.60, 3.277),
            (0.80, 3.292),
            (0.90, 3.305),
            (0.95, 3.330),
            (0.98, 3.420),
            (1.00, 3.650),
        ]
    )
    # Entropic coefficient: small and negative over the plateau, turning
    # positive near empty where the graphite anode dominates.
    ec = np.interp(
        z,
        [0.0, 0.05, 0.2, 0.5, 0.8, 1.0],
        [0.22e-3, 0.05e-3, -0.10e-3, -0.14e-3, -0.12e-3, -0.05e-3],
    )
    return OCVCurve(z, v, hysteresis_v=hysteresis_v, entropic_coeff=ec, chemistry=Chemistry.LFP)


def nmc_ocv(hysteresis_v: float = 0.006) -> OCVCurve:
    """Open-circuit voltage for a graphite/NMC cell at 25 C.

    Monotonic and sloped throughout, which is what makes voltage-based state
    of charge tractable on this chemistry. Hysteresis is roughly a third of
    LFP's.
    """
    z, v = _curve(
        [
            (0.00, 3.000),
            (0.05, 3.430),
            (0.10, 3.530),
            (0.20, 3.620),
            (0.30, 3.670),
            (0.40, 3.715),
            (0.50, 3.770),
            (0.60, 3.845),
            (0.70, 3.930),
            (0.80, 4.010),
            (0.90, 4.085),
            (1.00, 4.150),
        ]
    )
    ec = np.interp(
        z,
        [0.0, 0.1, 0.3, 0.5, 0.7, 1.0],
        [0.15e-3, -0.05e-3, -0.22e-3, -0.28e-3, -0.20e-3, -0.08e-3],
    )
    return OCVCurve(z, v, hysteresis_v=hysteresis_v, entropic_coeff=ec, chemistry=Chemistry.NMC)


def lto_ocv(hysteresis_v: float = 0.004) -> OCVCurve:
    """Open-circuit voltage for an LTO anode cell at 25 C.

    Also plateau-dominated - the titanate anode is a two-phase system too -
    but over a narrower voltage window, so the observability problem is
    comparable to LFP's.
    """
    z, v = _curve(
        [
            (0.00, 1.500),
            (0.03, 2.000),
            (0.08, 2.180),
            (0.20, 2.240),
            (0.50, 2.275),
            (0.80, 2.310),
            (0.92, 2.390),
            (0.97, 2.560),
            (1.00, 2.800),
        ]
    )
    ec = np.full_like(z, -0.05e-3)
    return OCVCurve(z, v, hysteresis_v=hysteresis_v, entropic_coeff=ec, chemistry=Chemistry.LTO)


_BY_CHEMISTRY = {
    Chemistry.LFP: lfp_ocv,
    Chemistry.NMC: nmc_ocv,
    Chemistry.NCA: nmc_ocv,  # close enough in shape for monitoring purposes
    Chemistry.LTO: lto_ocv,
}


def ocv_for(chemistry: Chemistry) -> OCVCurve:
    """The default curve for a chemistry.

    >>> ocv_for(Chemistry.LFP).chemistry.value
    'LFP'
    """
    try:
        return _BY_CHEMISTRY[chemistry]()
    except KeyError:  # pragma: no cover - Chemistry is exhaustive
        raise KeyError(f"no OCV curve for {chemistry}") from None
