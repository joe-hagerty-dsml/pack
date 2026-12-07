r"""A component database in the style of SAM's CEC libraries.

NREL's System Advisor Model does not ask you to invent a module or an
inverter. It ships the CEC Module and CEC Inverter databases - thousands of
real parts whose coefficients came from certification testing to UL 1741 /
CEC efficiency protocol - and you pick one. That design is why SAM results
are comparable between users, and it is the right design here.

This module provides the same three things for storage:

1. **A performance model with a published parameterization.** The power
   conversion system uses the Sandia inverter model (King et al. 2007), the
   same model and the same coefficient names the CEC database publishes and
   that SAM and pvlib consume. A PCS entry here is therefore drop-in
   compatible with a CEC inverter listing.
2. **A database with provenance on every entry.** Where a figure came from
   matters more than its value: a certification-measured coefficient and a
   marketing round number should never be indistinguishable downstream.
3. **A loader for the real file.** :meth:`EquipmentDatabase.from_cec_csv`
   reads the CEC inverter database as distributed with SAM and pvlib, so the
   bundled entries are a starting point rather than a ceiling.

**On the bundled entries.** They are representative parts of their class,
not transcriptions of specific commercial products, and they are labelled
``representative`` so nothing downstream can mistake them for measured
coefficients. Grid-scale PCS vendors largely do not publish Sandia
coefficients - the CEC listings skew to PV inverters below a few hundred
kilowatts - so the realistic workflow for a utility-scale project is to fit
the coefficients to the efficiency curve in the vendor's own test report.
:func:`fit_sandia_from_efficiency_curve` does that, which is the part of this
module most likely to see real use.

References
----------
King, D. L., Gonzalez, S., Galbraith, G. M., & Boyson, W. E. (2007).
*Performance Model for Grid-Connected Photovoltaic Inverters*. SAND2007-5036,
Sandia National Laboratories.

California Energy Commission, *List of Eligible Inverters per SB1
Guidelines* - the source database SAM distributes.

Blair, N., et al. (2018). *System Advisor Model (SAM) General Description*.
NREL/TP-6A20-70414.

IEC 62933-2-1:2017, *Electrical energy storage systems - Part 2-1: Unit
parameters and testing methods*.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

__all__ = [
    "Provenance",
    "SandiaPCS",
    "PCSOperatingPoint",
    "EquipmentDatabase",
    "fit_sandia_from_efficiency_curve",
    "default_database",
]

Provenance = Literal["certified", "vendor_test_report", "datasheet", "representative", "fitted"]
"""Where a parameter set came from, in decreasing order of authority.

``certified``
    Measured under a certification protocol - CEC efficiency testing, or
    IEC 62933-2-1 for a storage unit. Reproducible by a third party.
``vendor_test_report``
    Measured by the manufacturer and documented, but not independently
    certified.
``datasheet``
    Published headline figures. Usually peak efficiency at one operating
    point, which is the least useful point on the curve.
``representative``
    Not a specific product. A plausible member of the class, for studies
    where the product is not yet chosen.
``fitted``
    Regressed from measured operating data, by
    :func:`fit_sandia_from_efficiency_curve` or from site telemetry.
"""


@dataclass(frozen=True)
class PCSOperatingPoint:
    """One measured point on a conversion efficiency curve."""

    dc_power_w: float
    efficiency: float
    dc_voltage_v: float | None = None

    def __post_init__(self) -> None:
        if self.dc_power_w <= 0:
            raise ValueError("dc_power_w must be positive")
        if not 0.0 < self.efficiency < 1.0:
            raise ValueError(
                f"efficiency must be a fraction in (0, 1), got {self.efficiency}; "
                "a value above 1 is usually a percentage that was not divided"
            )


@dataclass(frozen=True)
class SandiaPCS:
    r"""Power conversion system, parameterized as a Sandia/CEC inverter.

    The model, in the CEC coefficient names:

    .. math::

        P_{ac} = \left[\frac{P_{aco}}{A - B} - C\,(A - B)\right](P_{dc} - B)
                 + C\,(P_{dc} - B)^2

    .. math::

        A = P_{dco}\bigl(1 + C_1 (V_{dc} - V_{dco})\bigr), \quad
        B = P_{so}\bigl(1 + C_2 (V_{dc} - V_{dco})\bigr), \quad
        C = C_0\bigl(1 + C_3 (V_{dc} - V_{dco})\bigr)

    The two features that make it worth using over a flat efficiency are both
    things a BESS actually does.

    **Efficiency collapses at low load.** :math:`P_{so}`, the self-consumption
    needed before any power is delivered, is a fixed loss. A 2 MW PCS running
    at 40 kW is not operating at 98% - it is operating at perhaps 80%, and a
    battery doing frequency regulation lives in that regime. A flat efficiency
    assumption overstates regulation revenue by more than the revenue itself
    in the worst cases.

    **Efficiency depends on DC voltage.** The stack voltage swings with state
    of charge - on LFP, less than you would expect, but on a 1500 V system
    still by 10-15% - and the :math:`C_1 \ldots C_3` terms capture how
    conversion losses track it. This couples the electrical model to the
    state-of-charge model, which is why conversion efficiency is not a
    constant to be measured once.

    Parameters
    ----------
    paco_w:
        Rated AC output power.
    pdco_w:
        DC power required to produce ``paco_w`` at ``vdco_v``.
    vdco_v:
        DC voltage at which the coefficients were determined.
    pso_w:
        Self-consumption: DC power drawn before any AC is produced.
    pnt_w:
        Night tare - AC power consumed when idle. For a BESS this is the
        controls and communications draw and is never zero.
    c0:
        Curvature of the DC-to-AC transfer, per watt. Negative.
    c1, c2, c3:
        Voltage dependence of ``pdco``, ``pso`` and ``c0`` respectively.
    charge_efficiency_scale:
        Rectification is not the inverse of inversion. A PCS is typically
        0.2-0.5 points less efficient charging than discharging, because the
        control strategy and the switching losses differ. This scales the
        loss, not the efficiency: 1.0 means symmetric.
    """

    name: str
    manufacturer: str
    paco_w: float
    pdco_w: float
    vdco_v: float
    pso_w: float
    c0: float
    c1: float
    c2: float
    c3: float
    pnt_w: float = 0.0
    vdc_min_v: float = 0.0
    vdc_max_v: float = 2000.0
    charge_efficiency_scale: float = 1.15
    provenance: Provenance = "representative"
    source: str = ""

    def __post_init__(self) -> None:
        if self.paco_w <= 0 or self.pdco_w <= 0:
            raise ValueError("paco_w and pdco_w must be positive")
        if self.pdco_w < self.paco_w:
            raise ValueError(
                f"{self.name}: pdco_w ({self.pdco_w:.0f} W) is below paco_w "
                f"({self.paco_w:.0f} W), which would make the converter a source. "
                "The DC input at rated output must exceed the output."
            )
        if self.vdco_v <= 0:
            raise ValueError("vdco_v must be positive")
        if self.pso_w < 0:
            raise ValueError("pso_w cannot be negative")
        if self.c0 >= 0:
            raise ValueError(
                "c0 is the curvature of the transfer and is negative for a real "
                "converter; a non-negative value makes efficiency rise without bound"
            )
        if not self.vdc_min_v <= self.vdco_v <= self.vdc_max_v:
            raise ValueError("vdco_v must lie within the DC voltage window")

    # ------------------------------------------------------------------
    @property
    def nominal_efficiency(self) -> float:
        """Efficiency at rated power and nominal DC voltage."""
        return self.paco_w / self.pdco_w

    def ac_from_dc(
        self, dc_power_w: np.ndarray | float, dc_voltage_v: np.ndarray | float | None = None
    ) -> np.ndarray:
        """AC output for a DC input, discharging.

        Clipped at ``paco_w`` and floored at ``-pnt_w``: below the
        self-consumption threshold the unit consumes rather than delivers,
        which is the behavior that makes low-load operation expensive.
        """
        pdc = np.asarray(dc_power_w, dtype=float)
        vdc = (
            np.full_like(pdc, self.vdco_v)
            if dc_voltage_v is None
            else np.broadcast_to(np.asarray(dc_voltage_v, dtype=float), pdc.shape).astype(float)
        )
        a = self.pdco_w * (1.0 + self.c1 * (vdc - self.vdco_v))
        b = self.pso_w * (1.0 + self.c2 * (vdc - self.vdco_v))
        c = self.c0 * (1.0 + self.c3 * (vdc - self.vdco_v))

        denom = a - b
        # The quadratic is only valid up to the rated operating point. Past
        # it the parabola turns over and goes negative, which is arithmetic
        # rather than physics - a real converter limits its DC draw and holds
        # the output at its rating. Clamping the argument, not the result,
        # keeps the curve monotone and flat beyond rated instead of
        # collapsing to the night tare at large input.
        x = np.minimum(pdc - b, denom)
        with np.errstate(divide="ignore", invalid="ignore"):
            pac = (self.paco_w / denom - c * denom) * x + c * x**2
        pac = np.where(pdc > b, pac, -self.pnt_w)
        return np.clip(pac, -self.pnt_w, self.paco_w)

    def dc_from_ac(
        self, ac_power_w: np.ndarray | float, dc_voltage_v: np.ndarray | float | None = None
    ) -> np.ndarray:
        """DC drawn to deliver a given AC output, discharging.

        Inverts :meth:`ac_from_dc` by solving the quadratic rather than by
        iterating, which keeps it exact and vectorized.
        """
        pac = np.asarray(ac_power_w, dtype=float)
        vdc = (
            np.full_like(pac, self.vdco_v)
            if dc_voltage_v is None
            else np.broadcast_to(np.asarray(dc_voltage_v, dtype=float), pac.shape).astype(float)
        )
        a = self.pdco_w * (1.0 + self.c1 * (vdc - self.vdco_v))
        b = self.pso_w * (1.0 + self.c2 * (vdc - self.vdco_v))
        c = self.c0 * (1.0 + self.c3 * (vdc - self.vdco_v))
        denom = a - b
        lin = self.paco_w / denom - c * denom

        # c x^2 + lin x - pac = 0 with x = pdc - b
        disc = lin**2 + 4.0 * c * pac
        disc = np.maximum(disc, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(
                np.abs(c) > 1e-18,
                (-lin + np.sqrt(disc)) / (2.0 * c),
                pac / np.where(lin != 0, lin, 1.0),
            )
        return np.where(pac > 0, x + b, 0.0)

    def charge_dc_from_ac(
        self, ac_power_w: np.ndarray | float, dc_voltage_v: np.ndarray | float | None = None
    ) -> np.ndarray:
        """DC delivered to the stack for AC drawn from the grid, charging.

        Uses the discharge curve's loss fraction scaled by
        ``charge_efficiency_scale``. Treating charge and discharge as the
        same curve is the usual simplification and it is wrong in a
        measurable direction - rectification is consistently the worse of
        the two.
        """
        pac = np.abs(np.asarray(ac_power_w, dtype=float))
        # Loss fraction at the equivalent discharge operating point.
        equivalent_dc = self.dc_from_ac(pac, dc_voltage_v)
        with np.errstate(divide="ignore", invalid="ignore"):
            eff = np.where(equivalent_dc > 0, pac / equivalent_dc, 0.0)
        loss = np.clip(1.0 - eff, 0.0, 1.0) * self.charge_efficiency_scale
        return pac * np.clip(1.0 - loss, 0.0, 1.0)

    def efficiency_curve(
        self,
        fractions: np.ndarray | None = None,
        dc_voltage_v: float | None = None,
        *,
        of: str = "ac",
    ) -> dict[str, np.ndarray]:
        """Efficiency against load fraction, which is how a PCS is specified.

        Parameters
        ----------
        of:
            Whether ``fractions`` are of the **AC** rating (``"ac"``, the
            default) or the DC rating (``"dc"``). The distinction is small
            and not negligible, and it is the one the CEC protocol cares
            about: the protocol specifies its test points as percentages of
            rated AC output, so a curve evaluated at fractions of ``pdco_w``
            samples the converter slightly above each nominal point and
            reports a weighted efficiency a few hundredths of a point off.
            ``"ac"`` inverts the model exactly through :meth:`dc_from_ac` to
            land on the specified points.
        """
        frac = (
            np.array([0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0])
            if fractions is None
            else np.asarray(fractions, dtype=float)
        )
        if of == "ac":
            pac_target = frac * self.paco_w
            pdc = np.asarray(self.dc_from_ac(pac_target, dc_voltage_v), dtype=float)
        elif of == "dc":
            pdc = frac * self.pdco_w
        else:
            raise ValueError(f"of must be 'ac' or 'dc', got {of!r}")
        pac = self.ac_from_dc(pdc, dc_voltage_v)
        with np.errstate(divide="ignore", invalid="ignore"):
            eff = np.where(pdc > 0, pac / pdc, 0.0)
        return {"load_fraction": frac, "dc_power_w": pdc, "ac_power_w": pac, "efficiency": eff}

    def cec_weighted_efficiency(self, dc_voltage_v: float | None = None) -> float:
        """The CEC weighted efficiency: 0.04/0.05/0.12/0.21/0.53/0.05 at
        10/20/30/50/75/100% of rated **AC** power.

        This is the number a project should be contracted on, not the peak.
        """
        weights = {0.10: 0.04, 0.20: 0.05, 0.30: 0.12, 0.50: 0.21, 0.75: 0.53, 1.00: 0.05}
        curve = self.efficiency_curve(np.array(list(weights)), dc_voltage_v, of="ac")
        return float(np.sum(curve["efficiency"] * np.array(list(weights.values()))))

    def describe(self) -> str:
        return (
            f"{self.manufacturer} {self.name}\n"
            f"  rating        {self.paco_w / 1e3:.0f} kW AC at {self.vdco_v:.0f} V DC\n"
            f"  efficiency    {100 * self.nominal_efficiency:.2f}% at rated, "
            f"{100 * self.cec_weighted_efficiency():.2f}% CEC weighted\n"
            f"  self-consumption {self.pso_w:.0f} W DC, night tare {self.pnt_w:.0f} W AC\n"
            f"  DC window     {self.vdc_min_v:.0f} - {self.vdc_max_v:.0f} V\n"
            f"  provenance    {self.provenance}" + (f" ({self.source})" if self.source else "")
        )


def fit_sandia_from_efficiency_curve(
    points: list[PCSOperatingPoint],
    *,
    name: str,
    manufacturer: str,
    paco_w: float,
    vdco_v: float,
    pnt_w: float = 0.0,
    vdc_min_v: float = 0.0,
    vdc_max_v: float = 2000.0,
) -> SandiaPCS:
    r"""Fit Sandia coefficients to a measured efficiency curve.

    The realistic path to a usable PCS model for a utility-scale project.
    Vendors publish an efficiency curve - often just six points - and almost
    never publish Sandia coefficients, so the coefficients have to be
    regressed.

    At a single DC voltage the model reduces to a quadratic in :math:`P_{dc}`,

    .. math:: P_{ac} = \alpha (P_{dc} - P_{so}) + C_0 (P_{dc} - P_{so})^2

    which is linear in :math:`(\alpha, C_0)` once :math:`P_{so}` is known.
    :math:`P_{so}` is found by a one-dimensional search, because it enters
    nonlinearly and is the parameter the low-load points actually constrain.

    The voltage coefficients :math:`C_1 \ldots C_3` are set to zero: a
    single-voltage curve carries no information about them, and inventing
    them would produce a model that looks richer than its data. Supply
    points at several DC voltages and fit them separately if the voltage
    dependence matters.

    Raises when the fit is poor rather than returning a bad model - a
    residual above a few tenths of a percent means the points do not come
    from one converter at one voltage.
    """
    if len(points) < 3:
        raise ValueError("need at least three operating points to fit three coefficients")
    pdc = np.array([p.dc_power_w for p in points], dtype=float)
    eff = np.array([p.efficiency for p in points], dtype=float)
    pac = pdc * eff
    if np.any(pac > paco_w * 1.02):
        raise ValueError(
            f"an operating point delivers {pac.max():.0f} W against a {paco_w:.0f} W rating"
        )

    best = None
    for pso in np.linspace(1e-4 * paco_w, 0.03 * paco_w, 240):
        x = pdc - pso
        if np.any(x <= 0):
            continue
        design = np.column_stack([x, x**2])
        coeffs, *_ = np.linalg.lstsq(design, pac, rcond=None)
        resid = float(np.sqrt(np.mean((design @ coeffs - pac) ** 2)))
        if best is None or resid < best[0]:
            best = (resid, pso, coeffs)
    if best is None:  # pragma: no cover - requires all points below pso
        raise ValueError("no admissible self-consumption value fits these points")

    resid, pso, (alpha, c0) = best
    if c0 >= 0:
        raise ValueError(
            "the fitted curvature is non-negative, so efficiency would rise without "
            "bound; the supplied points do not describe a converter"
        )
    relative = resid / paco_w
    if relative > 0.003:
        raise ValueError(
            f"fit residual is {100 * relative:.2f}% of rating, too large to be one "
            "converter at one DC voltage; check the points"
        )

    # Recover pdco from the rated condition: alpha = paco/(pdco - pso) - c0*(pdco - pso)
    # Solve c0*y^2 + alpha*y - paco = 0 with y = pdco - pso.
    disc = alpha**2 + 4.0 * c0 * paco_w
    y = (-alpha + np.sqrt(max(disc, 0.0))) / (2.0 * c0)
    pdco = float(y + pso)

    return SandiaPCS(
        name=name,
        manufacturer=manufacturer,
        paco_w=paco_w,
        pdco_w=pdco,
        vdco_v=vdco_v,
        pso_w=float(pso),
        c0=float(c0),
        c1=0.0,
        c2=0.0,
        c3=0.0,
        pnt_w=pnt_w,
        vdc_min_v=vdc_min_v,
        vdc_max_v=vdc_max_v,
        provenance="fitted",
        source=f"regressed from {len(points)} operating points, residual "
        f"{100 * relative:.3f}% of rating",
    )


# ----------------------------------------------------------------------
# The database
# ----------------------------------------------------------------------
_DATA_DIR = Path(__file__).parent / "data"
_PCS_FILE = _DATA_DIR / "pcs_library.json"


@dataclass
class EquipmentDatabase:
    """A queryable library of power conversion systems.

    Modelled on how SAM consumes the CEC libraries: a flat registry keyed by
    a unique name, filterable by rating, and loadable from the distributed
    file rather than hard-coded.
    """

    pcs: dict[str, SandiaPCS] = field(default_factory=dict)
    rejected_on_load: int = 0
    """Entries dropped by :meth:`from_cec_csv` for failing validation."""

    # -- construction ---------------------------------------------------
    @classmethod
    def bundled(cls) -> EquipmentDatabase:
        """The library shipped with the package."""
        if not _PCS_FILE.exists():  # pragma: no cover - packaging guard
            raise FileNotFoundError(f"bundled PCS library missing at {_PCS_FILE}")
        return cls.from_json(_PCS_FILE)

    @classmethod
    def from_json(cls, path: str | Path) -> EquipmentDatabase:
        raw = json.loads(Path(path).read_text())
        return cls(pcs={k: SandiaPCS(**v) for k, v in raw.get("pcs", {}).items()})

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.write_text(
            json.dumps({"pcs": {k: asdict(v) for k, v in self.pcs.items()}}, indent=2) + "\n"
        )
        return out

    @classmethod
    def from_cec_csv(
        cls, path: str | Path, *, provenance: Provenance = "certified"
    ) -> EquipmentDatabase:
        """Load the CEC inverter database as SAM and pvlib distribute it.

        The file is a wide CSV with one column per inverter and the Sandia
        coefficients as rows - ``Paco``, ``Pdco``, ``Vdco``, ``Pso``, ``C0``
        through ``C3``, ``Pnt``, ``Vdcmax``, ``Mppt_low``, ``Mppt_high``.
        The first rows are units and a description, which are skipped.

        Entries whose coefficients do not describe a physical converter are
        **dropped with a count**, not silently coerced. The published file
        contains a small number of such rows, and a library that quietly
        repairs them hands the user a part that does not exist.
        """
        path = Path(path)
        with path.open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        if not rows:
            raise ValueError(f"{path} is empty")

        header = rows[0]
        index = {r[0].strip(): r for r in rows[1:] if r}
        required = ["Paco", "Pdco", "Vdco", "Pso", "C0", "C1", "C2", "C3"]
        missing = [k for k in required if k not in index]
        if missing:
            raise ValueError(
                f"{path} is missing the rows {missing}; this does not look like the CEC "
                "inverter database. Expected one column per inverter and coefficients as rows."
            )

        entries: dict[str, SandiaPCS] = {}
        rejected = 0
        for col in range(1, len(header)):
            name = header[col].strip()
            if not name:
                continue

            def value(key: str, _col: int = col) -> float:
                row = index[key]
                return float(row[_col]) if _col < len(row) and row[_col].strip() else 0.0

            try:
                entries[name] = SandiaPCS(
                    name=name,
                    manufacturer=name.split(":")[0].strip(),
                    paco_w=value("Paco"),
                    pdco_w=value("Pdco"),
                    vdco_v=value("Vdco"),
                    pso_w=value("Pso"),
                    c0=value("C0"),
                    c1=value("C1"),
                    c2=value("C2"),
                    c3=value("C3"),
                    pnt_w=value("Pnt") if "Pnt" in index else 0.0,
                    vdc_min_v=value("Mppt_low") if "Mppt_low" in index else 0.0,
                    vdc_max_v=value("Vdcmax") if "Vdcmax" in index else 2000.0,
                    provenance=provenance,
                    source=path.name,
                )
            except (ValueError, KeyError):
                rejected += 1

        if not entries:
            raise ValueError(f"no usable inverter entries were parsed from {path}")
        return cls(pcs=entries, rejected_on_load=rejected)

    # -- query ----------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pcs)

    def names(self) -> list[str]:
        return sorted(self.pcs)

    def get(self, name: str) -> SandiaPCS:
        try:
            return self.pcs[name]
        except KeyError:
            raise KeyError(
                f"no PCS named {name!r}; the library holds {len(self.pcs)} entries"
            ) from None

    def filter(
        self,
        *,
        min_kw: float = 0.0,
        max_kw: float = float("inf"),
        min_cec_efficiency: float = 0.0,
        provenance: Provenance | None = None,
    ) -> list[SandiaPCS]:
        """Entries matching a specification, best CEC efficiency first."""
        out = [
            p
            for p in self.pcs.values()
            if min_kw <= p.paco_w / 1e3 <= max_kw
            and p.cec_weighted_efficiency() >= min_cec_efficiency
            and (provenance is None or p.provenance == provenance)
        ]
        return sorted(out, key=lambda p: -p.cec_weighted_efficiency())

    def energy_weighted_efficiency(
        self,
        pcs: str | SandiaPCS,
        ac_power_w: np.ndarray,
        dc_voltage_v: np.ndarray | float | None = None,
    ) -> float:
        """Efficiency over a duty profile, weighted by energy rather than time.

        The number that decides project revenue, and not the same as any
        point on the curve. A battery doing arbitrage sits near rated power
        for a few hours a day; one doing frequency regulation spends its
        life at a few percent of rating, where fixed self-consumption
        dominates. The same converter can be 98.5% efficient on the first
        duty and 94% on the second.

        Energy weighting, not time weighting: hours spent near zero move
        almost no energy and should not pull the average.

        ``pcs`` is a library key or a :class:`SandiaPCS` directly. Taking the
        object matters for a library loaded from JSON, where the dict key is
        not required to equal the entry's own ``name``.
        """
        entry = pcs if isinstance(pcs, SandiaPCS) else self.get(pcs)
        pac = np.abs(np.asarray(ac_power_w, dtype=float))
        dc = entry.dc_from_ac(pac, dc_voltage_v)
        delivered = float(np.sum(pac))
        drawn = float(np.sum(dc))
        return delivered / drawn if drawn > 0 else 0.0

    def best_for(
        self,
        required_kw: float,
        *,
        headroom: float = 1.1,
        duty_profile_w: np.ndarray | None = None,
    ) -> SandiaPCS:
        """Select a converter for a duty, by realized efficiency.

        Pass ``duty_profile_w`` - a dispatch, a year of AC setpoints, or any
        representative sample - and the selection is made on energy-weighted
        efficiency over that profile. That is the criterion that corresponds
        to revenue.

        Without a profile the selection falls back to efficiency at
        ``required_kw``, which is better than ranking on the headline CEC
        figure but still a single point. **It does not reliably pick the
        smallest adequate unit**, and should not be expected to: the Sandia
        curve peaks near half load, so a half-loaded large converter can
        genuinely beat a nearly-full small one on efficiency alone. Capital
        cost, which would settle the question, is not modelled here.

        ``headroom`` is the spare capacity required above the duty point.
        1.1 is normal practice: it keeps the converter off its rating, where
        efficiency is falling and thermal derating begins.
        """
        if required_kw <= 0:
            raise ValueError("required_kw must be positive")
        needed_w = required_kw * 1e3 * headroom
        candidates = [p for p in self.pcs.values() if p.paco_w >= needed_w]
        if not candidates:
            raise ValueError(
                f"no PCS in the library reaches {needed_w / 1e3:.0f} kW; "
                f"the largest is {max(p.paco_w for p in self.pcs.values()) / 1e3:.0f} kW"
            )

        if duty_profile_w is not None:
            profile = np.asarray(duty_profile_w, dtype=float)
            return max(candidates, key=lambda p: self.energy_weighted_efficiency(p, profile))

        def efficiency_at_duty(p: SandiaPCS) -> float:
            dc = float(p.dc_from_ac(required_kw * 1e3))
            return (required_kw * 1e3) / dc if dc > 0 else 0.0

        return max(candidates, key=efficiency_at_duty)

    def describe(self) -> str:
        lines = [f"EquipmentDatabase: {len(self.pcs)} power conversion systems"]
        if self.rejected_on_load:
            lines.append(f"  {self.rejected_on_load} entries rejected on load as unphysical")
        for p in sorted(self.pcs.values(), key=lambda q: q.paco_w):
            lines.append(
                f"  {p.paco_w / 1e3:>7.0f} kW  CEC {100 * p.cec_weighted_efficiency():5.2f}%  "
                f"{p.provenance:<18} {p.name}"
            )
        return "\n".join(lines)


_DEFAULT: EquipmentDatabase | None = None


def default_database() -> EquipmentDatabase:
    """The bundled library, loaded once."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = EquipmentDatabase.bundled()
    return _DEFAULT
