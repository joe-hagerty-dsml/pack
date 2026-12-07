"""The telemetry contract: what a signal is, and what it is allowed to be.

Everything in this package consumes telemetry, so this module is where the
assumptions get stated once instead of being re-invented, differently, in
each diagnostic.

Three things are load-bearing.

**Units are part of the type.** A monitoring platform that accepts a bare
array has no way to tell amps from kiloamps, and the failure mode is not a
crash - it is a resistance estimate three orders of magnitude wrong, reported
with confidence. :class:`Signal` carries the unit and the physically
admissible range, and :class:`TelemetryFrame` checks against them on
construction.

**Quality is not a boolean.** SCADA delivers values that are good, stale,
substituted by the historian, clamped at a sensor rail, or simply missing,
and these need different handling: a stale value should not be differentiated,
a substituted one should not be used to fit a model, and a clamped one is
evidence about the sensor rather than the battery. :class:`Quality` follows
the OPC-UA tri-state with the sub-statuses that actually change behavior.

**Reported is not sampled.** Industrial historians store on *deadband* - a
point is written only when it moves more than some threshold, or when a
maximum interval elapses. The series that comes back is therefore irregular,
and the correct reconstruction between samples is a zero-order hold, not
interpolation. Interpolating a deadband series invents ramps that never
happened and smears every edge the diagnostics are looking for. See
:func:`TelemetryFrame.resample`.

References
----------
IEC 61850-7-420:2021, *Communication networks and systems for power utility
automation - Part 7-420: Basic communication structure - Distributed energy
resources and distribution automation logical nodes*.

OPC Foundation, *OPC Unified Architecture Part 4: Services* - StatusCode
semantics.

IEEE 1815-2012 (DNP3), *Standard for Electric Power Systems Communications*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
from typing import Literal

import numpy as np

__all__ = [
    "Quality",
    "Signal",
    "SIGNALS",
    "signal",
    "TelemetryFrame",
    "PointName",
]


class Quality(IntFlag):
    """Per-sample quality, as a flag set rather than a single state.

    A sample can be several of these at once - stale *and* substituted is
    common when a historian fills a comms outage - so they compose.
    """

    GOOD = 0
    """Nothing is wrong with this sample."""

    MISSING = 1
    """No value was reported. Distinct from zero, which is a measurement."""

    STALE = 2
    """The value repeated beyond the point's maximum reporting interval, so
    it is a held value rather than a fresh measurement. Differentiating a
    stale run produces a spurious zero derivative; integrating it is fine."""

    SUBSTITUTED = 4
    """Written by the historian or an operator rather than measured. Must
    never be used to fit a model - it is, by construction, whatever the
    person filling the gap thought was reasonable."""

    CLAMPED = 8
    """At or outside the sensor's range. Evidence about the instrument, not
    about the battery, and the true value is unbounded on that side."""

    OUT_OF_RANGE = 16
    """Outside what the physics allows for this signal. Almost always a unit
    or scaling error upstream."""

    COMMS_LOST = 32
    """The device was unreachable. Different from MISSING in that the whole
    device is gone, so sibling points are missing too and a cross-sectional
    comparison at this timestamp is meaningless."""

    @property
    def usable(self) -> bool:
        """Whether a sample may be used to fit or to score.

        Stale values are usable for integration and excluded from fitting by
        the callers that care; the hard exclusions are the ones where the
        number is not a measurement at all.
        """
        return not bool(self & (Quality.MISSING | Quality.SUBSTITUTED | Quality.COMMS_LOST))


Domain = Literal["electrical", "thermal", "state", "status", "environmental"]


@dataclass(frozen=True)
class Signal:
    """A measurand: what it is, its unit, and what values are possible.

    ``valid_range`` is a *physical* bound, not an operating bound. A cell
    voltage of 4.9 V is outside the physics for LFP and means a scaling
    error; a cell voltage of 3.70 V is merely above the operating limit and
    is a real, important measurement that must not be discarded.
    """

    key: str
    unit: str
    domain: Domain
    valid_range: tuple[float, float]
    description: str
    per: Literal["site", "enclosure", "rack", "module", "cell"] = "site"
    cumulative: bool = False
    """True for counters that only increase. These roll over, and the rollover
    is a step of the counter's modulus rather than a dispatch event."""

    def validate(self, values: np.ndarray) -> np.ndarray:
        """Quality flags from the physical range alone.

        Deliberately the weakest possible check: it catches scaling errors
        and sensor rails, and says nothing about whether the battery is
        behaving.
        """
        v = np.asarray(values, dtype=float)
        flags = np.zeros(v.shape, dtype=np.int64)
        flags |= np.where(np.isnan(v), int(Quality.MISSING), 0)
        lo, hi = self.valid_range
        with np.errstate(invalid="ignore"):
            flags |= np.where((v < lo) | (v > hi), int(Quality.OUT_OF_RANGE), 0)
        return flags


def _s(*args, **kw) -> Signal:
    return Signal(*args, **kw)


SIGNALS: dict[str, Signal] = {
    sig.key: sig
    for sig in (
        # --- cell level -------------------------------------------------
        _s(
            "cell_voltage",
            "V",
            "electrical",
            (0.0, 5.0),
            "Terminal voltage of a single cell",
            per="cell",
        ),
        _s(
            "cell_temperature",
            "degC",
            "thermal",
            (-40.0, 120.0),
            "Cell surface temperature, usually at the tab or can face",
            per="cell",
        ),
        _s(
            "cell_soc",
            "fraction",
            "state",
            (0.0, 1.0),
            "BMS-reported per-cell state of charge",
            per="cell",
        ),
        # --- module level -----------------------------------------------
        _s(
            "module_temperature",
            "degC",
            "thermal",
            (-40.0, 120.0),
            "Module temperature, typically the hottest of several sensors",
            per="module",
        ),
        _s(
            "module_voltage",
            "V",
            "electrical",
            (0.0, 1000.0),
            "Series sum across a module",
            per="module",
        ),
        # --- rack level -------------------------------------------------
        _s(
            "rack_voltage",
            "V",
            "electrical",
            (0.0, 2000.0),
            "DC bus voltage at the rack terminals",
            per="rack",
        ),
        _s(
            "rack_current",
            "A",
            "electrical",
            (-5000.0, 5000.0),
            "Rack current, positive on discharge",
            per="rack",
        ),
        _s("rack_soc", "fraction", "state", (0.0, 1.0), "BMS rack state of charge", per="rack"),
        _s(
            "rack_soh",
            "fraction",
            "state",
            (0.0, 1.5),
            "BMS rack state of health, capacity basis",
            per="rack",
        ),
        _s(
            "rack_contactor_closed",
            "bool",
            "status",
            (0.0, 1.0),
            "Main contactor position feedback",
            per="rack",
        ),
        _s(
            "rack_insulation_resistance",
            "ohm_per_volt",
            "electrical",
            (0.0, 1e7),
            "Isolation monitor reading, the leading indicator of moisture ingress",
            per="rack",
        ),
        # --- enclosure / system -----------------------------------------
        _s(
            "dc_power",
            "kW",
            "electrical",
            (-1e5, 1e5),
            "DC-side power, positive on discharge",
            per="enclosure",
        ),
        _s(
            "ac_power",
            "kW",
            "electrical",
            (-1e5, 1e5),
            "AC power at the point of connection, positive on export",
        ),
        _s(
            "ac_reactive_power",
            "kvar",
            "electrical",
            (-1e5, 1e5),
            "Reactive power, positive when exporting vars",
        ),
        _s("ac_voltage", "V", "electrical", (0.0, 1e6), "AC line voltage"),
        _s("ac_frequency", "Hz", "electrical", (40.0, 70.0), "System frequency"),
        _s(
            "aux_power",
            "kW",
            "electrical",
            (-1e4, 1e4),
            "Auxiliary load: thermal management, controls, fire system",
        ),
        _s(
            "coolant_supply_temperature",
            "degC",
            "thermal",
            (-40.0, 90.0),
            "Liquid loop supply temperature",
            per="enclosure",
        ),
        _s(
            "coolant_return_temperature",
            "degC",
            "thermal",
            (-40.0, 90.0),
            "Liquid loop return temperature",
            per="enclosure",
        ),
        _s(
            "coolant_flow",
            "lpm",
            "thermal",
            (0.0, 1000.0),
            "Coolant volumetric flow",
            per="enclosure",
        ),
        _s(
            "hvac_power",
            "kW",
            "electrical",
            (0.0, 1e4),
            "Thermal management electrical draw",
            per="enclosure",
        ),
        _s(
            "ambient_temperature",
            "degC",
            "environmental",
            (-60.0, 70.0),
            "Outside air temperature at the site",
        ),
        _s("humidity", "fraction", "environmental", (0.0, 1.0), "Relative humidity"),
        # --- cumulative counters ----------------------------------------
        _s(
            "energy_charged",
            "kWh",
            "electrical",
            (0.0, 1e12),
            "Lifetime charged energy counter",
            cumulative=True,
        ),
        _s(
            "energy_discharged",
            "kWh",
            "electrical",
            (0.0, 1e12),
            "Lifetime discharged energy counter",
            cumulative=True,
        ),
    )
}


def signal(key: str) -> Signal:
    """Look up a signal definition.

    >>> signal("cell_voltage").unit
    'V'
    """
    try:
        return SIGNALS[key]
    except KeyError:
        raise KeyError(
            f"unknown signal {key!r}; {len(SIGNALS)} are defined, see pack.telemetry.SIGNALS"
        ) from None


@dataclass(frozen=True)
class PointName:
    """A structured SCADA tag.

    Flat tag strings are how the data arrives and a poor way to work: every
    consumer ends up with its own regular expression, and they disagree at
    the edges. Parsing once into a structure means a cell-level diagnostic
    can ask "which rack is this in" without string surgery.

    >>> p = PointName.parse("SITE1.ENC02.RACK07.MOD03.CELL118.cell_voltage")
    >>> p.rack, p.signal_key
    (7, 'cell_voltage')
    >>> p.parent("rack").as_tag()
    'SITE1.ENC02.RACK07'
    """

    site: str
    signal_key: str
    enclosure: int | None = None
    rack: int | None = None
    module: int | None = None
    cell: int | None = None

    _PREFIX = {"enclosure": "ENC", "rack": "RACK", "module": "MOD", "cell": "CELL"}

    @classmethod
    def parse(cls, tag: str) -> PointName:
        parts = tag.split(".")
        if len(parts) < 2:
            raise ValueError(f"tag {tag!r} needs at least a site and a signal")
        site, signal_key = parts[0], parts[-1]
        levels: dict[str, int | None] = {k: None for k in cls._PREFIX}
        for token in parts[1:-1]:
            for level, prefix in cls._PREFIX.items():
                if token.startswith(prefix) and token[len(prefix) :].isdigit():
                    levels[level] = int(token[len(prefix) :])
                    break
            else:
                raise ValueError(
                    f"tag {tag!r} has an unrecognised level token {token!r}; "
                    f"expected one of {sorted(cls._PREFIX.values())} followed by digits"
                )
        if signal_key not in SIGNALS:
            raise KeyError(f"tag {tag!r} ends in unknown signal {signal_key!r}")
        return cls(site=site, signal_key=signal_key, **levels)

    def as_tag(self) -> str:
        parts = [self.site]
        for level, prefix in self._PREFIX.items():
            index = getattr(self, level)
            if index is not None:
                parts.append(f"{prefix}{index:02d}")
        if self.signal_key:
            parts.append(self.signal_key)
        return ".".join(parts)

    def parent(self, level: Literal["site", "enclosure", "rack", "module"]) -> PointName:
        """The containing object at ``level``, with no signal attached."""
        order = ["site", "enclosure", "rack", "module", "cell"]
        if level not in order[:-1]:
            raise ValueError(f"level must be one of {order[:-1]}, got {level!r}")
        keep = order[: order.index(level) + 1]
        return PointName(
            site=self.site,
            signal_key="",
            **{k: (getattr(self, k) if k in keep else None) for k in self._PREFIX},
        )


@dataclass
class TelemetryFrame:
    """Time-indexed, multi-channel telemetry with units and quality.

    Parameters
    ----------
    time_s:
        Monotonic timestamps in seconds. Strictly increasing - duplicated
        timestamps are rejected rather than silently kept, because a
        historian emitting two values for one instant means a merge went
        wrong upstream and every integral computed afterwards is wrong by
        whatever the duplicate contributed.
    values:
        ``(n_samples, n_channels)``.
    channels:
        Tag strings, one per column.
    quality:
        ``(n_samples, n_channels)`` of :class:`Quality` flags. Derived from
        the physical range when not supplied.
    """

    time_s: np.ndarray
    values: np.ndarray
    channels: list[str]
    quality: np.ndarray | None = None
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float).ravel()
        self.values = np.atleast_2d(np.asarray(self.values, dtype=float))
        if self.values.shape[0] != self.time_s.size and self.values.shape[1] == self.time_s.size:
            self.values = self.values.T
        n, k = self.values.shape

        if self.time_s.size != n:
            raise ValueError(f"{self.time_s.size} timestamps against {n} rows of values")
        if len(self.channels) != k:
            raise ValueError(f"{len(self.channels)} channel names against {k} columns")
        if n > 1 and np.any(np.diff(self.time_s) <= 0):
            bad = int(np.argmin(np.diff(self.time_s)))
            raise ValueError(
                f"timestamps must strictly increase; they do not at index {bad} "
                f"({self.time_s[bad]:.3f} -> {self.time_s[bad + 1]:.3f}). Duplicated "
                "timestamps usually mean two historian streams were merged without "
                "deduplication, which corrupts every integral downstream."
            )

        self._parsed = [PointName.parse(c) for c in self.channels]
        if self.quality is None:
            flags = np.zeros((n, k), dtype=np.int64)
            for j, p in enumerate(self._parsed):
                flags[:, j] = signal(p.signal_key).validate(self.values[:, j])
            self.quality = flags
        else:
            self.quality = np.asarray(self.quality, dtype=np.int64)
            if self.quality.shape != self.values.shape:
                raise ValueError("quality must have the same shape as values")

    # ------------------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.values.shape[1])

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1] - self.time_s[0]) if self.n_samples > 1 else 0.0

    def units(self) -> dict[str, str]:
        return {
            c: signal(p.signal_key).unit for c, p in zip(self.channels, self._parsed, strict=True)
        }

    def index_of(self, tag: str) -> int:
        try:
            return self.channels.index(tag)
        except ValueError:
            raise KeyError(f"no channel {tag!r} in this frame") from None

    def __getitem__(self, tag: str) -> np.ndarray:
        return self.values[:, self.index_of(tag)]

    def select(self, signal_key: str) -> TelemetryFrame:
        """Every channel carrying one measurand, in tag order.

        The workhorse accessor: ``frame.select("cell_voltage")`` gives the
        whole cell population at once, which is what imbalance diagnostics
        need and what a per-tag loop makes needlessly slow.
        """
        cols = [j for j, p in enumerate(self._parsed) if p.signal_key == signal_key]
        if not cols:
            raise KeyError(f"no channels carry {signal_key!r} in this frame")
        return TelemetryFrame(
            time_s=self.time_s,
            values=self.values[:, cols],
            channels=[self.channels[j] for j in cols],
            quality=self.quality[:, cols],
            meta=dict(self.meta),
        )

    def mask(self, *, require: Quality = Quality.GOOD) -> np.ndarray:
        """Boolean mask of samples usable for fitting.

        ``require=Quality.GOOD`` keeps only unflagged samples. Pass a flag to
        tolerate it: ``require=Quality.STALE`` keeps stale values, which is
        correct when integrating and wrong when differentiating.
        """
        tolerated = int(require)
        return (self.quality & ~tolerated) == 0

    def quality_report(self) -> dict[str, float]:
        """Share of samples carrying each flag, over the whole frame."""
        total = self.quality.size
        out = {}
        for flag in Quality:
            if flag is Quality.GOOD:
                continue
            out[flag.name] = float(np.count_nonzero(self.quality & int(flag)) / total)
        out["GOOD"] = float(np.count_nonzero(self.quality == 0) / total)
        return out

    # ------------------------------------------------------------------
    def resample(self, period_s: float, *, how: str = "hold") -> TelemetryFrame:
        """Put the frame on a regular grid.

        Parameters
        ----------
        how:
            ``"hold"`` - zero-order hold, the correct reconstruction for a
            deadband-reported point and the default.
            ``"linear"`` - linear interpolation. **Only** correct for a point
            that is genuinely sampled at a fixed rate and arrived irregularly
            through a lossy transport.

        Why the default is a hold, in one sentence: a historian writes a
        point when it moves past the deadband, so between two writes the
        value is *known to have stayed inside the band*, and drawing a ramp
        there invents a transition that the deadband has already told you did
        not happen.
        """
        if period_s <= 0:
            raise ValueError("period_s must be positive")
        if how not in ("hold", "linear"):
            raise ValueError("how must be 'hold' or 'linear'")
        if self.n_samples < 2:
            raise ValueError("resampling needs at least two samples")

        # Build the grid from a step count off the start, not by walking
        # np.arange across absolute timestamps. SCADA time is seconds since
        # the epoch, where the float64 spacing is around 2e-7 s, so an
        # absolute endpoint guard of 1e-9 is not representable and vanishes:
        # the previous form returned ten samples for a ten-second window at
        # epoch scale and eleven for the same window based at zero. Whether
        # the last sample survived depended on the time origin rather than on
        # the data. The tolerance here is on the step *count*, so it is
        # scale-free.
        span = float(self.time_s[-1] - self.time_s[0])
        steps = int(np.floor(span / period_s + 1e-9)) + 1
        grid = self.time_s[0] + np.arange(steps) * period_s
        out = np.empty((grid.size, self.n_channels))
        qual = np.zeros((grid.size, self.n_channels), dtype=np.int64)

        idx = np.searchsorted(self.time_s, grid, side="right") - 1
        idx = np.clip(idx, 0, self.n_samples - 1)
        for j in range(self.n_channels):
            if how == "linear":
                out[:, j] = np.interp(grid, self.time_s, self.values[:, j])
                qual[:, j] = self.quality[idx, j]
            else:
                out[:, j] = self.values[idx, j]
                qual[:, j] = self.quality[idx, j]
                # A held sample older than the grid step is, by definition,
                # stale at the point it is read.
                held_for = grid - self.time_s[idx]
                qual[:, j] |= np.where(held_for > period_s, int(Quality.STALE), 0)

        return TelemetryFrame(
            time_s=grid,
            values=out,
            channels=list(self.channels),
            quality=qual,
            meta={**self.meta, "resampled_s": period_s, "reconstruction": how},
        )

    def describe(self) -> str:
        q = self.quality_report()
        by_signal: dict[str, int] = {}
        for p in self._parsed:
            by_signal[p.signal_key] = by_signal.get(p.signal_key, 0) + 1
        lines = [
            f"TelemetryFrame: {self.n_samples:,} samples x {self.n_channels:,} channels, "
            f"{self.duration_s / 3600:.2f} h",
            f"  cadence       {np.median(np.diff(self.time_s)):.2f} s median"
            if self.n_samples > 1
            else "  cadence       n/a",
            f"  good          {100 * q['GOOD']:.2f}% of samples",
        ]
        flagged = {k: v for k, v in q.items() if k != "GOOD" and v > 0}
        for name, share in sorted(flagged.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {name.lower():<13} {100 * share:.2f}%")
        lines.append(
            "  signals       " + ", ".join(f"{k} x{v}" for k, v in sorted(by_signal.items()))
        )
        return "\n".join(lines)
