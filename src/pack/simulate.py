r"""A site simulator with injectable faults.

Predictive maintenance is a supervised problem without labels. Real fleets
produce years of telemetry and a handful of failures, almost none of them
annotated with onset time, and nobody will let a researcher induce a thermal
runaway to get a positive example. So every detector in this package is
developed and validated against simulated faults with known onset, known
severity and known ground truth, and the simulator is therefore not a
convenience - it is the measurement instrument for everything else.

What it models, in the order the physics runs each step:

1. **Per-cell state.** Every cell carries its own capacity, resistance,
   state of charge, temperature and hysteresis state. Manufacturing spread
   is applied at construction, because a pack of identical cells cannot
   reproduce the imbalance behavior that most diagnostics key on.
2. **Current sharing.** Cells in series carry the same current; parallel
   strings do not. Racks sharing a DC bus divide current by conductance, so
   a rack with elevated resistance takes less current, ages more slowly, and
   drifts in state of charge relative to its neighbours - a real and
   frequently misdiagnosed effect.
3. **Conversion.** The Sandia PCS model maps the AC setpoint to DC, with
   auxiliary load and self-consumption, so round-trip efficiency emerges
   rather than being assumed.
4. **Thermal.** Bernardi heat generation per cell into a lumped node with a
   position-dependent coolant coupling, so a rack has a temperature gradient
   along the coolant path like a real one.
5. **Ageing.** Capacity fade and resistance rise accumulate per cell from
   its own temperature and throughput history, so cells at the hot end of a
   rack genuinely age faster.
6. **Instrumentation.** Quantization, noise, deadband reporting, sensor
   drift and comms dropouts are applied last, because what a diagnostic sees
   is never the state - it is the state after the measurement chain has had
   its way with it.

The faults in :class:`FaultKind` are the ones that actually occur and that
telemetry can in principle reveal. Each is parameterized by onset, ramp and
severity, so a detector can be scored on how early it fires rather than only
on whether it fires.

References
----------
Dubarry, M., Baure, G., & Devie, A. (2018). Durability and reliability of EV
batteries under electric utility grid operations. *Journal of the
Electrochemical Society*, 165(5), A773-A783.

Feng, X., et al. (2018). Thermal runaway mechanism of lithium ion battery for
electric vehicles: A review. *Energy Storage Materials*, 10, 246-267.

Sandia National Laboratories (2021). *Energy Storage System Failure Incident
Database* - the taxonomy of what actually goes wrong in the field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from pack.equipment import SandiaPCS, default_database
from pack.physics.degradation import GAS_CONSTANT, DegradationModel
from pack.physics.ecm import ECMParameters
from pack.physics.ocv import OCVCurve, ocv_for
from pack.physics.thermal import bernardi_heat
from pack.sku import BatterySKU, get_sku
from pack.telemetry import Quality, TelemetryFrame

_REFERENCE_T_K = 298.15
"""25 C, the reference condition the degradation coefficients are quoted at."""

__all__ = [
    "FaultKind",
    "Fault",
    "ManufacturingSpread",
    "Instrumentation",
    "SiteSimulator",
    "SimulationResult",
]


class FaultKind(StrEnum):
    """Degradation and failure modes that telemetry can reveal.

    Each is something that happens in real installations and that has a
    signature in data a SCADA historian already collects. Modes with no
    telemetric signature - a loose bolt that has not yet heated, a gas
    sensor failure - are deliberately absent, because simulating them would
    imply a detector that cannot exist.
    """

    CELL_RESISTANCE_GROWTH = "cell_resistance_growth"
    """A cell's ohmic resistance rises. Weld fatigue, terminal corrosion,
    electrolyte depletion. Shows as a voltage that sags further under load
    than its neighbours, and as local heating."""

    CELL_CAPACITY_FADE = "cell_capacity_fade"
    """A cell ages faster than the pack. Shows as state-of-charge divergence
    that grows over cycles and as the cell hitting voltage limits first,
    which then constrains the whole rack."""

    CELL_SELF_DISCHARGE = "cell_self_discharge"
    """A soft internal short. The most consequential fault here: it is a
    precursor to thermal runaway, and it is nearly invisible under load
    because the leakage current is small against the operating current. It
    shows up during *rest*, as a cell whose voltage falls when nothing is
    happening."""

    THERMAL_SENSOR_DRIFT = "thermal_sensor_drift"
    """A temperature sensor reads progressively wrong. An instrument fault,
    not a battery fault, and distinguishing the two is most of the work -
    a drifting sensor and a genuinely heating cell look identical in a
    single channel."""

    THERMAL_SENSOR_STUCK = "thermal_sensor_stuck"
    """A sensor freezes at its last value. Trivial to detect if you look for
    it and invisible to any threshold alarm, which is why it can persist for
    months."""

    COOLANT_DEGRADATION = "coolant_degradation"
    """Loss of cooling conductance: fouled exchanger, failing pump, blocked
    filter. The control system compensates by working harder, so the pack
    temperature barely moves and the symptom is in the auxiliary load and
    the thermal time constant, not in the temperature."""

    CONTACTOR_RESISTANCE = "contactor_resistance"
    """A rack's main contactor develops resistance from arcing. Shows as a
    rack-level voltage offset under load that scales with current."""

    VOLTAGE_SENSE_OFFSET = "voltage_sense_offset"
    """A sense wire develops a constant offset. Mimics imbalance exactly,
    and the discriminator is that it does not vary with current or state of
    charge."""

    BALANCING_FAILURE = "balancing_failure"
    """The BMS stops balancing a module. Divergence accumulates slowly and
    only during the part of the cycle where balancing would have acted."""


@dataclass(frozen=True)
class Fault:
    """An injected fault with known onset, ramp and severity.

    Parameters
    ----------
    kind:
        See :class:`FaultKind`.
    onset_s:
        When it begins.
    severity:
        Scale, interpreted per kind: a multiplier on resistance, a fraction
        of capacity, a leakage current in amps, a drift in kelvin per day, a
        fractional loss of conductance.
    ramp_s:
        Time over which severity develops linearly from zero. Zero means a
        step. Most real faults ramp, and a detector tuned on steps will be
        late on everything.
    rack, module, cell:
        Which object. ``None`` means all at that level.
    """

    kind: FaultKind
    onset_s: float
    severity: float
    ramp_s: float = 0.0
    rack: int | None = None
    module: int | None = None
    cell: int | None = None

    def __post_init__(self) -> None:
        if self.onset_s < 0:
            raise ValueError("onset_s cannot be negative")
        if self.ramp_s < 0:
            raise ValueError("ramp_s cannot be negative")

    def progress(self, time_s: np.ndarray | float) -> np.ndarray:
        """Severity multiplier in ``[0, 1]`` at each time."""
        t = np.asarray(time_s, dtype=float)
        if self.ramp_s <= 0:
            return (t >= self.onset_s).astype(float)
        return np.clip((t - self.onset_s) / self.ramp_s, 0.0, 1.0)


@dataclass(frozen=True)
class ManufacturingSpread:
    """Cell-to-cell variation as built.

    A pack of identical cells is not a simplification, it is a different
    system: balancing never acts, imbalance diagnostics have nothing to key
    on, and the weakest-cell constraint that limits real rack capacity does
    not exist. Grade-A cells are typically binned to about 2% on capacity
    and considerably looser on resistance.
    """

    capacity_cv: float = 0.015
    resistance_cv: float = 0.06
    soc_initial_cv: float = 0.01
    thermal_coupling_cv: float = 0.08

    def __post_init__(self) -> None:
        for name in ("capacity_cv", "resistance_cv", "soc_initial_cv", "thermal_coupling_cv"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True)
class Instrumentation:
    """What the measurement chain does to the state before anyone sees it.

    Every value here degrades the signal, and together they set the floor on
    what any diagnostic can achieve. A detector developed against clean
    simulated state and deployed against this will not survive contact.
    """

    voltage_lsb_v: float = 0.001
    """Quantization step of the cell voltage ADC. 1 mV is typical and is
    coarse against the LFP plateau - see :mod:`pack.physics.ocv`."""
    voltage_noise_v: float = 0.0008
    temperature_lsb_c: float = 0.1
    temperature_noise_c: float = 0.15
    current_noise_a: float = 0.5
    voltage_deadband_v: float = 0.002
    """Historian deadband. Values are reported only when they move this far,
    which is why the archive is irregular and why a zero-order hold is the
    correct reconstruction."""
    temperature_deadband_c: float = 0.2
    max_report_interval_s: float = 300.0
    comms_dropout_rate: float = 0.0005
    """Probability per sample that a rack's whole telemetry block is lost."""
    dropout_mean_duration_s: float = 120.0


def _deadband_report(
    values: np.ndarray, time_s: np.ndarray, deadband: float, max_interval_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Replay a signal the way a historian with a deadband archives it.

    A point is written when it has moved ``deadband`` from the last written
    value, or when ``max_interval_s`` has elapsed since the last write.
    Between writes the archive holds the previous value - which is why a
    zero-order hold is the correct reconstruction and interpolation invents
    ramps the deadband has already ruled out. See
    :meth:`pack.telemetry.TelemetryFrame.resample`.

    Non-finite samples always write, so a dropout is not hidden behind a held
    value.

    Returns ``(reported, held)``: the archived series, and a mask of the
    samples that are a held value rather than a fresh measurement.
    """
    n = values.size
    held = np.zeros(n, dtype=bool)
    if deadband <= 0 or n == 0:
        return values, held

    out = np.empty(n)
    last = values[0]
    last_t = time_s[0]
    out[0] = last
    for i in range(1, n):
        v = values[i]
        fresh = (
            not np.isfinite(v)
            or not np.isfinite(last)
            or abs(v - last) >= deadband
            or (time_s[i] - last_t) >= max_interval_s
        )
        if fresh:
            last, last_t = v, time_s[i]
        else:
            held[i] = True
        out[i] = last
    return out, held


@dataclass
class SimulationResult:
    """Ground truth and the telemetry a monitoring system would receive.

    The pairing is the point: every diagnostic can be scored against the
    state that produced the data rather than against another model's
    opinion of it.
    """

    time_s: np.ndarray
    telemetry: TelemetryFrame
    cell_voltage: np.ndarray
    """``(n_steps, n_cells)`` true terminal voltage."""
    cell_soc: np.ndarray
    cell_temperature_c: np.ndarray
    cell_capacity_ah: np.ndarray
    """``(n_steps, n_cells)`` true remaining capacity, for scoring state-of-
    health estimators against truth."""
    cell_resistance_ohm: np.ndarray
    rack_current_a: np.ndarray
    ac_power_w: np.ndarray
    dc_power_w: np.ndarray
    aux_power_w: np.ndarray
    faults: list[Fault] = field(default_factory=list)
    sku: BatterySKU | None = None

    @property
    def n_cells(self) -> int:
        return int(self.cell_voltage.shape[1])

    def stored_energy_change_wh(self) -> float:
        """Change in stored DC energy from the first step to the last.

        Positive means the window ended fuller than it started.
        """
        start = float(np.sum(self.cell_soc[0] * self.cell_capacity_ah[0]))
        end = float(np.sum(self.cell_soc[-1] * self.cell_capacity_ah[-1]))
        nominal_v = float(self.sku.cell.nominal_v) if self.sku else 3.2
        return (end - start) * nominal_v

    def round_trip_efficiency(self, *, tolerance: float = 0.02) -> float:
        """AC-to-AC round trip, auxiliary load included and inventory netted.

        Two boundaries are easy to get wrong, and both flatter the result.

        **Auxiliary load belongs inside.** Thermal management runs whether
        or not the battery is cycling, and on a hot site it is several
        percent of throughput. A DC-to-DC figure omits conversion as well
        and is typically three points higher than anything the meter sees.

        **The window must close.** Efficiency measured over an interval that
        ends at a different state of charge is not an efficiency - it is a
        measurement of inventory change. A window that starts half full and
        ends empty reports well over 100%, which is how this method first
        returned 145%. The stored-energy change is netted into the
        denominator here, and when the correction exceeds ``tolerance`` of
        throughput the result is returned as ``nan`` rather than as a
        plausible-looking number, because at that point the measurement is
        dominated by the thing it is supposed to exclude.

        Pass ``tolerance=float("inf")`` to force a value out of an unclosed
        window, having understood what it means.
        """
        dt = float(np.median(np.diff(self.time_s)))
        out = float(np.sum(np.maximum(self.ac_power_w, 0.0)) * dt) / 3600.0
        into = float(np.sum(np.maximum(-self.ac_power_w, 0.0)) * dt) / 3600.0
        aux = float(np.sum(self.aux_power_w) * dt) / 3600.0
        inventory = self.stored_energy_change_wh()

        throughput = max(out, into)
        if throughput <= 0:
            return float("nan")
        if abs(inventory) > tolerance * throughput:
            return float("nan")

        denominator = into + aux - inventory
        return out / denominator if denominator > 0 else float("nan")

    def _rte_line(self) -> str:
        rte = self.round_trip_efficiency()
        if np.isnan(rte):
            dt = float(np.median(np.diff(self.time_s)))
            out = float(np.sum(np.maximum(self.ac_power_w, 0.0)) * dt) / 3600.0
            drift = self.stored_energy_change_wh()
            pct = 100 * abs(drift) / out if out > 0 else float("inf")
            return (
                f"  round trip    not measurable: the window ends "
                f"{drift / 1e3:+.2f} kWh from where it started, "
                f"{pct:.0f}% of throughput"
            )
        return f"  round trip    {100 * rte:.2f}% AC-AC including auxiliary"

    def describe(self) -> str:
        hours = (self.time_s[-1] - self.time_s[0]) / 3600.0
        # Normalize each cell against its own beginning-of-life capacity.
        # Dividing the worst final capacity by the best initial one reports
        # the manufacturing spread as if it were fade - on a fresh pack with
        # 1.5% binning that reads as 10% degradation on day one.
        retention = self.cell_capacity_ah[-1] / self.cell_capacity_ah[0]
        lo_cap, hi_cap = float(retention.min()), float(retention.max())
        lines = [
            f"SimulationResult: {hours:.1f} h, {len(self.time_s):,} steps, {self.n_cells:,} cells",
            self._rte_line(),
            f"  cell voltage  {self.cell_voltage.min():.3f} - {self.cell_voltage.max():.3f} V",
            f"  cell temp     {self.cell_temperature_c.min():.1f} - "
            f"{self.cell_temperature_c.max():.1f} C",
            f"  capacity      {100 * lo_cap:.2f}% - {100 * hi_cap:.2f}% of initial",
        ]
        for f in self.faults:
            where = ", ".join(
                f"{k}={getattr(f, k)}"
                for k in ("rack", "module", "cell")
                if getattr(f, k) is not None
            )
            lines.append(
                f"  fault         {f.kind.value} at {f.onset_s / 3600:.1f} h, "
                f"severity {f.severity:g}, ramp {f.ramp_s / 3600:.1f} h"
                + (f" [{where}]" if where else " [all]")
            )
        return "\n".join(lines)


@dataclass
class SiteSimulator:
    """Simulate a BESS site, cell by cell, with faults.

    Parameters
    ----------
    sku:
        Topology and cell specification. Defaults to a 3.7 MWh LFP
        enclosure.
    pcs:
        Power conversion system. Defaults to the smallest library entry that
        carries the SKU's rating with headroom.
    spread, instrumentation:
        Manufacturing variation and the measurement chain.
    coolant_gradient_k:
        Temperature rise from the first to the last module along the coolant
        path at full heat load. Real liquid-cooled racks run 3-6 K end to
        end; air-cooled run considerably more. This is what makes position
        in the rack a predictor of ageing.
    seed:
        Reproducibility.

    Notes
    -----
    Cells are simulated individually and vectorized across the population,
    with time as the only Python loop. A 5,200-cell enclosure over a week at
    one-minute resolution is about 10,000 steps on a 5,200-vector, which is
    seconds. Hourly resolution over twenty years is cheaper still, which is
    what makes the degradation studies practical.
    """

    sku: BatterySKU = field(default_factory=lambda: get_sku("generic_lfp_20ft"))
    pcs: SandiaPCS | None = None
    ocv: OCVCurve | None = None
    ecm: ECMParameters | None = None
    degradation: DegradationModel = field(default_factory=DegradationModel)
    spread: ManufacturingSpread = field(default_factory=ManufacturingSpread)
    instrumentation: Instrumentation = field(default_factory=Instrumentation)
    coolant_gradient_k: float = 4.0
    cell_conductance_w_per_k: float = 1.1
    soc_min: float = 0.05
    soc_max: float = 0.95
    limit_margin_v: float = 0.02
    """How close to the cell's voltage limit the BMS allows before it
    curtails. Real systems hold a margin because the limit must not be
    crossed transiently, and the margin costs usable energy."""
    seed: int = 0

    def __post_init__(self) -> None:
        if self.pcs is None:
            self.pcs = default_database().best_for(self.sku.rated_power_mw * 1e3, headroom=1.0)
        if self.ocv is None:
            self.ocv = ocv_for(self.sku.cell.chemistry)
        if self.ecm is None:
            r0 = self.sku.cell.internal_resistance_ohm
            self.ecm = ECMParameters(r0_ohm=r0, r1_ohm=0.7 * r0, c1_farad=4000.0)
        if self.coolant_gradient_k < 0:
            raise ValueError("coolant_gradient_k cannot be negative")

        t = self.sku.topology
        self._n_cells = t.total_cells
        self._n_racks = t.total_racks
        self._cells_per_rack = t.cells_per_rack
        self._series_per_rack = t.cells_series_per_rack
        self._parallel = t.cells_parallel_per_module

        rng = np.random.default_rng(self.seed)
        s = self.spread
        cell = self.sku.cell
        self._capacity0 = cell.capacity_ah * (
            1.0 + s.capacity_cv * rng.standard_normal(self._n_cells)
        )
        self._resistance0 = cell.internal_resistance_ohm * np.exp(
            s.resistance_cv * rng.standard_normal(self._n_cells)
        )
        self._soc0_offset = s.soc_initial_cv * rng.standard_normal(self._n_cells)

        # Position along the coolant path, 0 at the inlet module and 1 at the
        # outlet. Conductance falls along the path because the coolant has
        # already warmed, which is what produces the gradient.
        per_rack = np.arange(self._cells_per_rack) / max(self._cells_per_rack - 1, 1)
        self._position = np.tile(per_rack, self._n_racks)
        self._conductance = (
            self.cell_conductance_w_per_k
            * (1.0 - 0.45 * self._position)
            * np.exp(s.thermal_coupling_cv * rng.standard_normal(self._n_cells))
        )
        self._rack_of_cell = np.repeat(np.arange(self._n_racks), self._cells_per_rack)
        self._rng = rng

    # ------------------------------------------------------------------
    def _fault_masks(self, faults: list[Fault]) -> list[tuple[Fault, np.ndarray]]:
        """Resolve each fault to the cells it affects."""
        t = self.sku.topology
        module_of_cell = (np.arange(self._n_cells) // t.cells_per_module) % t.modules_per_rack
        index_in_module = np.arange(self._n_cells) % t.cells_per_module
        out = []
        for f in faults:
            mask = np.ones(self._n_cells, dtype=bool)
            if f.rack is not None:
                if not 0 <= f.rack < self._n_racks:
                    raise ValueError(f"rack {f.rack} outside 0..{self._n_racks - 1}")
                mask &= self._rack_of_cell == f.rack
            if f.module is not None:
                mask &= module_of_cell == f.module
            if f.cell is not None:
                mask &= index_in_module == f.cell
            if not mask.any():
                raise ValueError(f"fault {f.kind.value} targets no cells; check the indices")
            out.append((f, mask))
        return out

    # ------------------------------------------------------------------
    def run(
        self,
        ac_power_w: np.ndarray,
        dt_s: float,
        *,
        ambient_c: np.ndarray | float = 25.0,
        soc0: float = 0.5,
        faults: list[Fault] | None = None,
        age_days0: float = 0.0,
    ) -> SimulationResult:
        """Simulate a dispatch.

        Parameters
        ----------
        ac_power_w:
            AC setpoint at the point of connection, **positive on
            discharge**, matching the SCADA convention throughout.
        dt_s:
            Step. One to sixty seconds for diagnostics, 900-3600 s for
            ageing studies.
        ambient_c:
            Scalar or per-step ambient temperature.
        soc0:
            Mean starting state of charge; spread is applied around it.
        faults:
            Injected faults. Empty means a healthy site, which is the
            negative class every detector also needs.
        age_days0:
            Prior age, so a simulation can start from a used asset.
        """
        p_ac = np.asarray(ac_power_w, dtype=float).ravel()
        n = p_ac.size
        if n == 0:
            raise ValueError("ac_power_w must be non-empty")
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        amb = np.broadcast_to(np.asarray(ambient_c, dtype=float), (n,)).astype(float)
        faults = list(faults or [])
        resolved = self._fault_masks(faults)
        time_s = np.arange(n) * dt_s

        nc = self._n_cells
        capacity = self._capacity0.copy()
        resistance = self._resistance0.copy()
        soc = np.clip(soc0 + self._soc0_offset, 0.02, 0.98)
        temp = amb[0] + np.zeros(nc)
        hyst = np.zeros(nc)
        throughput_ah = np.zeros(nc)
        # Arrhenius-weighted elapsed time, in days at the reference
        # temperature. Prior age is seeded at the reference condition because
        # the temperature history before the window is not known; pass
        # ``age_days0=0`` and simulate the history if that matters.
        calendar_equiv_days = np.full(nc, max(age_days0, 0.0))
        conductance = self._conductance.copy()
        sense_offset = np.zeros(nc)
        temp_sensor_bias = np.zeros(nc)
        temp_sensor_frozen = np.zeros(nc, dtype=bool)
        frozen_value = np.zeros(nc)
        leakage_a = np.zeros(nc)

        p_ac_actual = np.zeros(n)
        v_prev = self.ocv(soc) + np.zeros(nc)
        v_hist = np.empty((n, nc))
        soc_hist = np.empty((n, nc))
        t_hist = np.empty((n, nc))
        cap_hist = np.empty((n, nc))
        res_hist = np.empty((n, nc))
        rack_i_hist = np.empty((n, self._n_racks))
        dc_hist = np.empty(n)
        aux_hist = np.empty(n)

        cell_spec = self.sku.cell
        thermal_cap = cell_spec.thermal_capacitance_j_per_k
        aux_base_w = self.sku.aux_load_kw * 1e3
        series = self._series_per_rack
        parallel = self._parallel

        for k in range(n):
            now = time_s[k]

            # ---- apply faults at this instant --------------------------
            res_mult = np.ones(nc)
            cap_mult = np.ones(nc)
            cond_mult = np.ones(nc)
            leakage_a[:] = 0.0
            for f, mask in resolved:
                prog = float(f.progress(now))
                if prog <= 0:
                    continue
                if f.kind is FaultKind.CELL_RESISTANCE_GROWTH:
                    res_mult[mask] *= 1.0 + prog * (f.severity - 1.0)
                elif f.kind is FaultKind.CELL_CAPACITY_FADE:
                    cap_mult[mask] *= 1.0 - prog * f.severity
                elif f.kind is FaultKind.CELL_SELF_DISCHARGE:
                    leakage_a[mask] += prog * f.severity
                elif f.kind is FaultKind.COOLANT_DEGRADATION:
                    cond_mult[mask] *= 1.0 - prog * f.severity
                elif f.kind is FaultKind.CONTACTOR_RESISTANCE:
                    # Series resistance shared over the cells of the rack.
                    res_mult[mask] *= 1.0 + prog * f.severity / max(series, 1)
                elif f.kind is FaultKind.VOLTAGE_SENSE_OFFSET:
                    sense_offset[mask] = prog * f.severity
                elif f.kind is FaultKind.THERMAL_SENSOR_DRIFT:
                    temp_sensor_bias[mask] = prog * f.severity * (now / 86400.0)
                elif f.kind is FaultKind.THERMAL_SENSOR_STUCK:
                    newly = mask & ~temp_sensor_frozen
                    if prog > 0 and newly.any():
                        frozen_value[newly] = temp[newly]
                        temp_sensor_frozen[newly] = True

            effective_res = resistance * res_mult
            effective_cap = np.maximum(capacity * cap_mult, 1e-3)

            # ---- BMS limits ---------------------------------------------
            #
            # A real pack is constrained by its *weakest* cell, not its mean.
            # The first cell to reach a voltage or state-of-charge limit
            # curtails the whole rack, which is why a single degraded cell
            # costs capacity far out of proportion to its own fade, and why
            # a simulator without this produces cells sitting at 2.4 V and a
            # round-trip efficiency that no asset achieves.
            allow_discharge = (soc.min() > self.soc_min) and (
                v_prev.min() > cell_spec.v_min + self.limit_margin_v
            )
            allow_charge = (soc.max() < self.soc_max) and (
                v_prev.max() < cell_spec.v_max - self.limit_margin_v
            )
            requested = p_ac[k]
            if requested > 0 and not allow_discharge:
                requested = 0.0
            elif requested < 0 and not allow_charge:
                requested = 0.0
            p_ac_actual[k] = requested

            # ---- conversion: AC setpoint to DC --------------------------
            stack_v_nominal = series * float(self.ocv(float(np.mean(soc))))
            if requested >= 0:
                p_dc = float(self.pcs.dc_from_ac(requested, stack_v_nominal))
            else:
                p_dc = -float(self.pcs.charge_dc_from_ac(-requested, stack_v_nominal))
            dc_hist[k] = p_dc

            # ---- current sharing between racks by conductance ----------
            rack_res = np.add.reduceat(effective_res, np.arange(0, nc, self._cells_per_rack)) / max(
                parallel, 1
            )
            share = (1.0 / rack_res) / np.sum(1.0 / rack_res)
            if abs(stack_v_nominal) > 1e-9:
                total_i = p_dc / stack_v_nominal
            else:  # pragma: no cover - guarded by OCV being strictly positive
                total_i = 0.0
            # ``share`` already sums to one, so this splits the site current
            # between the racks and nothing further is needed.
            rack_i = total_i * share
            rack_i_hist[k] = rack_i
            cell_i = np.repeat(rack_i, self._cells_per_rack) / max(parallel, 1)

            # ---- electrical --------------------------------------------
            dz = np.abs(cell_i) * dt_s / (effective_cap * 3600.0)
            target = np.where(cell_i > 0, -1.0, 1.0)
            decay_h = np.exp(-120.0 * dz)
            hyst = np.where(dz > 0, hyst * decay_h + target * (1.0 - decay_h), hyst)

            u = self.ocv(soc) + hyst * self.ocv.hysteresis_v
            v = u - cell_i * effective_res
            v_hist[k] = v
            v_prev = v
            soc_hist[k] = soc
            cap_hist[k] = effective_cap
            res_hist[k] = effective_res

            # ---- thermal ------------------------------------------------
            # Signed overpotential, so the irreversible term comes out
            # positive in both directions and the reversible one keeps the
            # sign that makes a cell cool on slow charge. Deferring to
            # bernardi_heat rather than restating it here keeps the one
            # published energy balance in the package in one place.
            overpotential = cell_i * effective_res
            heat = bernardi_heat(cell_i, overpotential, temp, self.ocv.dudt(soc))
            q = heat["total_w"]
            ua = conductance * cond_mult
            equilibrium = amb[k] + q / ua
            temp = equilibrium + (temp - equilibrium) * np.exp(-dt_s * ua / thermal_cap)
            t_hist[k] = temp

            # ---- ageing --------------------------------------------------
            #
            # Both damage terms accumulate; neither is recomputed from the
            # conditions of the moment. For throughput that is obvious. For
            # calendar fade it is the whole point: the law is
            # Q = k A(T) sqrt(t), so the quantity linear in time is
            # Q^2 ~ A(T)^2 t, and integrating A(T)^2 dt is what makes the
            # fade depend on the temperature *history*. Evaluating
            # A(instantaneous T) against total elapsed days instead applies
            # today's weather to the whole life of the asset, and lets
            # capacity *rise* again when the pack cools - which is not
            # something batteries do, and which shows up as a diurnal
            # sawtooth in any state-of-health estimator scored against this.
            throughput_ah += np.abs(cell_i) * dt_s / 3600.0
            arrhenius = np.exp(
                -self.degradation.calendar_activation_j_per_mol
                / GAS_CONSTANT
                * (1.0 / (temp + 273.15) - 1.0 / _REFERENCE_T_K)
            )
            calendar_equiv_days += arrhenius**2 * dt_s / 86400.0
            if k % max(1, int(3600.0 / dt_s)) == 0 or k == n - 1:
                cal = self.degradation.k_calendar * np.sqrt(calendar_equiv_days)
                cyc = self.degradation.k_cycle * np.sqrt(throughput_ah)
                fade = np.sqrt(cal**2 + cyc**2)
                capacity = self._capacity0 * np.clip(1.0 - fade, 0.05, 1.0)
                resistance = self._resistance0 * (
                    1.0 + self.degradation.resistance_rise_per_fade * fade
                )

            # ---- coulomb count, including any leakage -------------------
            eta = np.where(cell_i > 0, 1.0, 0.995)
            soc = np.clip(
                soc - (eta * cell_i + leakage_a) * dt_s / (effective_cap * 3600.0), 0.0, 1.0
            )

            # ---- auxiliary load -----------------------------------------
            thermal_duty = float(np.mean(np.maximum(temp - amb[k], 0.0))) / 10.0
            aux_hist[k] = aux_base_w * (0.55 + 0.45 * np.clip(thermal_duty, 0.0, 2.0)) + (
                self.pcs.pnt_w if abs(p_ac_actual[k]) < 1e-6 else 0.0
            )

        telemetry = self._instrument(
            time_s,
            v_hist,
            t_hist,
            soc_hist,
            rack_i_hist,
            # The *delivered* power, not the requested setpoint. A BMS limit
            # curtails silently, and telemetry carrying the setpoint reports
            # energy that never moved - which makes every efficiency and
            # availability figure derived from the frame disagree with the
            # ground truth beside it.
            p_ac_actual,
            aux_hist,
            amb,
            sense_offset,
            temp_sensor_bias,
            temp_sensor_frozen,
            frozen_value,
        )
        return SimulationResult(
            time_s=time_s,
            telemetry=telemetry,
            cell_voltage=v_hist,
            cell_soc=soc_hist,
            cell_temperature_c=t_hist,
            cell_capacity_ah=cap_hist,
            cell_resistance_ohm=res_hist,
            rack_current_a=rack_i_hist,
            ac_power_w=p_ac_actual,
            dc_power_w=dc_hist,
            aux_power_w=aux_hist,
            faults=faults,
            sku=self.sku,
        )

    # ------------------------------------------------------------------
    def _instrument(
        self,
        time_s,
        v,
        t,
        soc,
        rack_i,
        p_ac,
        aux,
        amb,
        sense_offset,
        temp_bias,
        temp_frozen,
        frozen_value,
    ) -> TelemetryFrame:
        """Apply the measurement chain and assemble a frame.

        One cell per module is instrumented for voltage and one for
        temperature, which is what real BMS hardware does - a sensor per
        cell exists on paper and almost nowhere in the field. The sampling
        is deliberate: it is the reason the hottest cell is never the one
        being measured.
        """
        inst = self.instrumentation
        rng = np.random.default_rng(self.seed + 1)
        topo = self.sku.topology
        n = time_s.size

        # The first cell of each module. Which cell is instrumented matters:
        # a fault on any of the other 51 is invisible in telemetry, and the
        # tag has to say which cell it is rather than which sample it was.
        sampled = np.arange(0, self._n_cells, topo.cells_per_module)
        channels: list[str] = []
        columns: list[np.ndarray] = []
        quality: list[np.ndarray] = []

        for ci in sampled:
            rack = int(self._rack_of_cell[ci])
            module = int((ci // topo.cells_per_module) % topo.modules_per_rack)
            cell_in_module = int(ci % topo.cells_per_module)
            vv = v[:, ci] + sense_offset[ci]
            vv = vv + rng.normal(0.0, inst.voltage_noise_v, n)
            vv = np.round(vv / inst.voltage_lsb_v) * inst.voltage_lsb_v
            vv, v_held = _deadband_report(
                vv, time_s, inst.voltage_deadband_v, inst.max_report_interval_s
            )
            channels.append(
                f"SITE.ENC01.RACK{rack:02d}.MOD{module:02d}.CELL{cell_in_module:03d}.cell_voltage"
            )
            columns.append(vv)
            quality.append(np.where(v_held, int(Quality.STALE), 0).astype(np.int64))

            tt = np.where(temp_frozen[ci], frozen_value[ci], t[:, ci]) + temp_bias[ci]
            tt = tt + rng.normal(0.0, inst.temperature_noise_c, n)
            tt = np.round(tt / inst.temperature_lsb_c) * inst.temperature_lsb_c
            tt, t_held = _deadband_report(
                tt, time_s, inst.temperature_deadband_c, inst.max_report_interval_s
            )
            channels.append(f"SITE.ENC01.RACK{rack:02d}.MOD{module:02d}.module_temperature")
            columns.append(tt)
            q = np.where(t_held, int(Quality.STALE), 0).astype(np.int64)
            if temp_frozen[ci]:
                q |= int(Quality.STALE)
            quality.append(q)

        for r in range(self._n_racks):
            channels.append(f"SITE.ENC01.RACK{r:02d}.rack_current")
            columns.append(rack_i[:, r] + rng.normal(0.0, inst.current_noise_a, n))
            quality.append(np.zeros(n, dtype=np.int64))

        channels += ["SITE.ac_power", "SITE.aux_power", "SITE.ambient_temperature"]
        columns += [p_ac / 1e3, aux / 1e3, amb]
        quality += [np.zeros(n, dtype=np.int64) for _ in range(3)]

        values = np.column_stack(columns)
        qual = np.column_stack(quality)

        # Comms dropouts take a whole rack's block at once, which is what a
        # lost gateway actually does - and which makes a cross-sectional
        # comparison at that timestamp meaningless rather than merely noisy.
        if inst.comms_dropout_rate > 0:
            steps = max(
                1, int(inst.dropout_mean_duration_s / max(np.median(np.diff(time_s)), 1e-9))
            )
            for r in range(self._n_racks):
                cols = [i for i, c in enumerate(channels) if f"RACK{r:02d}" in c]
                if not cols:
                    continue
                starts = np.flatnonzero(rng.random(n) < inst.comms_dropout_rate)
                for s0 in starts:
                    s1 = min(n, s0 + steps)
                    values[s0:s1, cols] = np.nan
                    qual[s0:s1, cols] |= int(Quality.COMMS_LOST) | int(Quality.MISSING)

        return TelemetryFrame(
            time_s=time_s,
            values=values,
            channels=channels,
            quality=qual,
            meta={"sku": self.sku.name, "pcs": self.pcs.name, "simulated": True},
        )
