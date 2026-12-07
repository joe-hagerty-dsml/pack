# User guide

Every public API in `pack`, with the reasoning for the parts that are easy to
use incorrectly. The physics is in [theory.md](theory.md).

**The short version.** Pick a `BatterySKU`, wrap your telemetry in a
`TelemetryFrame` so units and quality travel with it, and compare what you
measure against what `pack.physics` says a healthy system would be doing. The
residual is the diagnostic.

---

## 1. `BatterySKU` — making a tag interpretable

```python
from pack import get_sku, list_skus
sku = get_sku("generic_lfp_20ft")
sku.topology.cells_series_per_rack     # 468
sku.dc_oversize_ratio                  # 1.13
sku.cell_current_at_rated_a            # per-cell, not per-rack
```

The hierarchy is **cell → module → rack → enclosure → site**, strictly.
Vendors are not consistent about these words and this package is.

### 1.1 Two guards worth knowing

**A stack cannot deliver more AC energy than it holds as DC.** The
constructor raises when the topology and the nameplate disagree. It fires on
one of three things, all common: a cell count that does not match the
as-built rack, a nameplate quoted DC being entered as AC, or a vendor figure
that is beginning-of-life at a C-rate nobody operates at.

**Per-cell current divides by the parallel count.** Heat goes as $I^2R$ *per
cell*, so skipping that division is a silent factor-of-$p$ error in every
thermal estimate. `cell_current_at_rated_a` does it.

### 1.2 Provenance

```python
measured = sku.with_commissioned(rated_energy_mwh=3.61, notes="Acceptance test")
measured.datasheet_confidence        # 'commissioned'
```

Catalog figures are `estimated`. Once a report mixes datasheet and measured
numbers nobody downstream can tell which is which, and the datasheet number
is the one that gets quoted.

---

## 2. `TelemetryFrame` — units and quality in the type

```python
from pack import TelemetryFrame, PointName, Quality

frame = TelemetryFrame(time_s, values, channels)   # channels are dotted tags
frame.select("cell_voltage")                        # the whole population
frame["SITE.ENC01.RACK01.MOD01.CELL001.cell_voltage"]
frame.mask(require=Quality.STALE)                   # samples usable for fitting
print(frame.quality_report())
```

Tags parse into structure, so a cell-level diagnostic can ask which rack it is
in without string surgery:

```python
p = PointName.parse("SITE1.ENC02.RACK07.MOD03.CELL118.cell_voltage")
p.rack                      # 7
p.parent("rack").as_tag()   # 'SITE1.ENC02.RACK07'
```

### 2.1 Quality is a flag set, not a boolean

`STALE` is usable for integration and wrong for differentiation.
`SUBSTITUTED` must never be used to fit — it is, by construction, whatever
the person filling the gap thought was reasonable. `CLAMPED` is evidence
about the instrument. `COMMS_LOST` means sibling points are missing too, so a
cross-sectional comparison at that timestamp is meaningless rather than
merely noisy.

### 2.2 Out of range is flagged, never dropped

A 48 V cell voltage is a scaling error. The value survives so the cause can
be found; the flag is how you find it.

### 2.3 Reported is not sampled

```python
frame.resample(60.0)                   # zero-order hold — the default
frame.resample(60.0, how="linear")     # only for genuinely sampled points
```

**Use the hold.** Historians store on *deadband*: a point is written only
when it moves past a threshold. Between two writes the value is therefore
*known to have stayed inside the band*, and drawing a ramp there invents a
transition the deadband already ruled out. Interpolation smears every edge a
diagnostic is looking for.

Duplicated timestamps are rejected rather than kept — two values at one
instant means a merge went wrong upstream, and every integral afterwards is
wrong by the duplicate.

---

## 3. `pack.physics`

### 3.1 Open-circuit voltage

```python
from pack.physics import lfp_ocv, nmc_ocv, ocv_for

curve = lfp_ocv()
curve(0.5)                                            # equilibrium voltage
curve.dvdz(0.5)                                       # observability, V per unit z
curve.soc_uncertainty_from_voltage(0.5, 0.005)        # 0.054
curve.plateau_bounds()                                # (0.14, 0.90)
```

Read `soc_uncertainty_from_voltage` before trusting any voltage-derived state
of charge on LFP. See [theory §1](theory.md#1-state-of-charge-is-not-observable-from-lfp-voltage).

### 3.2 Equivalent circuit, and what to trend

```python
from pack.physics import ECMParameters, TheveninECM, identify_from_pulse

ident = identify_from_pulse(t, v, i, ocv=curve, capacity_ah=280.0, soc0=0.5)
ident.r_total_ohm            # trend this
ident.r0_ohm                 # only when r0_is_sampling_limited is False
```

**Trend `r_total_ohm`.** Past the charge-transfer time constant the first
post-step sample has already absorbed most of the RC response, so the split
between ohmic and charge-transfer resistance is not identifiable — but their
sum is recovered to within 1.6% across a 40-fold range of cadence.

**Pass `ocv` and `capacity_ah`.** Without them the exponential fit absorbs the
discharge drift and reports a time constant several times too long.

**Normalize before comparing across seasons:**

```python
params.normalize_to_reference(measured_ohm, temperature_c=5.0, soc=0.2)
```

Resistance roughly doubles from 25 °C to 0 °C. A January measurement against
a July baseline finds degradation that is not there.

### 3.3 Thermal

```python
from pack.physics import bernardi_heat, LumpedThermal
from pack.physics.thermal import coolant_effectiveness

heat = bernardi_heat(current_a, overpotential_v, temperature_c, curve.dudt(soc))
heat["reversible_w"]         # signed; negative on charge
coolant_effectiveness(temperature_c, heat_w, ambient_c)   # estimate UA
```

Check `r_squared` from `coolant_effectiveness` before trending the
conductance. A poor fit means the pack was not near steady state over the
window, and the function says so rather than returning a confident number.

### 3.4 Degradation

```python
from pack.physics import DegradationModel
model = DegradationModel()
projection = model.project(days, temperature_c=temps, soc_mean=0.5)
fitted = model.fit(days, capacity_history, temperature_c=temps)   # pass the history
fitted.split_identifiable      # False under constant conditions
```

**Pass the temperature history, not its mean.** The calendar/cycle split is
not identifiable from a constant-duty history at all, and the mean throws
away the only thing that makes it identifiable.

---

## 4. `pack.equipment`

```python
from pack.equipment import default_database, fit_sandia_from_efficiency_curve

db = default_database()
db.best_for(1850, duty_profile_w=dispatch)      # select on realized efficiency
db.energy_weighted_efficiency(name, dispatch)
EquipmentDatabase.from_cec_csv("CEC Inverters.csv")   # the real SAM file
```

**Select on a duty profile.** Ranking on the headline CEC figure picks the
largest unit in the library every time, then runs it at 20% load where fixed
self-consumption dominates. Oversizing costs seven points on regulation duty.

**Fit the coefficients.** Grid-scale vendors publish an efficiency curve, not
Sandia coefficients:

```python
pcs = fit_sandia_from_efficiency_curve(
    points, name=..., manufacturer=..., paco_w=2e6, vdco_v=1200
)
```

It refuses the fit when the residual says the points did not come from one
converter at one DC voltage.

---

## 5. `pack.simulate`

```python
from pack.simulate import SiteSimulator, Fault, FaultKind, Instrumentation

sim = SiteSimulator(sku=sku, seed=0)
result = sim.run(ac_power_w, dt_s=60.0, ambient_c=28.0, soc0=0.5, faults=[...])
result.telemetry      # what a historian records
result.cell_voltage   # the truth that produced it
```

### 5.1 Faults carry ground truth

Each has an onset, a ramp and a severity, so a detector can be scored on
**how early** it fires. Most real faults ramp, and a detector tuned on steps
will be late on everything.

### 5.2 Round-trip efficiency needs a closed window

```python
result.round_trip_efficiency()                 # nan if the window did not close
result.stored_energy_change_wh()
result.round_trip_efficiency(tolerance=float("inf"))   # force it, knowingly
```

An interval ending at a different state of charge measures inventory change,
not efficiency. An unclosed window returned **145%** during development.

---

## 6. Degradation-aware dispatch

Needs the extra: `pip install 'pack[dispatch]'`.

```python
from pack.dispatch import marginal_degradation_cost, derated_spec, closed_loop_dispatch

pricing = marginal_degradation_cost(model, sku, temperature_c=30.0)
pricing.usd_per_mwh                      # marginal — use this
pricing.fully_allocated_usd_per_mwh      # average — do not use this for dispatch

spec = derated_spec(sku, state_of_health=0.88, round_trip_efficiency=0.872)
result = closed_loop_dispatch(prices, sku, model, state_of_health=0.88)
```

**Use the marginal figure.** It is a derivative with respect to throughput, so
calendar fade — which does not move with throughput — has already dropped out
of it. Discounting it again by the calendar share removes calendar fade twice;
that bug was in this module. The fully allocated figure is three to eight
times larger and belongs in a pro forma, not in an optimizer.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Cells "imbalanced" by 20% SOC on LFP | Plateau — voltage carries no information there | Check `soc_uncertainty_from_voltage` before believing it |
| Resistance rises every winter | $R_0$ from a 1 s archive; contamination grows as cells cool | Trend `r_total_ohm`, and normalize to reference |
| Pulse fit reports a multi-second time constant | OCV drift during the hold read as relaxation | Pass `ocv` and `capacity_ah` to `identify_from_pulse` |
| Cell cools on discharge | Reversible heat term has the wrong sign | It is $-IT\,\partial U/\partial T$ with current positive on discharge |
| Round-trip efficiency above 100% | Window ended at a different state of charge | Close the window; the method returns `nan` rather than a plausible number |
| "97% of ageing is calendar" from one site | The split is not identifiable at constant duty | Check `split_identifiable`; pass the temperature history |
| Converter picked is twice the size needed | Ranked on headline efficiency | Pass `duty_profile_w` to `best_for` |
| Dispatch under-commits a healthy asset | Fully allocated cost used as `cycle_cost` | Use `usd_per_mwh`, which is already marginal |
| `ValueError` on `BatterySKU` about DC energy | Nameplate quoted DC, or wrong cell count | Check the as-built topology |
