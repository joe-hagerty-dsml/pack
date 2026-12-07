# Getting started

From a battery product to a diagnosed fault in about five minutes.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/pack.git

# with the dispatch coupling (pulls arb and nodal)
pip install "pack[dispatch] @ git+https://github.com/joe-hagerty-dsml/pack.git"
```

Development:

```bash
git clone https://github.com/joe-hagerty-dsml/pack.git
cd pack && python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" && pytest -q
```

Requires Python 3.11+, NumPy and SciPy. Everything else is an extra.

---

## 1. A battery product, not a spreadsheet row

```python
from pack import get_sku, list_skus

print(list_skus())
sku = get_sku("generic_lfp_5mwh")
print(sku.describe())
```

```
generic 20 ft LFP enclosure, 5 MWh class
  rating        2.31 MW / 4.62 MWh (2.00 h, 0.50 C)
  chemistry     LFP prismatic, 314 Ah, 3.20 V nominal
  topology      52s1p per module x 10 modules x 10 racks x 1 enclosures
                5,200 cells, 10 racks, 520 in series per rack
  DC installed  5.22 MWh (1.13x the AC nameplate)
  thermal       liquid, auxiliary 10 kW continuous
  figures are   estimated
```

The last line matters. Catalog figures are nominal, from public datasheets,
and datasheets are marketing documents. Replace them with your own acceptance
test and the provenance follows:

```python
measured = sku.with_commissioned(rated_energy_mwh=4.51, notes="Acceptance test 2026-03-14")
measured.datasheet_confidence     # 'commissioned'
```

A stack cannot deliver more AC energy than it holds as DC, and the
constructor refuses a configuration that claims otherwise — that check caught
three inconsistent catalog entries while the catalog was being written.

---

## 2. How much does a voltage reading actually tell you?

```python
from pack.physics import lfp_ocv, nmc_ocv

lfp = lfp_ocv()
lfp.plateau_bounds()                                    # (0.14, 0.90)
lfp.soc_uncertainty_from_voltage(0.5, voltage_sigma_v=0.005)   # 0.054
nmc_ocv().soc_uncertainty_from_voltage(0.5, voltage_sigma_v=0.005)   # 0.008
```

**5.4% against 0.8%.** On LFP, a 5 mV measurement error — realistic for a
production BMS — leaves state of charge uncertain by several percent across
most of the operating range. Cells disagreeing by 20% in the plateau are not
imbalanced; they are unobservable. See
[theory §1](theory.md#1-state-of-charge-is-not-observable-from-lfp-voltage).

---

## 3. Simulate a site

```python
import numpy as np
from pack.simulate import SiteSimulator

sim = SiteSimulator(seed=0)
hours = np.arange(24 * 60) / 60.0
power = np.where((hours > 17) & (hours < 21), 900e3,
         np.where((hours > 10) & (hours < 14), -900e3, 0.0))

result = sim.run(power, dt_s=60.0, ambient_c=28.0, soc0=0.5)
print(result.describe())
print(result.telemetry.describe())
```

Every cell carries its own capacity, resistance, temperature and hysteresis
state. `result.telemetry` is what a historian would have recorded —
quantized, noisy, reported on deadband, with whole racks occasionally lost to
comms — while `result.cell_voltage` and friends are the truth that produced
it. The pairing is the point: a detector can be scored against the state
rather than against another model's opinion of it.

---

## 4. Inject a fault and look at its signature

```python
from pack.simulate import Fault, FaultKind

fault = Fault(
    kind=FaultKind.CELL_RESISTANCE_GROWTH,
    onset_s=6 * 3600, severity=3.0, ramp_s=3 * 3600,
    rack=2, module=3, cell=0,
)
bad = sim.run(power, dt_s=60.0, ambient_c=28.0, soc0=0.5, faults=[fault])
```

Nine fault modes, each with known onset, ramp and severity — so a detector
can be scored on *how early* it fires, not only on whether it fires.

`cell=0` is deliberate: one cell per module is instrumented for voltage, as
real BMS hardware is, so a fault injected on any of the other fifty-one is
present in the plant and absent from `result.telemetry`. That is a real limit
on what any monitoring system can do, and it is modelled rather than
assumed away.

The discriminators are in [theory §6](theory.md#6-faults-and-telling-them-apart):
a resistance sags only under load, a soft short drains only at rest, and a
sense-wire offset is identical in both and never touches the cell.

---

## 5. What is a cycle worth?

```python
from pack.physics import DegradationModel
from pack.dispatch import marginal_degradation_cost      # needs pack[dispatch]

pricing = marginal_degradation_cost(DegradationModel(), sku, temperature_c=35.0)
print(pricing.summary())
```

```
10.83 USD/MWh marginal at 35 C, 50% SOC, 80% depth, 0.50 C; 65% of the damage
is calendar and therefore unavoidable, already excluded here. Fully allocated
62.03.
```

Two different numbers, and only the first belongs in a dispatch decision.
The marginal cost is a derivative with respect to throughput, so calendar
fade — which does not move with throughput — has already dropped out of it.
The fully allocated figure amortizes the pack over its horizon throughput and
is several times larger, because square-root fade is concave.

Discounting the marginal figure *again* by the calendar share removes calendar
fade twice. That bug was in this module; see
[theory §4.2](theory.md#42-marginal-is-not-fully-allocated).

---

## 6. Close the loop with dispatch

```python
from pack.dispatch import closed_loop_dispatch

rng = np.random.default_rng(0)
h = np.arange(24 * 30)
prices = 35 + 30 * np.sin(2 * np.pi * (h % 24 - 8) / 24) + rng.normal(0, 9, h.size)
prices += (rng.random(h.size) < 0.004) * rng.exponential(500, h.size)

result = closed_loop_dispatch(
    prices, sku, DegradationModel(),
    state_of_health=0.88, round_trip_efficiency=0.872, temperature_c=30,
)
print(result.summary())
```

```
converged in 12 iterations: cycle cost 8.33 USD/MWh,
revenue 12,356 USD on 207.3 MWh discharged
```

The right degradation charge depends on how deeply the battery will cycle,
and how deeply it cycles depends on the charge. The loop solves both together.

---

## Where to go next

| If you want to… | Read |
|---|---|
| Use the full API | [User guide](user-guide.md) |
| Check the physics and the measured results | [Physical reference](theory.md) |
| Verify behavior yourself | [User acceptance tests](uat.md) |
| See what is planned | [Roadmap](ROADMAP.md) |
