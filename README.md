# pack

**Performance monitoring and predictive maintenance for grid-scale battery
energy storage, built on SCADA telemetry and real system topology.**

[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A BESS reports tens of thousands of points a second and almost none of them
are diagnostic on their own. Turning that into a statement about asset health
needs three things, kept separate: a **topology** that makes a tag
interpretable, **physics** that says what a healthy system should be doing,
and **statistics on the residual** between the two.

> **Status: v0.2.** Topology, telemetry, physics, the equipment database, the
> fault-injecting simulator and the dispatch coupling are built and tested.
> Signal processing, state estimation and the ML diagnostics are next.

## What is here

| | |
|---|---|
| `pack.sku` | Battery products, cell to site, with an energy balance that rejects impossible configurations |
| `pack.telemetry` | Signal taxonomy with units and physical ranges, OPC-UA-style quality flags, structured tags, deadband-correct resampling |
| `pack.physics.ocv` | LFP / NMC / LTO open-circuit voltage, hysteresis, and a quantified answer to *how much does voltage tell you about state of charge* |
| `pack.physics.ecm` | Thevenin equivalent circuit with dynamic hysteresis, and pulse identification that says what a coarse archive can actually measure |
| `pack.physics.thermal` | Bernardi heat generation split into irreversible and reversible, lumped thermal node, cooling-conductance estimation from operating data |
| `pack.physics.degradation` | Calendar and cycle fade, combined in the damage domain, with an identifiability check on the split |
| `pack.equipment` | Power conversion systems parameterized as Sandia/CEC inverters — same model and coefficient names SAM and pvlib consume, with a loader for the real CEC database and a fitter for vendor curves |
| `pack.simulate` | Cell-by-cell site simulator with nine injectable fault modes, manufacturing spread, coolant gradients and a full measurement chain |
| `pack.dispatch` | Degradation cost derived from physics rather than assumed, feeding `arb`'s optimizer in a closed loop |

## Four results the library is built around

**LFP state of charge is nearly unobservable from voltage.** Between 20% and
90% the open-circuit curve moves 75 mV in total. With a realistic 5 mV
measurement error that is a state-of-charge uncertainty of 5–7%, against about
1% for NMC. Worse, the charge/discharge hysteresis half-width is 18 mV —
roughly a quarter of the entire plateau rise, so *which direction the battery
last moved* shifts the implied state of charge more than moving a long way
along the plateau does. A platform that does not know this reads normal LFP
behavior as cell imbalance.

**A one-second archive cannot separate ohmic from charge-transfer
resistance — but it measures their sum exactly.** Across a 40× range of
sampling cadence the identified total stays within 1.6% of truth while R₀
alone drifts from +5% to +69%, because the first post-step sample has already
absorbed most of the RC response. The contamination grows as the cell cools
and the time constant shortens, so the artifact has a seasonal shape that
looks exactly like ageing. Trend the sum.

**Reversible heat is the dominant term at low C-rate, and it changes sign.**
At 0.2 C the entropic term is about 2.5× the I²R term on the catalog LFP cell,
and it is negative on charge — a pack can come off a slow charge cooler than
it went on. A model keeping only I²R is not slightly wrong; it has the leading
term missing with a sign that flips between the charge and discharge halves of
a cycle, so the error does not average out.

**Calendar and cycle fade cannot be separated from a constant-duty history.**
Calendar damage grows with time and cycle damage with throughput, which under
a fixed duty cycle *is* time times a constant — the two are perfectly
collinear (condition number 10¹⁷) and a least-squares fit returns an arbitrary
point on the ridge. `fit()` detects this and reports the total without
inventing a split. Supply a temperature history and the differing activation
energies separate them: condition number drops to ~280 and both rate constants
recover to within 0.05%.

## Two more results

**A converter sized by its datasheet loses 7 points on regulation duty.** The
Sandia model makes self-consumption explicit, and at a few percent of rated
power that fixed loss dominates: a 3.6 MW PCS on a 1.85 MW regulation duty
runs at 84.0% energy-weighted efficiency against 91.0% for a correctly sized
2 MW unit. Neither number appears on a datasheet, which quotes peak.

**Auxiliary load costs more round-trip efficiency than people budget for.**
Simulated over a closed 1.5 MWh cycle on a 3.7 MWh LFP enclosure at 28 °C:
**87.2% AC-to-AC excluding auxiliary — the figure vendors quote — against
80.5% including it.** Thermal management runs whether or not the battery
cycles, so the penalty is worst on exactly the shallow duty that regulation
markets pay for.

## Closing the loop with dispatch

A dispatch optimizer assumes a nameplate battery and a flat degradation
charge. A monitoring platform measures a battery that is three years old and
ageing at a rate that depends on the decisions the optimizer is making. Each
solves its half correctly and the pair is wrong.

```python
import numpy as np
from pack import get_sku
from pack.physics import DegradationModel
from pack.dispatch import closed_loop_dispatch          # needs pack[dispatch]

rng = np.random.default_rng(0)
h = np.arange(24 * 30)
prices = 35 + 30 * np.sin(2 * np.pi * (h % 24 - 8) / 24) + rng.normal(0, 9, h.size)
prices += (rng.random(h.size) < 0.004) * rng.exponential(500, h.size)

result = closed_loop_dispatch(
    prices, get_sku("generic_lfp_20ft"), DegradationModel(),
    state_of_health=0.88, round_trip_efficiency=0.872, temperature_c=30,
)
print(result.summary())
```

```
converged in 8 iterations: cycle cost 4.92 USD/MWh,
revenue 10,567 USD on 204.4 MWh discharged
```

Against the same optimizer with degradation ignored — 286.6 MWh and $11,740 —
pricing it from physics cuts throughput by 29%. The forgone revenue was being
paid for with asset life.

One result worth stating because it is counterintuitive and keeps being got
wrong: **heat raises the total cost of ageing but lowers the avoidable
share.** At 40 °C calendar fade is 73% of the damage against 31% at 10 °C, and
calendar damage accrues whether or not the asset cycles. So the marginal cost
of a cycle *falls* with temperature — 2.79 USD/MWh at 40 °C against 3.99 at
10 °C — even as total degradation nearly doubles. Charging the full figure as
a marginal cost under-dispatches the asset, and `DegradationPricing` reports
both numbers so the distinction cannot be lost.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/pack.git
```

## Quickstart

```python
from pack import get_sku
from pack.physics import lfp_ocv, DegradationModel
import numpy as np

sku = get_sku("generic_lfp_5mwh")
print(sku.describe())

# How much does a voltage reading tell you about state of charge?
curve = lfp_ocv()
print(curve.soc_uncertainty_from_voltage(0.5, voltage_sigma_v=0.005))   # ~0.053

# Where does this asset end up?
days = np.arange(0, 365 * 20, 30.0)
print(DegradationModel().project(days, temperature_c=28.0, soc_mean=0.6).summary())
```

## On the SKU catalog

The figures are nominal, transcribed from public datasheets and product
literature, and datasheets are marketing documents — beginning-of-life
capacity at a reference C-rate, revised without renaming the product. Treat
them as *defaults for a plausible system of that type*, not as the
specification of the unit in your yard. Every constructor accepts overrides,
`with_commissioned()` marks measured values as such, and `describe()` prints
the provenance so a report can never silently present a datasheet number as a
measurement.

## License

MIT — see [LICENSE](LICENSE).
