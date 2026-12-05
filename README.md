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

> **Status: v0.1, foundation layer.** Topology, the telemetry contract and the
> physics are built and tested. Signal processing, state estimation, the ML
> diagnostics and the monitoring KPIs are in progress — see
> [the roadmap](docs/ROADMAP.md).

## What is here

| | |
|---|---|
| `pack.sku` | Battery products, cell to site, with an energy balance that rejects impossible configurations |
| `pack.telemetry` | Signal taxonomy with units and physical ranges, OPC-UA-style quality flags, structured tags, deadband-correct resampling |
| `pack.physics.ocv` | LFP / NMC / LTO open-circuit voltage, hysteresis, and a quantified answer to *how much does voltage tell you about state of charge* |
| `pack.physics.ecm` | Thevenin equivalent circuit with dynamic hysteresis, and pulse identification that says what a coarse archive can actually measure |
| `pack.physics.thermal` | Bernardi heat generation split into irreversible and reversible, lumped thermal node, cooling-conductance estimation from operating data |
| `pack.physics.degradation` | Calendar and cycle fade, combined in the damage domain, with an identifiability check on the split |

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
