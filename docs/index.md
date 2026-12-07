# `pack` documentation

**Performance monitoring and predictive maintenance for grid-scale battery
energy storage, built on SCADA telemetry and real system topology.**

| Document | What it covers |
|---|---|
| [Getting started](getting-started.md) | Install, load a SKU, simulate a site, read a fault |
| [User guide](user-guide.md) | Every public API, and the parts that are easy to misuse |
| [Physical reference](theory.md) | The electrochemistry, thermal and ageing models, with citations and measured results |
| [User acceptance tests](uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](sdlc.md) | Branching, verification, release policy |
| [Roadmap](ROADMAP.md) | What is planned, and what is deliberately not |
| [Figures](figures) | Six figures, regenerated from the API under a CI diff gate |

Two worked notebooks sit in [`examples/notebooks/`](../examples/notebooks):
[monitoring and diagnosis](../examples/notebooks/01_from_telemetry_to_diagnosis.ipynb)
and
[degradation and dispatch](../examples/notebooks/02_degradation_and_dispatch.ipynb).
CI executes both top to bottom, so neither can fall behind the API.

## Reading order

If you are **evaluating whether this is useful**, read
[theory §1](theory.md#1-state-of-charge-is-not-observable-from-lfp-voltage) and
[§2](theory.md#2-what-a-scada-archive-can-and-cannot-measure). Those two
sections set the limits every diagnostic in this package has to live inside,
and they are the reason the package is built the way it is.

If you are **about to use it**, read [getting started](getting-started.md),
then the three subsections of the user guide covering the mistakes that
actually happen: deadband reconstruction (§2.3), what to trend from a pulse
(§3.2), and why a round-trip efficiency needs a closed window (§5.2).

If you are **integrating with a dispatch optimizer**, go straight to
[user guide §6](user-guide.md#6-degradation-aware-dispatch).

## Conventions used throughout

- **Units are stated** on every physical quantity, and carried in the type.
  Power is W unless a name says kW, energy is Wh, temperature is degrees
  Celsius, current is amps **positive on discharge**, and time is seconds.
- **`Hierarchy` of a pack is cell → module → rack → enclosure → site.**
  Vendors are not consistent about these words; this package is.
- **Every number in the documentation is reproducible** by a script in the
  repository - `docs/figures/make_figures.py` or the test suite. None are
  quoted from memory, and the figures regenerate byte-for-byte under a CI
  gate.
- **Datasheet figures are labelled as such.** The SKU catalog carries a
  provenance field, and `with_commissioned()` marks measured values, so a
  report can never silently present a marketing number as a measurement.
- **Caveats sit next to the result they qualify.** Where a method works, the
  documentation says so; where it stops working, or where a quantity is not
  identifiable at all, it says that too.
