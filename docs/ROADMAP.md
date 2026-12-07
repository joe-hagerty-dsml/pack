# Roadmap

## v0.1 — physics and simulation (current)
- [x] Series-parallel topology from cell to site, with an energy balance that
      rejects impossible configurations
- [x] Telemetry contract: units in the type, OPC-UA-style quality flags,
      deadband-correct reconstruction
- [x] Open-circuit voltage for LFP, NMC and LTO with dynamic hysteresis, and a
      quantified answer to how much voltage says about state of charge
- [x] Thevenin equivalent circuit with pulse identification, and an explicit
      statement of what a given sampling cadence can measure
- [x] Bernardi heat generation split into irreversible and reversible terms
- [x] Calendar and cycle fade combined in the damage domain, with an
      identifiability check on the split
- [x] Sandia/CEC power conversion database, with a CEC loader and a fitter
- [x] Cell-by-cell site simulator with nine injectable fault modes
- [x] Degradation-aware dispatch coupling to `arb`

## v0.2 — turning telemetry into diagnostics
- [ ] `pack.dsp` — Hampel and Savitzky-Golay filtering, Welch spectra for
      pump and fan bearing faults, incremental capacity analysis (dQ/dV),
      cell imbalance statistics
- [ ] `pack.estimation` — state of charge by coulomb counting with a Kalman
      correction and re-anchoring at the knees, state of health from partial
      charge segments, remaining useful life with intervals
- [ ] `pack.monitoring` — reference performance test analysis, warranty curve
      tracking, alarm generation with debounce and priority

## v0.3 — learned diagnostics
- [ ] `pack.ml` — multivariate statistical process control (PCA T² and SPE),
      fault classification scored against the simulator's known onsets,
      data and model drift
- [ ] Detection latency as the headline metric rather than accuracy: the
      simulator knows when each fault started, so "how many days early" is
      measurable and is what the diagnosis is worth

## v0.4 — real plants
- [ ] `pack.scada` — Modbus and IEC 61850-7-420 register maps, OPC-UA tag
      discovery
- [ ] Validation against a commissioned system's acceptance test
- [ ] Fleet maps through `plat`

## Deliberately not planned

- **A Doyle-Fuller-Newman electrochemical model.** It identifies beautifully
  from laboratory data and cannot be fitted to a SCADA archive at all. The
  quantity predictive maintenance needs is the *growth* of resistance over
  months, which a single-state Thevenin model gets from ordinary dispatch.
- **Thermal runaway propagation.** Modelling it implies a detector for it,
  and by the time the telemetry here could see propagation the useful
  decision was hours earlier. The precursor that *is* detectable - a cell
  self-discharging at rest - is modelled instead.
- **A default `cycle_cost`.** Throughput is not free, and a model that prices
  it at zero will find ways to exploit that, but the right number depends on
  chemistry, warranty and duty. The library derives it from the physics and
  reports what drove it.
