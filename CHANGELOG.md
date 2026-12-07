# Changelog

All notable changes to `pack` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Documentation set: getting started, user guide, physical reference with
  citations, 58 traced acceptance scenarios and development lifecycle.
- Six generated figures covering state-of-charge observability, what a SCADA
  cadence can measure, the heat split, fade identifiability, converter sizing
  and fault signatures. Reproducible byte-for-byte and gated as such in CI.
- Two worked notebooks, executed top to bottom in CI: monitoring and
  diagnosis, and degradation and dispatch.
- Continuous integration in five jobs: the test matrix on 3.11 and 3.12
  against `numpy` and `scipy` alone; a check that the dispatch tests *skip*
  rather than pass without the extra, so the coupling cannot become a hidden
  dependency; a wheel built, installed and imported from an empty directory,
  because a missing package-data entry is invisible to an editable install;
  the full suite with the dispatch extra; and the figure diff gate.
- `EquipmentDatabase.rejected_on_load`, the count of CEC entries dropped for
  failing validation, so a quiet parse is distinguishable from a clean one.
- `SandiaPCS.efficiency_curve(of="ac"|"dc")`. The CEC protocol specifies its
  test points as percentages of rated *AC* output; evaluating at fractions of
  `pdco_w` samples the converter slightly above each nominal point.

### Changed
- Open-circuit voltage curves are interpolated with a shape-preserving cubic
  (PCHIP) rather than linearly. Linear interpolation made the *derivative*
  piecewise constant, so `dvdz` - which decides how much a voltage reading
  says about state of charge - came out as a staircase with jumps at the
  anchors. Those jumps were an artifact of the interpolation, not a property
  of the cell. PCHIP is the right cubic because it preserves monotonicity;
  an ordinary spline overshoots near the knees and would make the inverse
  multi-valued.
- Simulated telemetry is archived through a historian deadband rather than
  sampled every step, with held samples flagged `STALE`. The frame a
  detector is developed against now has the irregular shape of a real
  archive.
- Telemetry carries *delivered* power rather than the requested setpoint. A
  BMS limit curtails silently, and a frame carrying the setpoint reports
  energy that never moved.
- Cell voltage channels are tagged by the cell's index within its module
  rather than by its ordinal among the sampled cells. One cell per module is
  instrumented, so every voltage tag is now `CELL000` - which is accurate,
  where the previous numbering pointed at cells that are not measured.

### Fixed
- `marginal_degradation_cost` discounted the marginal cost by the calendar
  share. The marginal cost is a derivative with respect to throughput, so
  calendar fade - which does not move with throughput - has already dropped
  out of it; discounting again removed calendar fade twice and made the
  marginal cost appear to *fall* with temperature. It rises.
  `avoidable_usd_per_mwh` now returns the marginal figure unchanged, and
  `fully_allocated_usd_per_mwh` reports the amortized figure beside it.
- Calendar fade in the simulator applied the Arrhenius factor for the
  *instantaneous* temperature to the total elapsed days. Because the law is
  `Q = k A(T) sqrt(t)`, the quantity linear in time is `A(T)^2 t`, and the
  correct accumulation integrates `A(T)^2 dt` over the temperature history.
  The old form applied today's weather to the whole life of the asset and
  let capacity *rise* again when the pack cooled, which showed up as a
  diurnal sawtooth in any state-of-health estimator scored against it.
- Heat generation in the simulator restated the Bernardi balance with an
  unsigned overpotential instead of calling `bernardi_heat`. It now defers to
  the one published energy balance in the package.
- `TelemetryFrame.resample` built its grid by walking `np.arange` across
  absolute timestamps. SCADA time is seconds since the epoch, where float64
  spacing is around 2e-7 s, so the absolute endpoint guard of 1e-9 was not
  representable and vanished: a ten-second window returned ten samples at
  epoch scale and eleven based at zero. The grid is now a step count off the
  start.
- `identify_from_pulse` reported `r0_is_sampling_limited=False` on the one
  case that is maximally limited. Past about three times the charge-transfer
  time constant the relaxation finishes between samples, the exponential
  branch never runs, and the voltage jump contains the whole RC response -
  which read as a clean ohmic measurement. A flat tail is now evidence of a
  pure resistance only when the cadence is fast enough to have resolved one.
- `cell_current_at_rated_a` treated the racks as being in *series* when
  forming the DC bus voltage and then multiplied the current back by the rack
  count, so the per-cell figure came out high by the number of racks - a
  factor of ten on the catalog enclosures, squared in any implied heating.
  Racks sit in parallel on the bus: the bus voltage is one rack's series
  stack, and the site current divides between them.
- `BatterySKU` referenced a `pack.physics.efficiency` module that does not
  exist.

## [0.1.0]

### Added
- `pack.sku` - series-parallel topology from cell to site, with an energy
  balance that rejects a stack whose AC nameplate exceeds its installed DC
  energy.
- `pack.telemetry` - signal taxonomy with units and physical ranges,
  OPC-UA-style quality flags, structured tag parsing, and deadband-correct
  resampling.
- `pack.physics` - open-circuit voltage with hysteresis, Thevenin equivalent
  circuit with pulse identification, Bernardi heat generation, calendar and
  cycle degradation.
- `pack.equipment` - power conversion systems parameterized as Sandia/CEC
  inverters, with a loader for the CEC database and a fitter for vendor
  efficiency curves.
- `pack.simulate` - cell-by-cell site simulator with nine injectable fault
  modes, manufacturing spread, coolant gradients and a full measurement
  chain.
- `pack.dispatch` - degradation cost derived from physics, feeding `arb`'s
  optimizer in a closed loop.

### Fixed
- The wheel did not build: git dependencies are direct references, which
  hatchling refuses without `allow-direct-references`.
- The Sandia transfer turned over past the rated point, so a large DC input
  returned the night tare instead of the rating.
