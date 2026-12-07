# Physical reference

The electrochemistry, thermal and ageing models behind `pack`, and the
measured results that follow from them.

**Sign convention throughout.** Current is **positive on discharge**, matching
SCADA practice. Overpotential therefore subtracts from open-circuit voltage on
discharge and adds on charge.

**Reproducibility.** Every number below is produced by
`docs/figures/make_figures.py` or by the test suite. None are transcribed.

---

## 1. State of charge is not observable from LFP voltage

Open-circuit voltage is the equilibrium terminal voltage at a given state of
charge once every relaxation has settled. Estimating state of charge from
voltage means inverting it, and that inversion is a completely different
problem for the two chemistries that matter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/soc-observability-dark.svg">
  <img alt="Left: open-circuit voltage against state of charge for LFP and NMC. The NMC curve rises steadily from 3.0 to 4.15 V; the LFP curve is almost flat across a shaded plateau spanning most of the range. Right: the implied state-of-charge uncertainty at a 5 mV measurement error, peaking above 7 percent for LFP and staying near 1 percent for NMC." src="figures/soc-observability-light.svg">
</picture>

**NMC** rises about 1.1 V across the usable window. A 5 mV measurement gives
state of charge to better than a percent.

**LFP** has a two-phase plateau. Between 20% and 90% the curve moves **75 mV
in total**, so $\partial U/\partial z$ falls to around 0.1 V per unit of state
of charge against 1.3 for NMC. Propagating a realistic 5 mV error - which is
what a production BMS achieves once sensor tolerance, wiring drop and the
spread across a rack are included, not the 1 mV an ADC datasheet suggests -
gives a state-of-charge uncertainty of **5.4% at mid-plateau, peaking at
7.5%**, against **0.8%** for NMC.

It is not that the estimate is noisy. The measurement contains almost no
information.

### 1.1 Hysteresis makes it worse

LFP is strongly path-dependent: the equilibrium voltage after charging to a
state of charge sits above the voltage after discharging to the same state.
The half-width is about **18 mV** — roughly a quarter of the entire plateau
rise. *Which direction the battery last moved* shifts the implied state of
charge more than moving a long way along the plateau does.

Hysteresis is a **state**, not a function of current direction. Modelling it
as an instantaneous switch puts its full width into the first sample after
any current step, where it is indistinguishable from an ohmic drop — on this
cell at 0.5 C that is an 18 mV artifact against a 35 mV ohmic drop, and it
inflates every pulse-identified resistance by half. `TheveninECM` evolves it
with the one-state model (Plett 2015, §3.9),

$$\frac{\mathrm{d}h}{\mathrm{d}z} = -\gamma\,\operatorname{sign}(i)\,\bigl(h + \operatorname{sign}(i)\bigr)$$

so the branch changes over a percent or two of throughput rather than
instantly.

### 1.2 What follows for a monitoring platform

Grid BESS state of charge is coulomb-counted, it drifts, and it has to be
re-anchored at the knees below about 15% and above 95% where voltage becomes
informative again. A platform that does not know this reads normal LFP
behavior as a fault: cells whose reported state of charge disagrees by 20% in
the plateau are not imbalanced, they are **unobservable**.

Interpolation matters here more than it looks. The curves are built from
anchors placed where the curve bends and densified with a shape-preserving
cubic (PCHIP), not linearly. Linear interpolation makes the *derivative*
piecewise constant, so `dvdz` comes out as a staircase with jumps at the
anchors — an artifact of the interpolation rather than a property of the
cell. PCHIP is the right cubic because it preserves monotonicity; an ordinary
spline overshoots near the knees and would make the inverse multi-valued.

---

## 2. What a SCADA archive can and cannot measure

A cell under load sits below its open-circuit voltage by an overpotential that
decomposes into three timescales:

| timescale | term | physical process |
|---|---|---|
| instantaneous | $IR_0$ | ohmic: electrolyte, collectors, tabs, welds, busbars |
| seconds | $R_1C_1$ | charge transfer at the electrode surface |
| minutes | $R_2C_2$ | solid-phase diffusion through the particles |

The quantity predictive maintenance needs is the **growth of $R_0$ over
months**, because ohmic rise is the most reliable early indicator of contact
degradation, weld fatigue and electrolyte depletion.

The problem is that a coarse archive cannot measure it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/resistance-cadence-dark.svg">
  <img alt="Error against truth for pulse-identified resistance, plotted against sampling interval on a log axis. The ohmic resistance alone rises from about 5 percent error at 0.05 seconds to nearly 70 percent at 2 seconds, while the sum of ohmic and charge-transfer resistance stays within 2 percent across the whole range. A dotted line marks the 0.72 second charge-transfer time constant." src="figures/resistance-cadence-light.svg">
</picture>

The voltage jump between the last pre-step sample and the first post-step
sample contains the ohmic drop **and** whatever the charge-transfer branch
managed within one sample interval. Once $\Delta t$ approaches $\tau_1$ that
contamination dominates:

| sampling interval | error in $R_0$ | error in $R_0 + R_1$ |
|---|---|---|
| 0.05 s | +4.9% | +0.2% |
| 0.25 s | +21.3% | +0.2% |
| 1.00 s | +54.9% | +0.4% |
| 2.00 s | +69.2% | −1.6% |

**Trend the sum.** Across a 40-fold range of cadence the total holds to 1.6%
while $R_0$ alone drifts to +69%. The split between them is simply not
identifiable at one-second cadence, and `PulseIdentification` flags it with
`r0_is_sampling_limited` rather than reporting a number that looks like a
measurement.

The reason this matters operationally: the contamination **grows as the cell
cools**, because $\tau_1$ shortens. The artifact therefore has a seasonal
shape, indistinguishable from ageing, and a platform trending $R_0$ from a
one-second archive will report degradation every winter.

### 2.1 Two corrections that are not optional

**Normalize before trending.** Resistance roughly doubles between 25 °C and
0 °C and rises at both ends of the state-of-charge range.
`ECMParameters.normalize_to_reference` undoes both, so what remains is
degradation rather than weather.

**Remove the open-circuit trajectory before fitting.** During a
constant-current hold the terminal voltage keeps falling as charge leaves the
cell, and on a hysteretic chemistry it drifts as the hysteresis state slews.
Neither is relaxation. An exponential fitted to the sum reports a time
constant several times too long: on the validation case, 1.94 s against a true
0.72 s. With the trajectory removed the fit recovers 0.72 s exactly.

---

## 3. Heat, and the term an $I^2R$ model leaves out

Heat generation follows Bernardi et al. (1985):

$$\dot q = \underbrace{I\,(U - v)}_{\text{irreversible}} \;-\; \underbrace{I\,T\,\frac{\partial U}{\partial T}}_{\text{reversible}}$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/heat-generation-dark.svg">
  <img alt="Left: heat per cell against C-rate for charge and discharge, with the irreversible and reversible components shown separately. The charge total is negative below about 0.6 C. Right: the ratio of reversible to irreversible heat on a log axis, falling as one over current and exceeding unity below about 0.5 C." src="figures/heat-generation-light.svg">
</picture>

The irreversible term is always positive. The reversible term is entropic,
**changes sign with current direction**, and its magnitude relative to the
irreversible term scales as $1/I$ — because the irreversible term grows as
$I^2$ and the reversible one only as $I$.

On the catalog LFP cell the reversible term is about **2.5 times** the
irreversible one at 0.2 C, and **negative on charge**. A pack can come off a
slow charge cooler than it went on.

A model keeping only $I^2R$ is therefore not slightly wrong at low rate. It
has the dominant term missing, with a sign that flips between the charge and
discharge halves of a cycle, so the error does not average out — it biases
the two halves in opposite directions.

Writing this term with the wrong sign is easy and the symptom is diagnostic:
the model says cells cool on discharge, which is how the error was found here.

### 3.1 Why the temperature *field* matters, not the mean

Calendar fade roughly doubles per 10 K, so a rack running 8 K hotter than its
neighbours ages at nearly twice the rate. A measured temperature is a lagging,
smoothed, sparsely sampled view: cells have thermal time constants of minutes,
sensors sit on module cases, and there is typically one sensor per eight to
sixteen cells. **The hottest cell is never the one being measured.**

A model that turns current and ambient into an expected temperature lets the
*residual* become the diagnostic, and the residual is where coolant
maldistribution, a failing pump and a blocked filter live.
`coolant_effectiveness` estimates the conductance $UA$ from operating data; a
fouling heat exchanger reduces it long before the pack gets hot enough to
alarm, because the control system compensates by working the chiller harder.

---

## 4. Ageing, and what a capacity history can identify

Two broadly separable routes, each with its own temperature dependence:

$$Q_{\text{cal}} = k_{\text{cal}}\,\mathrm{e}^{-\frac{E_a}{R}\left(\frac1T-\frac1{T_{\text{ref}}}\right)} f(z)\,\sqrt{t}, \qquad Q_{\text{cyc}} = k_{\text{cyc}}\,g(\mathrm{DoD})\,h(C)\,\mathrm{e}^{-\frac{E_{a,\text{cyc}}}{R}\left(\frac1T-\frac1{T_{\text{ref}}}\right)}\sqrt{A_h}$$

**They combine in the damage domain, not the fade domain.** Both consume the
same finite stock of cyclable lithium, so the damages add:

$$Q_{\text{total}} = \sqrt{Q_{\text{cal}}^2 + Q_{\text{cyc}}^2}$$

Adding the fades directly double-counts the overlap — by 41% when the two are
equal, which at grid duty they roughly are.

### 4.1 The split is not identifiable from a constant-duty history

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fade-identifiability-dark.svg">
  <img alt="Left: capacity against years for an observed history and a fitted model, which overlie exactly, with the fitted calendar and cycle components shown separately. Right: recovered rate constants divided by their true values, showing the constant-temperature fit recovering the calendar constant more than three times too high and the cycle constant too low, while the seasonal-swing fit lands on one for both." src="figures/fade-identifiability-light.svg">
</picture>

Calendar damage grows with time; cycle damage grows with throughput, which
under a fixed duty cycle *is* time times a constant. The two design columns
are therefore the **same vector up to scale** — a condition number of
$3\times10^{17}$ — and least squares returns an arbitrary point on the ridge.

The figure shows what that costs. On a cycle-dominated asset the
constant-temperature fit recovers $k_{\text{cal}}$ **3.2 times too high** and
$k_{\text{cyc}}$ **32% too low**, while reproducing the observed capacity
*exactly*. A platform reporting a "calendar share" from such a fit is
reporting its own prior.

What breaks the collinearity is condition variation. The two mechanisms have
different activation energies — 48 against 26 kJ/mol — so a seasonal
temperature swing separates them: the condition number falls to **282** and
both constants are recovered to within 5%.

`DegradationModel.fit` detects this and sets `split_identifiable=False`,
reporting the total rather than inventing a split. Pass the temperature
*history*, not its mean; passing the annual mean throws away the only
information that makes the question answerable.

### 4.2 Marginal is not fully allocated

Pricing a cycle for a dispatch optimizer needs the **marginal** cost, and the
most common error is to use an average one.

| | 10 °C | 25 °C | 40 °C |
|---|---|---|---|
| marginal, USD/MWh | 5.82 | 8.32 | 10.48 |
| fully allocated, USD/MWh | 17.05 | 36.29 | 78.76 |
| calendar share of damage | 31% | 54% | 73% |

The marginal figure is $\partial Q_{\text{total}}/\partial A_h$. Because

$$Q_{\text{total}} = \sqrt{Q_{\text{cal}}^2 + Q_{\text{cyc}}^2}$$

the derivative carries a factor $Q_{\text{cyc}}/Q_{\text{total}}$ — calendar
damage does not move with throughput, so **it drops out of the derivative on
its own**. Nothing further needs to be subtracted.

Discounting that number again by $1 - \text{calendar share}$ removes calendar
fade a second time and under-prices throughput by
$Q_{\text{cyc}}^2/Q_{\text{total}}^2$. That error was in this module. It made
the marginal cost appear to *fall* with temperature, and the resulting claim —
that heat makes cycling cheaper at the margin — was written up as a finding
before it was caught. The corrected behaviour is the ordinary one: cycle fade
is itself Arrhenius, so a cycle run hot costs more.

The fully allocated figure amortizes the pack over its horizon throughput,
which is the usual industry construction. Square-root fade is concave in
throughput, so the average is always well above the marginal — three to seven
times here. Charging it against a marginal decision systematically
under-dispatches the asset.

`calendar_share` remains worth reading, as a diagnostic rather than a
discount: it says how much of the asset's life is being consumed by ageing
that no dispatch decision can influence.

### 4.3 Where the model stops applying

Square-root laws describe the first phase of ageing and do not describe the
**knee** — the point, usually below 80% capacity, where a mechanism change
makes fade accelerate. Projecting a square root through a knee is optimistic
by years. `knee_warning()` says so rather than returning the number.

---

## 5. Conversion, and why a flat efficiency is not enough

Power conversion systems are parameterized as Sandia inverters (King et al.
2007) — the same model and coefficient names the CEC database publishes and
that SAM and pvlib consume.

$$P_{ac} = \left[\frac{P_{aco}}{A-B} - C(A-B)\right](P_{dc}-B) + C(P_{dc}-B)^2$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pcs-sizing-dark.svg">
  <img alt="Left: conversion efficiency against load fraction for a 2 MW and a 3.6 MW converter, both collapsing below about 10 percent load. Right: energy-weighted efficiency on arbitrage and regulation duties, with the two converters nearly equal on arbitrage and the larger one seven points worse on regulation." src="figures/pcs-sizing-light.svg">
</picture>

Two features that a flat efficiency misses, both of which a BESS actually
does:

**Efficiency collapses at low load.** $P_{so}$, the self-consumption needed
before any power is delivered, is a fixed loss. A 2 MW converter running at
40 kW is not at 98%.

**Efficiency depends on DC voltage.** The stack voltage swings with state of
charge, and the $C_1 \ldots C_3$ terms track it — which couples conversion to
the state-of-charge model.

The consequence for sizing is sharp. On a 1.85 MW asset:

| duty | 2.0 MW converter | 3.6 MW converter |
|---|---|---|
| arbitrage | 98.5% | 98.4% |
| regulation | **91.0%** | **83.9%** |

Seven points, entirely from running a large converter at a few percent of its
rating. Neither number appears on a datasheet, which quotes peak. Select on
`energy_weighted_efficiency` over the duty profile, not on the headline
figure — ranking on the headline picks the largest unit in the library every
time.

### 5.1 Round-trip efficiency needs a closed window

Two boundaries are easy to get wrong and both flatter the result.

**Auxiliary load belongs inside.** Thermal management runs whether or not the
battery cycles, so the penalty is set by the *duty* rather than by the
hardware. Simulated on a 3.7 MWh LFP enclosure at 28 °C, over windows closed
to zero net inventory change:

| closed cycle | excluding auxiliary | including auxiliary |
|---|---|---|
| 1.5 MWh in 8 hours | 92.4% | 90.1% |
| 1.5 MWh in 24 hours | 92.4% | 85.7% |
| 0.37 MWh in 24 hours | 76.4% | 60.7% |

The first column — the figure vendors quote — barely moves between the first
two rows, while the figure a meter would record falls by nearly five points.
On the shallow 10%-depth cycle the gap is sixteen points, which is exactly
the duty regulation markets pay for.

**The window must close.** Efficiency measured over an interval ending at a
different state of charge is not an efficiency; it is a measurement of
inventory change. An unclosed window in development returned **145%**.
`round_trip_efficiency` nets the inventory and returns `nan` when the drift
exceeds tolerance, rather than a plausible-looking number.

---

## 6. Faults, and telling them apart

Predictive maintenance is a supervised problem without labels: real fleets
produce years of telemetry and a handful of unannotated failures, and nobody
will induce a thermal runaway to get a positive example. Every detector here
is therefore developed against simulated faults with known onset, ramp and
severity — which makes the simulator the measurement instrument rather than a
convenience.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fault-signatures-dark.svg">
  <img alt="Left: measured voltage deviation from a healthy baseline, under load and at rest, for four injected faults. Resistance growth deviates strongly under load and barely at rest; a sense offset deviates equally in both. Right: state-of-charge deviation at rest, where the soft short shows substantial charge lost and capacity fade shows a deviation of the opposite sign." src="figures/fault-signatures-light.svg">
</picture>

Each fault moves a different *pair* of quantities, and that separation is what
makes diagnosis possible rather than merely detection:

| fault | under load | at rest | charge loss |
|---|---|---|---|
| resistance growth | large negative | near zero | none |
| soft internal short | small negative | negative | **large** |
| capacity fade | positive | positive | positive |
| sense-wire offset | **equal to rest** | **equal to load** | none |

- **Resistance growth against a sense offset.** Identical in a single sample.
  The discriminator is load-versus-rest: a resistance sags only under current.
- **A soft internal short** is the precursor to thermal runaway, and is nearly
  invisible under load because the leakage is small against the operating
  current. It shows up during *rest*, as charge quietly leaving.
- **A sense offset never touches the cell.** It moves the reading only, so
  the figure plots telemetry rather than ground truth — which is what a
  monitoring system sees, and the reason an instrument fault can be told from
  a battery fault at all.

---

## Bibliography

1. Plett, G. L. (2015). *Battery Management Systems, Volume I: Battery Modeling*. Artech House.
2. Bernardi, D., Pawlikowski, E., & Newman, J. (1985). A general energy balance for battery systems. *Journal of the Electrochemical Society*, 132(1), 5–12.
3. King, D. L., Gonzalez, S., Galbraith, G. M., & Boyson, W. E. (2007). *Performance Model for Grid-Connected Photovoltaic Inverters*. SAND2007-5036, Sandia National Laboratories.
4. Vetter, J., et al. (2005). Ageing mechanisms in lithium-ion batteries. *Journal of Power Sources*, 147(1–2), 269–281.
5. Wang, J., et al. (2011). Cycle-life model for graphite-LiFePO4 cells. *Journal of Power Sources*, 196(8), 3942–3948.
6. Schmalstieg, J., Käbitz, S., Ecker, M., & Sauer, D. U. (2014). A holistic aging model for Li(NiMnCo)O2 based lithium-ion batteries. *Journal of Power Sources*, 257, 325–334.
7. Smith, K., et al. (2017). Life prediction model for grid-connected Li-ion battery energy storage system. *American Control Conference*, 4062–4068.
8. Dubarry, M., & Liaw, B. Y. (2009). Identify capacity fading mechanism in a commercial LiFePO4 cell. *Journal of Power Sources*, 194(1), 541–549.
9. Hu, X., Li, S., & Peng, H. (2012). A comparative study of equivalent circuit models for Li-ion batteries. *Journal of Power Sources*, 198, 359–367.
10. Feng, X., et al. (2018). Thermal runaway mechanism of lithium ion battery for electric vehicles: a review. *Energy Storage Materials*, 10, 246–267.
11. Blair, N., et al. (2018). *System Advisor Model (SAM) General Description*. NREL/TP-6A20-70414.
12. IEC 62933-2-1:2017, *Electrical energy storage systems — Part 2-1: Unit parameters and testing methods*.
13. IEEE 1679.1-2017, *Guide for the Characterization and Evaluation of Lithium-Based Batteries in Stationary Applications*.
14. IEC 61850-7-420:2021, *Communication networks and systems for power utility automation — Part 7-420: Distributed energy resources logical nodes*.
