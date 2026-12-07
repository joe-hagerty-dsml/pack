"""Regenerate every figure in the documentation.

    python docs/figures/make_figures.py

Each figure is written twice, once for a light background and once for a dark
one, because GitHub renders markdown in whichever theme the reader chose and a
single SVG cannot satisfy both. The markdown embeds them behind a ``<picture>``
element so the browser picks.

Every number plotted is computed by calling the library, never transcribed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids: without a fixed salt matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run.
matplotlib.rcParams["svg.hashsalt"] = "pack-docs"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pack.equipment import default_database  # noqa: E402
from pack.physics.degradation import DegradationModel  # noqa: E402
from pack.physics.ecm import ECMParameters, TheveninECM, identify_from_pulse  # noqa: E402
from pack.physics.ocv import lfp_ocv, nmc_ocv  # noqa: E402
from pack.physics.thermal import bernardi_heat  # noqa: E402
from pack.simulate import Fault, FaultKind, SiteSimulator  # noqa: E402
from pack.sku import get_sku  # noqa: E402

OUT = Path(__file__).parent

THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
        "s4": "#9b8ec4",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
        "s4": "#9085e9",
    },
}


def styled(mode, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def save(fig, name, mode):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


# ---------------------------------------------------------------------------
# 1. Why LFP state of charge cannot be read from voltage
# ---------------------------------------------------------------------------
def fig_observability(mode):
    """The central fact about monitoring an LFP system.

    The plateau is not a nuisance to be smoothed over - it is a statement
    that the measurement carries almost no information about the quantity
    everyone wants from it.
    """
    lfp, nmc = lfp_ocv(), nmc_ocv()
    z = np.linspace(0.02, 0.98, 400)

    fig, axes, t = styled(mode, figsize=(7.6, 4.6), ncols=2)
    left, right = axes

    for curve, shade, label in ((lfp, t["s1"], "LFP"), (nmc, t["s2"], "NMC")):
        left.plot(100 * z, curve(z), color=shade, linewidth=2.0, label=label)
    lo, hi = lfp.plateau_bounds()
    left.axvspan(100 * lo, 100 * hi, color=t["s1"], alpha=0.10, linewidth=0)
    rise = 1000 * float(lfp(hi) - lfp(lo))
    left.annotate(
        f"plateau {100 * lo:.0f}-{100 * hi:.0f}%\n{rise:.0f} mV across it",
        xy=(100 * (lo + hi) / 2, float(lfp((lo + hi) / 2))),
        xytext=(0, -42),
        textcoords="offset points",
        ha="center",
        color=t["s1"],
        fontsize=9,
        fontweight="bold",
    )
    left.set_xlabel("state of charge (%)")
    left.set_ylabel("open-circuit voltage (V)")
    title(left, "Two chemistries, two different problems", t)
    legend(left, t, loc="upper left")

    for curve, shade, label in ((lfp, t["s1"], "LFP"), (nmc, t["s2"], "NMC")):
        sigma = curve.soc_uncertainty_from_voltage(z, voltage_sigma_v=0.005)
        right.plot(100 * z, 100 * sigma, color=shade, linewidth=2.0, label=label)
    worst = 100 * float(lfp.soc_uncertainty_from_voltage(0.6, voltage_sigma_v=0.005))
    right.set_xlabel("state of charge (%)")
    right.set_ylabel("state-of-charge uncertainty (%)")
    right.set_ylim(0, 12)
    title(right, f"A 5 mV error leaves LFP {worst:.0f}% uncertain", t)
    legend(right, t, loc="upper center")
    save(fig, "soc-observability", mode)


# ---------------------------------------------------------------------------
# 2. What a SCADA archive can and cannot measure
# ---------------------------------------------------------------------------
def fig_cadence(mode):
    """The split between ohmic and charge-transfer resistance is not
    identifiable at SCADA cadence. Their sum is. Trend the sum."""
    ocv = lfp_ocv()
    params = ECMParameters(r0_ohm=0.25e-3, r1_ohm=0.18e-3, c1_farad=4000.0)
    model = TheveninECM(ocv=ocv, params=params, capacity_ah=280.0)
    truth_r0, truth_total = params.r0_ohm, params.r0_ohm + params.r1_ohm

    cadences = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    r0, total = [], []
    for dt in cadences:
        current = np.concatenate(
            [np.zeros(max(2, int(5 / dt))), np.full(max(8, int(10 / dt)), 140.0)]
        )
        out = model.simulate(current, dt_s=float(dt), soc0=0.5, temperature_c=25.0)
        ident = identify_from_pulse(
            np.arange(current.size) * dt,
            out["voltage"],
            current,
            ocv=ocv,
            capacity_ah=280.0,
            soc0=0.5,
        )
        r0.append(100 * (ident.r0_ohm / truth_r0 - 1.0))
        total.append(100 * (ident.r_total_ohm / truth_total - 1.0))

    fig, ax, t = styled(mode, figsize=(7.4, 4.2))
    ax.semilogx(
        cadences, r0, color=t["s2"], linewidth=2.2, marker="o", markersize=5, label="$R_0$ alone"
    )
    ax.semilogx(
        cadences, total, color=t["s1"], linewidth=2.2, marker="o", markersize=5, label="$R_0 + R_1$"
    )
    ax.axhline(0, color=t["ink"], linewidth=1.0, linestyle="--")
    ax.axvline(params.tau1_s, color=t["ink2"], linewidth=1.2, linestyle=":")
    ax.annotate(
        f"charge-transfer\ntime constant\n{params.tau1_s:.2f} s",
        xy=(params.tau1_s, 45),
        xytext=(6, 0),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_xlabel("sampling interval (s)")
    ax.set_ylabel("error against truth (%)")
    title(
        ax,
        f"The sum holds to {max(abs(x) for x in total):.1f}% while $R_0$ drifts to {max(r0):.0f}%",
        t,
    )
    legend(ax, t, loc="upper left")
    save(fig, "resistance-cadence", mode)


# ---------------------------------------------------------------------------
# 3. The heat term an I-squared-R model leaves out
# ---------------------------------------------------------------------------
def fig_heat(mode):
    cell = get_sku("generic_lfp_20ft").cell
    dudt = float(lfp_ocv().dudt(0.5))
    rates = np.linspace(0.05, 1.5, 120)

    fig, axes, t = styled(mode, figsize=(7.6, 4.2), ncols=2)
    left, right = axes

    for sign, shade, label in ((1, t["s2"], "discharge"), (-1, t["s1"], "charge")):
        irr, rev, tot = [], [], []
        for c in rates:
            i = c * cell.capacity_ah
            h = bernardi_heat(sign * i, i * cell.internal_resistance_ohm, 25.0, dudt)
            irr.append(float(h["irreversible_w"]))
            rev.append(float(h["reversible_w"]))
            tot.append(float(h["total_w"]))
        left.plot(rates, tot, color=shade, linewidth=2.2, label=f"{label}, total")
        left.plot(
            rates, rev, color=shade, linewidth=1.3, linestyle="--", label=f"{label}, reversible"
        )
    left.plot(
        rates, irr, color=t["ink2"], linewidth=1.3, linestyle=":", label="irreversible ($I^2R$)"
    )
    left.axhline(0, color=t["ink"], linewidth=1.0)
    left.set_xlabel("C-rate")
    left.set_ylabel("heat per cell (W)")
    title(left, "Charge can be net endothermic at low rate", t)
    legend(left, t, loc="upper left", ncol=1)

    ratio = []
    for c in rates:
        i = c * cell.capacity_ah
        h = bernardi_heat(i, i * cell.internal_resistance_ohm, 25.0, dudt)
        ratio.append(abs(float(h["reversible_w"])) / float(h["irreversible_w"]))
    right.plot(rates, ratio, color=t["s3"], linewidth=2.2)
    right.axhline(1.0, color=t["ink"], linewidth=1.0, linestyle="--")
    right.set_yscale("log")
    right.set_xlabel("C-rate")
    right.set_ylabel("reversible / irreversible")
    at02 = ratio[int(np.argmin(np.abs(rates - 0.2)))]
    title(right, f"The ratio scales as 1/I: {at02:.1f}x at 0.2 C", t)
    save(fig, "heat-generation", mode)


# ---------------------------------------------------------------------------
# 4. What a capacity history can and cannot identify
# ---------------------------------------------------------------------------
def fig_identifiability(mode):
    days = np.arange(0, 365 * 12, 30.0)
    # A cycle-dominated asset. The ratio deliberately differs from the
    # library default, so the unidentifiable fit cannot land on the right
    # split by resembling its own prior.
    truth = DegradationModel(k_calendar=0.0012, k_cycle=5.0e-4)
    swing = 25.0 + 10.0 * np.sin(2 * np.pi * days / 365.25)

    flat_obs = truth.project(days, temperature_c=25.0, soc_mean=0.6)
    swing_obs = truth.project(days, temperature_c=swing, soc_mean=0.6)
    flat_fit = DegradationModel().fit(
        days, flat_obs.capacity_fraction, temperature_c=25.0, soc_mean=0.6
    )
    swing_fit = DegradationModel().fit(
        days, swing_obs.capacity_fraction, temperature_c=swing, soc_mean=0.6
    )

    fig, axes, t = styled(mode, figsize=(7.6, 4.3), ncols=2)
    left, right = axes

    years = days / 365.25
    left.plot(
        years, 100 * flat_obs.capacity_fraction, color=t["ink2"], linewidth=2.4, label="observed"
    )
    refit = flat_fit.project(days, temperature_c=25.0, soc_mean=0.6)
    left.plot(
        years,
        100 * refit.capacity_fraction,
        color=t["s1"],
        linewidth=1.4,
        linestyle="--",
        label="fitted total",
    )
    left.plot(
        years,
        100 * (1 - refit.calendar_fade),
        color=t["s2"],
        linewidth=1.0,
        alpha=0.8,
        label="its calendar component",
    )
    left.plot(
        years,
        100 * (1 - refit.cycle_fade),
        color=t["s3"],
        linewidth=1.0,
        alpha=0.8,
        label="its cycle component",
    )
    left.set_xlabel("years")
    left.set_ylabel("capacity (%)")
    title(
        left,
        f"Constant duty: total exact, split arbitrary\n"
        f"condition number {flat_fit.fit_condition_number:.0e}",
        t,
    )
    legend(left, t, loc="lower left")

    names = ["$k_{cal}$", "$k_{cyc}$"]
    x = np.arange(2)
    truth_vals = np.array([truth.k_calendar, truth.k_cycle])
    flat_vals = np.array([flat_fit.k_calendar, flat_fit.k_cycle]) / truth_vals
    swing_vals = np.array([swing_fit.k_calendar, swing_fit.k_cycle]) / truth_vals
    right.bar(
        x - 0.2, flat_vals, width=0.38, color=t["s2"], linewidth=0, label="constant temperature"
    )
    right.bar(x + 0.2, swing_vals, width=0.38, color=t["s3"], linewidth=0, label="seasonal swing")
    right.axhline(1.0, color=t["ink"], linewidth=1.2, linestyle="--")
    right.set_xticks(x)
    right.set_xticklabels(names, fontsize=11)
    right.set_ylabel("recovered / true")
    title(
        right,
        f"Only a swing recovers the split: condition\n"
        f"{flat_fit.fit_condition_number:.0e} against {swing_fit.fit_condition_number:.0f}",
        t,
    )
    legend(right, t, loc="upper left")
    save(fig, "fade-identifiability", mode)


# ---------------------------------------------------------------------------
# 5. Sizing a converter by its datasheet
# ---------------------------------------------------------------------------
def fig_pcs(mode):
    db = default_database()
    small = db.get("2 MW utility PCS")
    large = db.get("3.6 MW integrated PCS")

    fig, axes, t = styled(mode, figsize=(7.6, 4.2), ncols=2)
    left, right = axes

    frac = np.linspace(0.02, 1.0, 200)
    for pcs, shade, label in ((small, t["s1"], "2.0 MW"), (large, t["s2"], "3.6 MW")):
        curve = pcs.efficiency_curve(frac)
        left.plot(
            100 * frac,
            100 * curve["efficiency"],
            color=shade,
            linewidth=2.2,
            label=f"{label} converter",
        )
    left.set_ylim(80, 100)
    left.set_xlabel("load, % of rating")
    left.set_ylabel("conversion efficiency (%)")
    title(left, "Fixed self-consumption dominates at low load", t)
    legend(left, t, loc="lower right")

    rng = np.random.default_rng(0)
    duties = {
        "arbitrage": np.where(rng.random(8760) < 0.25, 1.85e6 * rng.uniform(0.7, 1.0, 8760), 0.0),
        "regulation": 1.85e6 * rng.uniform(0.0, 0.12, 8760),
    }
    x = np.arange(len(duties))
    for i, (pcs, shade, label) in enumerate(
        ((small, t["s1"], "2.0 MW"), (large, t["s2"], "3.6 MW"))
    ):
        vals = [100 * db.energy_weighted_efficiency(pcs.name, d) for d in duties.values()]
        right.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=shade, linewidth=0, label=label)
        for xi, v in zip(x + (i - 0.5) * 0.38, vals, strict=True):
            right.annotate(
                f"{v:.1f}",
                xy=(xi, v),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                color=t["ink2"],
                fontsize=9,
            )
    penalty = 100 * (
        db.energy_weighted_efficiency(small.name, duties["regulation"])
        - db.energy_weighted_efficiency(large.name, duties["regulation"])
    )
    right.set_xticks(x)
    right.set_xticklabels(list(duties), fontsize=9)
    right.set_ylim(75, 102)
    right.set_ylabel("energy-weighted efficiency (%)")
    title(right, f"Oversizing costs {penalty:.0f} points on regulation duty", t)
    legend(right, t, loc="lower left")
    save(fig, "pcs-sizing", mode)


# ---------------------------------------------------------------------------
# 6. Telling faults apart
# ---------------------------------------------------------------------------
def fig_fault_signatures(mode):
    """Each fault moves a different pair of quantities. That separation is
    what makes diagnosis possible rather than merely detection."""
    sim = SiteSimulator(seed=3)
    n = 48 * 60
    hours = np.arange(n) / 60.0
    h = hours % 24
    power = np.where((h > 17) & (h < 21), 900e3, np.where((h > 10) & (h < 14), -900e3, 0.0))
    topo = sim.sku.topology
    # Cell 0 of the module, because that is the one the BMS instruments. A
    # fault on any of the other 51 does not reach telemetry at all, which is
    # a separate and equally important finding - see the user guide.
    rack, module, cell = 2, 3, 0
    tgt = rack * topo.cells_per_rack + module * topo.cells_per_module + cell

    base = sim.run(power, dt_s=60.0, ambient_c=25.0, soc0=0.5)
    load = int(np.argmax(base.ac_power_w))
    rest = int(np.argmax((np.abs(base.ac_power_w) < 1) & (np.arange(n) > 36 * 60)))

    cases = [
        ("resistance 3x", FaultKind.CELL_RESISTANCE_GROWTH, 3.0),
        ("soft short 0.9 A", FaultKind.CELL_SELF_DISCHARGE, 0.9),
        ("capacity -25%", FaultKind.CELL_CAPACITY_FADE, 0.25),
        ("sense offset 20 mV", FaultKind.VOLTAGE_SENSE_OFFSET, 0.02),
    ]
    names, dv_load, dv_rest, dsoc = [], [], [], []
    for label, kind, sev in cases:
        f = Fault(
            kind=kind,
            onset_s=6 * 3600,
            severity=sev,
            ramp_s=3 * 3600,
            rack=rack,
            module=module,
            cell=cell,
        )
        r = sim.run(power, dt_s=60.0, ambient_c=25.0, soc0=0.5, faults=[f])
        names.append(label)
        # Telemetry, not ground truth. A sense-wire offset never touches the
        # cell - it only moves the reading - so comparing true voltages would
        # show nothing for it, and the whole point is that in telemetry it is
        # indistinguishable from real imbalance until load and rest are
        # compared.
        chan = f"SITE.ENC01.RACK{rack:02d}.MOD{module:02d}.CELL{cell:03d}.cell_voltage"
        meas, ref = r.telemetry[chan], base.telemetry[chan]
        dv_load.append(1000 * float(meas[load] - ref[load]))
        dv_rest.append(1000 * float(meas[rest] - ref[rest]))
        dsoc.append(100 * float(r.cell_soc[rest, tgt] - base.cell_soc[rest, tgt]))

    fig, axes, t = styled(mode, figsize=(7.8, 4.3), ncols=2)
    left, right = axes
    y = np.arange(len(names))
    left.barh(y - 0.2, dv_load, height=0.36, color=t["s2"], linewidth=0, label="under load")
    left.barh(y + 0.2, dv_rest, height=0.36, color=t["s1"], linewidth=0, label="at rest")
    left.axvline(0, color=t["ink"], linewidth=1.0)
    left.set_yticks(y)
    left.set_yticklabels(names, fontsize=9)
    left.invert_yaxis()
    left.grid(False, axis="y")
    left.set_xlabel("voltage deviation from healthy (mV)")
    title(left, "Load against rest separates resistance from a\nsense offset", t)
    legend(left, t, loc="lower right")

    right.barh(y, dsoc, color=[t["s3"] if abs(v) > 1 else t["ink2"] for v in dsoc], linewidth=0)
    right.axvline(0, color=t["ink"], linewidth=1.0)
    right.set_yticks(y)
    right.set_yticklabels([])
    right.invert_yaxis()
    right.grid(False, axis="y")
    right.set_xlabel("state-of-charge deviation at rest (%)")
    title(right, "and the sign separates charge lost from capacity lost", t)
    save(fig, "fault-signatures", mode)


FIGURES = {
    "soc-observability": fig_observability,
    "resistance-cadence": fig_cadence,
    "heat-generation": fig_heat,
    "fade-identifiability": fig_identifiability,
    "pcs-sizing": fig_pcs,
    "fault-signatures": fig_fault_signatures,
}


def main() -> None:
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
