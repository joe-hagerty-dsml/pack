"""Telemetry contract tests, with the deadband question front and center."""

import numpy as np
import pytest

from pack.telemetry import PointName, Quality, TelemetryFrame, signal


def frame(n=600, dt=1.0):
    t = np.arange(n) * dt
    rng = np.random.default_rng(0)
    vals = np.column_stack(
        [3.25 + 0.01 * rng.standard_normal(n) for _ in range(3)] + [25.0 + rng.standard_normal(n)]
    )
    ch = [
        "S1.ENC01.RACK01.MOD01.CELL001.cell_voltage",
        "S1.ENC01.RACK01.MOD01.CELL002.cell_voltage",
        "S1.ENC01.RACK01.MOD02.CELL003.cell_voltage",
        "S1.ambient_temperature",
    ]
    return TelemetryFrame(t, vals, ch)


# ----------------------------------------------------------------------
# point names
# ----------------------------------------------------------------------
def test_point_name_round_trips():
    p = PointName.parse("SITE1.ENC02.RACK07.MOD03.CELL118.cell_voltage")
    assert (p.enclosure, p.rack, p.module, p.cell) == (2, 7, 3, 118)
    assert p.as_tag() == "SITE1.ENC02.RACK07.MOD03.CELL118.cell_voltage"


def test_point_name_finds_its_container():
    p = PointName.parse("SITE1.ENC02.RACK07.MOD03.CELL118.cell_voltage")
    assert p.parent("rack").as_tag() == "SITE1.ENC02.RACK07"
    assert p.parent("enclosure").as_tag() == "SITE1.ENC02"


def test_unknown_signal_in_a_tag_is_rejected():
    with pytest.raises(KeyError, match="unknown signal"):
        PointName.parse("SITE1.RACK01.not_a_measurand")


def test_unrecognised_level_token_is_rejected():
    with pytest.raises(ValueError, match="unrecognised level token"):
        PointName.parse("SITE1.SHELF03.cell_voltage")


# ----------------------------------------------------------------------
# construction and validation
# ----------------------------------------------------------------------
def test_duplicate_timestamps_are_rejected():
    """Two values at one instant means a merge went wrong upstream, and
    every integral computed afterwards is wrong by the duplicate."""
    t = np.array([0.0, 1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="strictly increase"):
        TelemetryFrame(t, np.ones((4, 1)), ["S1.ac_power"])


def test_out_of_range_values_are_flagged_not_dropped():
    """A 48 V cell is a scaling error, and the flag is how it gets found."""
    t = np.arange(5.0)
    v = np.array([3.2, 3.2, 48.0, 3.2, 3.2])
    f = TelemetryFrame(t, v.reshape(-1, 1), ["S1.ENC01.RACK01.MOD01.CELL001.cell_voltage"])
    flags = f.quality[:, 0]
    assert flags[2] & int(Quality.OUT_OF_RANGE)
    assert not flags[0] & int(Quality.OUT_OF_RANGE)
    assert f.values[2, 0] == 48.0, "the value must survive so the cause can be seen"


def test_nan_is_missing_not_zero():
    t = np.arange(4.0)
    f = TelemetryFrame(t, np.array([1.0, np.nan, 3.0, 4.0]).reshape(-1, 1), ["S1.ac_power"])
    assert f.quality[1, 0] & int(Quality.MISSING)


def test_quality_usable_excludes_invented_values():
    assert Quality.GOOD.usable
    assert Quality.STALE.usable, "a held value is still a measurement"
    assert not Quality.SUBSTITUTED.usable
    assert not Quality.COMMS_LOST.usable
    assert not Quality.MISSING.usable


# ----------------------------------------------------------------------
# selection
# ----------------------------------------------------------------------
def test_select_gathers_a_whole_population():
    f = frame()
    cells = f.select("cell_voltage")
    assert cells.n_channels == 3
    assert cells.n_samples == f.n_samples


def test_select_on_an_absent_signal_raises():
    with pytest.raises(KeyError, match="no channels carry"):
        frame().select("coolant_flow")


def test_units_come_from_the_signal_definition():
    f = frame()
    units = f.units()
    assert units["S1.ambient_temperature"] == "degC"
    assert signal("cell_voltage").unit == "V"


# ----------------------------------------------------------------------
# resampling: the deadband question
# ----------------------------------------------------------------------
def test_hold_reconstruction_does_not_invent_a_ramp():
    """A historian writes on deadband, so between writes the value is known
    to have stayed inside the band. Interpolating draws a transition the
    deadband has already ruled out."""
    t = np.array([0.0, 10.0, 20.0])
    v = np.array([0.0, 100.0, 100.0])
    f = TelemetryFrame(t, v.reshape(-1, 1), ["S1.ac_power"])

    held = f.resample(1.0, how="hold")
    mid = held.values[5, 0]
    assert mid == 0.0, "a zero-order hold stays at the last reported value"

    ramped = f.resample(1.0, how="linear")
    assert ramped.values[5, 0] == pytest.approx(50.0)


def test_hold_marks_long_held_samples_stale():
    t = np.array([0.0, 60.0])
    f = TelemetryFrame(t, np.array([5.0, 7.0]).reshape(-1, 1), ["S1.ac_power"])
    out = f.resample(1.0, how="hold")
    assert out.quality[30, 0] & int(Quality.STALE)
    assert not out.quality[0, 0] & int(Quality.STALE)


def test_resample_lands_on_a_regular_grid():
    f = frame(n=100, dt=1.0)
    out = f.resample(5.0)
    assert np.allclose(np.diff(out.time_s), 5.0)
    assert out.meta["reconstruction"] == "hold"


def test_resample_rejects_a_bad_reconstruction():
    with pytest.raises(ValueError, match="hold.*linear"):
        frame().resample(1.0, how="spline")


# ----------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------
def test_quality_report_sums_sensibly():
    f = frame()
    report = f.quality_report()
    assert report["GOOD"] == pytest.approx(1.0)


def test_describe_renders():
    text = frame().describe()
    assert "samples" in text and "cell_voltage" in text
