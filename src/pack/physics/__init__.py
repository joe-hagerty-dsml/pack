"""Physical models: open-circuit voltage, equivalent circuit, thermal, aging.

The ordering is a dependency chain. Open-circuit voltage is the reference
every other model is written against; the equivalent circuit adds the
overpotentials that separate terminal voltage from it; the thermal model is
driven by the losses the equivalent circuit computes; and degradation is
driven by the temperature and the state of charge the first three produce.
"""

from pack.physics.degradation import DegradationModel, calendar_fade, cycle_fade
from pack.physics.ecm import ECMParameters, TheveninECM, identify_from_pulse
from pack.physics.ocv import OCVCurve, lfp_ocv, nmc_ocv, ocv_for
from pack.physics.thermal import LumpedThermal, bernardi_heat

__all__ = [
    "OCVCurve",
    "lfp_ocv",
    "nmc_ocv",
    "ocv_for",
    "ECMParameters",
    "TheveninECM",
    "identify_from_pulse",
    "bernardi_heat",
    "LumpedThermal",
    "DegradationModel",
    "calendar_fade",
    "cycle_fade",
]
