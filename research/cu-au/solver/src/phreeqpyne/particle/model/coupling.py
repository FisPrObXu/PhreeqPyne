"""Stage B adapter: frozen v6 single-step conservation gate + rate-control v3.

The conservation mixin, schemas and gating criteria are imported unchanged from
the frozen ``stage10_stepcons_v6.py``. Only the vessel base is replaced by the
Stage B ``Stage10RateControlledVesselV3`` so the v6 single-step element
conservation hard gate and audit outputs remain identical to Stage A.
"""
from __future__ import annotations

import sys
from pathlib import Path


from .rate_control import Stage10RateControlledVesselV3  # noqa: E402
from .conservation import StepConservationMixinV6  # noqa: E402


class Stage10StepConsRateControlledVesselV6V3(
        StepConservationMixinV6, Stage10RateControlledVesselV3):
    """Stage B rate-controlled vessel under the unchanged v6 conservation gate."""


__all__ = ["Stage10StepConsRateControlledVesselV6V3"]
