"""Net gold balance on a material shell, in mol per representative grain."""
from __future__ import annotations

import math
import sys

from .cu_au import change
from .face_residual import Balance
from ..particle.verification import require


def shell_step(initial_solid, final_solid, initial_pore, final_pore, displaced,
               residual, inner, outer, floor):
    """Positive exchange is inward on both faces, displacement positive outward."""
    for face in (inner, outer):
        Balance().add(*face)
    amounts = (initial_solid, final_solid, initial_pore, final_pore)
    require(all(0 <= v < math.inf for v in amounts)
            and all(math.isfinite(v) for v in (displaced, residual, floor)) and floor > 0,
            "invalid gold inventories or reporting floor")
    solid, pore = final_solid-initial_solid, final_pore-initial_pore
    expected = math.fsum((outer[1], -inner[1], -displaced, -pore, residual))
    scale = 256*sys.float_info.epsilon*math.fsum(map(abs, (*amounts, displaced, residual,
                                                           inner[1], outer[1])))
    require(abs(solid-expected) <= scale, "shell balance mismatch")
    side = Balance()
    side.add(*inner)
    return dict(delta_solid_mol=solid, delta_pore_mol=pore, displaced_mol=displaced,
                expected_inner_mol=inner[1], expected_outer_mol=outer[1],
                recorded_inner_mol=inner[0], recorded_outer_mol=outer[0],
                residual_mol=residual, arithmetic_mol=scale, sign=change(solid, floor),
                above_local_error=abs(solid)>abs(residual)+scale,
                inner_direction=side.snapshot()["direction"],
                inner_screen_mol=inner[3]+inner[4])


def simultaneous(interval):
    require(len(interval) >= 2, "at least two material shells required")
    outer = interval[-1]
    gains = [x for x in interval[:-1] if x["sign"] == "gain"]
    joint = outer["sign"] == "loss" and bool(gains)
    screened = (joint and outer["above_local_error"] and
                any(x["above_local_error"] for x in gains) and outer["inner_direction"] == "inward")
    return joint, screened
