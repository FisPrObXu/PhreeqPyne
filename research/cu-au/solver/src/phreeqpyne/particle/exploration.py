"""Optional exploration checks. These never assign P0 status or change engine settings."""
from dataclasses import dataclass
from math import isfinite


def phase_deviation_pp(model_mass_g, target_wt_pct, soft_band_pp):
    """Five-phase comparison only, on the same basis. Return distances, never acceptance."""
    if (model_mass_g.keys() != target_wt_pct.keys() or not model_mass_g
            or not isfinite(soft_band_pp) or soft_band_pp <= 0
            or not all(isfinite(v) and v >= 0 for v in model_mass_g.values())
            or not all(isfinite(v) and 0 <= v <= 100 for v in target_wt_pct.values())
            or abs(sum(target_wt_pct.values())-100) > 0.5):
        raise ValueError('invalid mass or reference basis')
    total = sum(model_mass_g.values())
    if not isfinite(total) or total <= 0:
        raise ValueError('undefined mass fraction')
    delta = {p: 100*(model_mass_g[p]/total)-v for p,v in target_wt_pct.items()}
    return {p: (d, max(0., abs(d)-soft_band_pp)) for p,d in delta.items()}


@dataclass(frozen=True)
class Explore:
    solver_rtol: float
    linear_iteration_cap: int
    original_transport_scaled_residual_max: float
    local_element_rtol: float
    local_water_mol_per_kg: float
    global_element_residual_max: float
    cumulative_charge_rtol: float
    storage_water_rtol: float
    max_rejections: int
    reject_factor: float
    growth_factor: float

    def __post_init__(self):
        if any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("positive finite controls required")
        if (type(self.linear_iteration_cap) is not int or type(self.max_rejections) is not int
                or not self.reject_factor < 1 < self.growth_factor):
            raise ValueError("invalid limits")

    def local_limit_mol(self, expected_mol, water_kg):
        if not isfinite(water_kg) or water_kg <= 0 or not isfinite(expected_mol) or expected_mol < 0:
            raise ValueError("invalid local inputs")
        return self.local_element_rtol * expected_mol + self.local_water_mol_per_kg * water_kg

    def step(self, dt_s, *, accepted, previous_rejections, max_dt_s, remaining_s):
        """Caller must commit or fully roll back first. None means stop and report."""
        if (not all(isfinite(x) and x > 0 for x in (dt_s, max_dt_s, remaining_s))
                or type(accepted) is not bool or type(previous_rejections) is not int
                or not 0 <= previous_rejections < self.max_rejections):
            raise ValueError("invalid proposal")
        if not accepted and previous_rejections + 1 >= self.max_rejections:
            return None
        proposal = min(dt_s * (self.growth_factor if accepted else self.reject_factor),
                       max_dt_s, remaining_s)
        return proposal if proposal > 0 else None

    def screen(self, *, global_drift, water_defect_kg, water_scale_kg, charge_defect_eq,
               charge_scale_eq, local_rows=None, scaled_transport=None, iterative=None):
        """Return per-check results. None means unavailable, never a pass.

        Local rows are (residual mol, expected mol, water kg). Iterative input is
        (relative residual, iterations) for an iterative linear system only.
        """
        def within(value, threshold):
            if not isfinite(value) or not isfinite(threshold) or threshold < 0:
                raise ValueError('invalid residual or threshold')
            return abs(value) <= threshold

        if not isfinite(water_scale_kg) or water_scale_kg <= 0 or not isfinite(charge_scale_eq) or charge_scale_eq < 0:
            raise ValueError("invalid scales")
        checks = dict(global_elements=within(global_drift, self.global_element_residual_max),
                      water=within(water_defect_kg, water_scale_kg * self.storage_water_rtol),
                      charge=within(charge_defect_eq, charge_scale_eq * self.cumulative_charge_rtol)
                      if charge_scale_eq else None, local_elements=None, transport=None, linear=None)
        if scaled_transport is not None:
            checks['transport'] = within(scaled_transport, self.original_transport_scaled_residual_max)
        if local_rows is not None:
            rows = [within(error, self.local_limit_mol(expected, kg)) for error, expected, kg in local_rows]
            checks['local_elements'] = all(rows) if rows else None
        if iterative is not None:
            residual, count = iterative
            if type(count) is not int or count < 0:
                raise ValueError('invalid linear iteration count')
            checks['linear'] = within(residual, self.solver_rtol) and count <= self.linear_iteration_cap
        return checks
