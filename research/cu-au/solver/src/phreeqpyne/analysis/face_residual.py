"""Resolve inferred inward exchange and regional equilibrium residuals, mol/grain."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import json
import math
import sys

from .vessel_balance import number, region_gate
from ..particle.verification import ELEMENTS, require, table, verify_manifest

STOPS = (3600., 86400., 345600., 777600.)
CHANNELS = (*ELEMENTS[:8], "H", "O", "charge_positive", "charge_negative", "water", "N", "Acetate")


@dataclass
class Balance:
    reported: float = 0.
    expected: float = 0.
    residual: float = 0.
    absolute_residuals: float = 0.
    absolute_exchange: float = 0.
    arithmetic: float = 0.

    def add(self, reported, expected, residual, absolute, allowance):
        require(all(math.isfinite(x) for x in (reported, expected, residual, absolute, allowance))
                and absolute >= abs(residual) and allowance >= 0, "invalid face balance")
        require(abs(math.fsum((reported, -expected, -residual))) <= allowance, "face residual mismatch")
        self.reported += reported
        self.expected += expected
        self.residual += residual
        self.absolute_residuals += absolute
        self.absolute_exchange += abs(expected)
        self.arithmetic += allowance

    def snapshot(self):
        status = ("zero" if self.expected == self.reported == self.absolute_residuals == 0
                  else "unresolved" if abs(self.expected) <= self.absolute_residuals + self.arithmetic
                  else "inward" if self.expected > 0 else "outward")
        return dict(reported_mol=self.reported, expected_mol=self.expected, residual_mol=self.residual,
                    absolute_regional_residuals_mol=self.absolute_residuals,
                    gross_expected_mol=self.absolute_exchange, arithmetic_mol=self.arithmetic,
                    direction=status)


def resolve_face_step(initial, final, pore, expected, residual, faces):
    """Verify both exact accounting identities. Displacement is positive to the bath."""
    m = len(initial)
    require(m and all(len(x) == m for x in (final, pore, expected, residual))
            and len(faces) == m+1 and faces[0] == 0., "invalid faces or nonzero centre")
    require(all(math.isfinite(x) for row in (initial, final, pore, expected, residual, faces)
                for x in row) and min(*initial, *final, *expected) >= 0, "invalid inventory")
    increments, errors, changes, scales = [], [], [], []
    result = [(0., 0., 0., 0., 0.)]
    for i, (old, new, sent, pre, err) in enumerate(zip(initial, final, pore, expected, residual)):
        scale = 256 * sys.float_info.epsilon * math.fsum(map(abs, (old, new, sent, pre, err)))
        require(abs(math.fsum((new, sent, -pre, -err))) <= scale, "before and after displacement")
        increments.append(pre-old)
        errors.append(err)
        changes.append(math.fsum((new, sent, -old)))
        scales.append(scale)
        allowance = math.fsum(scales)
        require(abs(faces[i+1]-math.fsum(changes)) <= allowance, "inconsistent shell increment")
        result.append((faces[i+1], math.fsum(increments), math.fsum(errors),
                       math.fsum(map(abs, errors)), allowance))
    return result


def _rows(stream, count, step, t):
    records = list(islice(stream, count))
    require(len(records) == count and all(int(row["step_index"]) == step
            and number(row, "time_s") == t for row in records), f"step {step} misaligned")
    return records


def _indexed(rows, name):
    require(all(int(row[name]) == i for i, row in enumerate(rows)), "index order")
    return rows


def audit(folder):
    files = verify_manifest(folder)
    doc = json.loads((folder/"summary.json").read_bytes())
    n = doc["accepted_steps"]
    m = doc["model_parameters"]["n_shells"]
    count = float(doc["geometry"]["count"])
    require(doc["all_original_controls_passed"] and n > 0 and m > 0 and count > 0, "unfinished run")
    weights = [1.] + [count]*m
    streams = {name: table(folder, name) for name in (
        "step_conservation_v6", "step_conservation_regions_v6", "particle_trajectory", "morph_ledger",
        "face_fluxes")}
    require(all(name+".csv" in files for name in streams), "missing evidence")
    previous = _indexed(_rows(streams["particle_trajectory"], m, 0, 0.), "shell_index")
    accum = {e: [Balance() for _ in range(m+1)] for e in ELEMENTS}
    last = peak = 0.
    snapshots, excursions = [], []
    for step in range(1, n+1):
        gate = list(islice(streams["step_conservation_v6"], len(ELEMENTS)))
        require([q["element"] for q in gate] == list(ELEMENTS), "incomplete gate")
        t = number(gate[0], "time_s")
        require(t > last and all(number(q, "time_s") == t and int(q["step_index"]) == step
                                 for q in gate), "gate time")
        require(not any(last < stop < t for stop in STOPS), "skipped observation")
        last = t
        after = _indexed(_rows(streams["particle_trajectory"], m, step, t), "shell_index")
        morph = _indexed(_rows(streams["morph_ledger"], m, step, t), "shell_index")
        require(all(q["basis"] == "per_particle" and number(q, "population_count") == count
                    for q in (*previous, *after)), "wrong basis")
        flux = {e: [] for e in ELEMENTS}
        for face in range(m+1):
            rows = _rows(streams["face_fluxes"], len(CHANNELS), step, t)
            require(all(q["channel"] == ch and int(q["face_index"]) == face and
                        q["sign_convention"] == "inward_positive_toward_particle_centre"
                        for ch, q in zip(CHANNELS, rows)), "face order or sign")
            for q in rows:
                if q["channel"] in flux:
                    flux[q["channel"]].append(number(q, "inward_mol_per_particle_interval"))
        for g in gate:
            e = g["element"]
            regions = _rows(streams["step_conservation_regions_v6"], m+1, step, t)
            ratio, _ = region_gate(g, regions, weights)
            peak = max(peak, ratio)
            shells = _indexed(regions[1:], "shell_index")
            initial = [number(q, f"total_{e}_mol") for q in previous]
            final = [number(q, f"total_{e}_mol") for q in after]
            moved = [number(q, f"transfer_{e}_mol_per_particle") for q in morph]
            pre = [number(q, "baseline_mol") for q in shells]
            error = [number(q, "residual_mol") for q in shells]
            data = resolve_face_step(initial, final, moved, pre, error, flux[e])
            for face, values in enumerate(data):
                acc = accum[e][face]
                acc.add(*values)
                if t in STOPS or step == n:
                    snapshots.append(dict(step=step, t_s=t, channel=e, face=face, shells=m, **acc.snapshot()))
            for k, err in enumerate(error):
                local = abs(err)/(1.e-6*pre[k]+1.e-16)
                if local > 1.:
                    excursions.append(dict(step=step, t_s=t, channel=e, shell=k,
                        local_ratio=local, step_ratio=ratio, residual_mol=err,
                        expected_inner_mol=data[k][1], expected_outer_mol=data[k+1][1],
                        reported_inner_mol=flux[e][k], reported_outer_mol=flux[e][k+1],
                        change_mol=final[k]-initial[k], displacement_mol=moved[k]))
        previous = after
    require(all(next(stream, None) is None for stream in streams.values()), "extra rows")
    return dict(steps=n, end_s=last, shells=m, peak_step_ratio=peak, excursions=len(excursions),
                checked=n*(m+1)*len(ELEMENTS)), snapshots, excursions
