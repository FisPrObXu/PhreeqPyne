"""Optional accepted-step export for exploration trajectories.

Collection is strictly observational: the driver calls :meth:`record` after an
accepted step and never mutates model, chemistry or runtime state.  Units and
missing-value sentinels are written next to the ledger so downstream analysis
does not infer them from column names.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phreeqpyne.icdr.linked import CHANNELS, ELEMENTS, STOICH, phase_amounts

PHASES = list(STOICH)
TRACK_ELEMENTS = (*ELEMENTS, "H", "O")
ATOMIC_MASS_G_MOL = {
    "Fe": 55.845, "Cu": 63.546, "S": 32.065, "O": 15.999, "Au": 196.966569,
}
PHASE_MOLAR_MASS_G_MOL = {
    p: sum(ATOMIC_MASS_G_MOL[e] * n for e, n in STOICH[p].items())
    for p in PHASES
}
DIAG_KEYS = (
    "pH", "pe", "water_activity", "ionic_strength_mol_kgw",
    "Fe2_mol_per_kgw", "Fe3_mol_per_kgw",
    "Sminus2_mol_per_kgw", "S6_mol_per_kgw",
    "la_AuHS", "la_Au(HS)2-",
)
MISSING = "NA"
UNITS = {
    "time_s": "s", "dt_s": "s",
    "radius_m": "m", "depth_m": "m",
    "reference_kg": "kg water",
    "water_kg": "kg", "water_fraction": "kg water / kg reference",
    "pH": "dimensionless (-log10 a_H+)", "pe": "dimensionless (Eh/(2.303RT/F))",
    "activity": "dimensionless molal activity", "molality": "mol/kgw",
    "phase_mol": "mol per representative particle (shells) or mol in vessel bulk",
    "element_aq_mol": "mol", "element_total_mol": "mol",
    "phase_element_mol": "mol", "charge_mol": "eq (positive/negative split channels)",
    "face_inward_mol_per_particle": "mol per representative particle per interval",
    "face_cumulative_inward_mol_per_particle": "mol per representative particle",
    "si": "dimensionless saturation index log10(IAP/K)",
    "phase_mol_fraction": "mol phase / total crystalline mineral mol in region",
    "phase_stoichiometric_wt_percent": (
        "calculated 100 * g phase / g total crystalline phases from stoichiometric "
        "molar mass; not an XRD measurement"),
    "phase_conversion_from_first_record": (
        "(mol_first - mol)/mol_first relative to the first accepted step recorded "
        "by this exporter; NA when that phase was initially zero"),
}
MISSING_SENTINEL = {
    "value": MISSING,
    "meaning": "diagnostic absent from the saved state or unavailable for this region",
}


def _diag_value(diag, key):
    value = diag.get(key)
    return MISSING if value is None else float(value)


def state_export_row(state, capacity: float, *, region: str, basis: str,
                     time_s: float, dt_s: float, step: int,
                     faces, count: float, shell=None,
                     radius_m=None):
    diag = state.diagnostics
    ph = phase_amounts(state.raw)
    amounts = [float(x) for x in state.amounts]
    phase_mol = {p: float(capacity) * float(ph.get(p, 0.0)) for p in PHASES}
    phase_element_mol = {
        e: {p: phase_mol[p] * STOICH[p].get(e, 0.0) for p in PHASES}
        for e in TRACK_ELEMENTS
    }
    aq_mol = {e: float(capacity) * amounts[CHANNELS.index(e)] for e in TRACK_ELEMENTS}
    total_mol = {
        e: aq_mol[e] + sum(phase_element_mol[e].values()) for e in TRACK_ELEMENTS
    }
    row = {
        "step": int(step), "time_s": float(time_s), "dt_s": float(dt_s),
        "region": region, "shell": shell, "basis": basis,
        "size_class": "single_100um", "count": float(count),
        "reference_kg": float(capacity),
    }
    if shell is not None:
        r_lo, r_hi = float(faces[shell]), float(faces[shell + 1])
        row.update({
            "r_low_m": r_lo, "r_high_m": r_hi,
            "depth_low_m": radius_m - r_hi, "depth_high_m": radius_m - r_lo,
        })
    else:
        row.update({"r_low_m": MISSING, "r_high_m": MISSING,
                    "depth_low_m": MISSING, "depth_high_m": MISSING})
    row["diagnostics"] = {k: _diag_value(diag, k) for k in DIAG_KEYS}
    row["si"] = {p: _diag_value(diag, "SI_" + p) for p in PHASES}
    row["phase_mol"] = phase_mol
    total_phase_mol = sum(phase_mol.values())
    phase_mass_g = {p: phase_mol[p] * PHASE_MOLAR_MASS_G_MOL[p] for p in PHASES}
    total_phase_mass_g = sum(phase_mass_g.values())
    row["phase_mol_fraction"] = {
        p: (phase_mol[p] / total_phase_mol if total_phase_mol > 0 else 0.0)
        for p in PHASES
    }
    row["phase_stoichiometric_wt_percent"] = {
        p: (100.0 * phase_mass_g[p] / total_phase_mass_g
            if total_phase_mass_g > 0 else 0.0)
        for p in PHASES
    }
    row["phase_element_mol"] = phase_element_mol
    row["element_aqueous_mol"] = aq_mol
    row["element_total_mol"] = total_mol
    row["water_mol_per_kg_reference"] = amounts[CHANNELS.index("water")]
    row["water_kg"] = float(capacity) * amounts[CHANNELS.index("water")]
    row["charge_positive_mol"] = amounts[CHANNELS.index("charge_positive")]
    row["charge_negative_mol"] = amounts[CHANNELS.index("charge_negative")]
    return row


class AcceptedStepExporter:
    """Append-only accepted-step ledger with sparse complete checkpoints."""

    def __init__(self, directory, *, metadata=None, sparse_every=0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "states").mkdir()
        self.sparse_every = int(sparse_every)
        self.step_index = 0
        self.previous = None
        self.cumulative_face = None
        self.initial_phase = None
        self._ledger = (self.directory / "accepted_steps.jsonl").open(
            "x", encoding="utf8")
        meta = {
            "schema": "pyneral.accepted_export.v1",
            "units": UNITS,
            "missing": MISSING_SENTINEL,
            "phases": PHASES,
            "elements": list(TRACK_ELEMENTS),
            "channels": list(CHANNELS),
            "note": (
                "Shell phase_mol and element totals are per representative particle; "
                "bulk totals are whole-vessel. Density-independent reference kg is "
                "the region water capacity. pH/pe are never linearly averaged. "
                "phase_stoichiometric_wt_percent is calculated from mol and is not "
                "an XRD weight fraction; phase_conversion_from_first_record is NA "
                "for phases absent at the first record."),
        }
        if metadata:
            meta["trajectory"] = metadata
        self.metadata = meta
        with (self.directory / "metadata.json").open("x", encoding="utf8") as f:
            json.dump(meta, f, indent=1, allow_nan=False)
            f.write("\n")

    def _rows(self, model, time_s, dt_s, step):
        item = model.classes[0]
        faces = np.asarray(item["geometry"].faces_m, dtype=float)
        radius = float(faces[-1])
        caps = [float(c) for c in item["capacities"]]
        count = float(item["count"])
        rows = [state_export_row(
            model.bulk, float(model.bulk_water_kg), region="bulk",
            basis="whole_vessel_bulk", time_s=time_s, dt_s=dt_s, step=step,
            faces=faces, count=1.0)]
        per_particle_total = {}
        for k, (state, cap) in enumerate(zip(item["states"], caps)):
            row = state_export_row(
                state, cap, region="shell", basis="per_representative_particle_shell",
                time_s=time_s, dt_s=dt_s, step=step, faces=faces, count=count,
                shell=k, radius_m=radius)
            rows.append(row)
            per_particle_total[k] = row["element_total_mol"]
        return rows, per_particle_total, faces, count

    def record(self, model, report, dt_s, *, save_state=False):
        time_s = float(model.time_s)
        self.step_index += 1
        step = int(self.step_index)
        rows, per_particle, faces, count = self._rows(model, time_s, float(dt_s), step)
        if self.initial_phase is None:
            self.initial_phase = {
                (r["region"], r["shell"]): dict(r["phase_mol"]) for r in rows}
        for row in rows:
            init = self.initial_phase[(row["region"], row["shell"])]
            row["phase_conversion_from_first_record"] = {
                p: (MISSING if init[p] <= 0.0 else
                    (init[p] - row["phase_mol"][p]) / init[p])
                for p in PHASES
            }
        n_shells = len(per_particle)
        face_rows = []
        if self.previous is None:
            delta_shell = {k: {e: 0.0 for e in TRACK_ELEMENTS} for k in range(n_shells)}
            cum_face = {k: {e: 0.0 for e in TRACK_ELEMENTS}
                        for k in range(n_shells + 1)}
        else:
            delta_shell = {
                k: {e: per_particle[k][e] - self.previous[k][e]
                    for e in TRACK_ELEMENTS}
                for k in range(n_shells)
            }
            if self.cumulative_face is None:
                cum_face = {k: {e: 0.0 for e in TRACK_ELEMENTS}
                            for k in range(n_shells + 1)}
            else:
                cum_face = {k: dict(v) for k, v in self.cumulative_face.items()}
        for face in range(n_shells + 1):
            for e in TRACK_ELEMENTS:
                if face == 0:
                    inward = 0.0
                else:
                    inward = float(sum(delta_shell[i][e] for i in range(face)))
                cum_face[face][e] += inward
                face_rows.append({
                    "step": step, "time_s": time_s, "dt_s": float(dt_s),
                    "face_index": face,
                    "face_kind": ("grain_centre" if face == 0 else
                                  ("particle_surface" if face == n_shells else
                                   "internal_face")),
                    "radius_m": float(faces[face]),
                    "area_m2": float(4.0 * np.pi * faces[face] ** 2),
                    "element": e,
                    "inward_mol_per_particle_interval": inward,
                    "inward_mol_per_particle_per_s": inward / float(dt_s),
                    "inward_mol_population_interval": inward * count,
                    "cumulative_inward_mol_per_particle": cum_face[face][e],
                })
        self.cumulative_face = cum_face
        record = {
            "step": step, "time_s": time_s, "dt_s": float(dt_s),
            "model_accepted_steps": int(model.accepted_steps),
            "rejected_total": int(model.rejected_total),
            "checks": {k: (None if v is None else bool(v))
                       for k, v in (report.get("checks") or {}).items()},
            "global_relative_drift": float(report["global_relative_drift"]),
            "water_defect_kg": float(report["water_defect_kg"]),
            "charge_defect_eq": float(report["charge_defect_eq"]),
            "transport_scaled_residual": float(report["transport_scaled_residual"]),
            "transport_audit": {
                k: report["transport_audit"][k] for k in
                ("passed", "per_row_max_relative", "global_max_scaled_residual",
                 "interface_max_scaled_residual")
            },
            "coupled_iterations": int(report["coupled_iterations"]),
            "cumulative_bulk_transport_mol": {
                CHANNELS[i]: float(v) for i, v in
                enumerate(report["bulk_transport_change_mol"])},
            "regions": rows,
            "faces": face_rows,
        }
        self._ledger.write(json.dumps(record, allow_nan=False) + "\n")
        self._ledger.flush()
        if save_state or (self.sparse_every and step % self.sparse_every == 0):
            path = self.directory / "states" / f"state_{step:04d}.json"
            with path.open("x", encoding="utf8") as f:
                json.dump(model.checkpoint(), f, allow_nan=False)
                f.write("\n")
        self.previous = per_particle
        return record

    def close(self):
        self._ledger.close()
