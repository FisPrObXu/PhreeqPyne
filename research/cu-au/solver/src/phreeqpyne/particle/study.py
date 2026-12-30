"""Materialize an auditable v7 one-factor design and a standard batch manifest."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from .configuration import read_config
from .runtime import DATABASE, MANIFEST_SHA256, RESOURCES, sha


def resolve(base, design, experiment, shells=4, dt=3600):
    spec = design["experiments"][experiment]
    cfg = {k: deepcopy(v) for k, v in base.items() if k not in ("stage_b", "description")}
    cfg["description"] = spec["scientific_question"]
    cfg["experiment"] = dict(spec, experiment_id=design["experiment_id"] + "/" + experiment,
                             synthetic=True, calibrated=False)
    n = design["numerical_configuration"]
    if shells not in n["mesh"] or dt not in n["dt_max_s"]:
        raise ValueError("unregistered mesh or time step")
    cfg["particle"]["n_shells"] = shells
    cfg["numerics"] = dict(profile=n["solver"], overrides=dict(solver_dt_max_s=dt))
    cfg["moving_boundary"].pop("label", None)
    cfg["moving_boundary"].pop("note", None)
    cfg["execution"] = dict(rollback=n["rollback"], nonlinear=n["nonlinear"])
    cfg["outputs"].pop("result_subdir", None)
    rate = cfg["rate_control"]
    rate.update(area_model="A0", label=experiment, note=spec["changed_factor"])
    if experiment == "M0":
        cfg["rate_control"] = {"enabled": False}
    elif experiment == "M1":
        pass
    elif experiment == "T1":
        cfg["chemistry"]["interfacial_transfer_m_per_s"] = spec["interfacial_transfer_m_per_s"]
    elif experiment == "M2":
        rate["area_model"] = "A1"
    elif experiment in ("G1", "G2"):
        rate.update(area_model="A1", initial_area_allocation="grain_by_moles")
        if experiment == "G2":
            if shells != 4 or cfg["particle"]["mesh_power"] != 1.0:
                raise ValueError("the fixed-area control requires four equal radial widths")
            # Replace the face-by-face allocation but preserve its total.
            rate["area_roughness"] *= sum((i/shells)**2 for i in range(1, shells+1))
    elif experiment == "M3":
        cfg["release"].update(t_half_h=360., t_half_d=15., label="synthetic_360h")
    elif experiment == "M4":
        rate["local_diffusion"]["enabled"] = True
    elif experiment == "M5":
        rate["pH_exponent"] = 0.5
    elif experiment in ("A2", "A3"):
        rate["area_model"] = experiment
    else:
        raise ValueError("unimplemented mechanism")
    return cfg


def write(path, doc):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(doc, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def materialize(args):
    design = read_config(args.config)
    if "inherits" in design:
        origin = args.config.parent / design["inherits"]
        sha(origin, design["inherits_sha256"])
        parent = read_config(origin)
        design = dict(parent, experiment_id=design["experiment_id"],
                      experiments={**parent["experiments"], **design["experiments"]})
    origin = (args.config.parent / design["baseline_configuration"]).resolve(strict=True)
    sha(origin, design["baseline_sha256"])
    sha(RESOURCES / "phases.csv", design["observation_sha256"])
    sha(args.runtime / "manifest.json", MANIFEST_SHA256)
    if design["runtime_manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("design references a different runtime")
    sha(args.runtime / DATABASE, design["database_sha256"])
    base = read_config(origin)
    selection = args.cases or list(design["experiments"])
    jobs, inputs = [], {}
    for case in selection:
        for mesh in args.shells:
            for dt in args.dt_max:
                label = f"{case}m{mesh}t{dt}"
                cfg = resolve(base, design, case, mesh, dt)
                if label in inputs:
                    raise ValueError("duplicate case")
                inputs[label] = cfg
                for group in args.series:
                    jobs.append(dict(id=label + group, config=label + ".json",
                                     series=group, hours=args.hours, interval_s=args.interval_s,
                                     audit=design["numerical_configuration"]["audit"]))
    if not 1 <= args.hours <= 480 or args.interval_s < 1 or len(set(args.series)) != len(args.series):
        raise ValueError("invalid hours, cadence or series")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, cfg in inputs.items():
        write(args.output / (name + ".json"), cfg)
    write(args.output / "batch.json", jobs)
    write(args.output / "design_identity.json", dict(protocol=sha(args.config), baseline=sha(origin),
          inputs={p.name: sha(p) for p in sorted(args.output.glob("*.json"))}))
    print(args.output / "batch.json")
    return 0


def register(sub):
    from .runtime import runtime_dir
    parser = sub.add_parser("design", help="resolve pinned single-factor scenarios for particle batch")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=runtime_dir())
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--series", nargs="+", choices=["A", "B"], default=["A", "B"])
    parser.add_argument("--shells", nargs="+", type=int, default=[4])
    parser.add_argument("--dt-max", nargs="+", type=int, default=[3600])
    parser.add_argument("--hours", type=int, default=2)
    parser.add_argument("--interval-s", type=int, default=86400)
    parser.set_defaults(func=materialize)
