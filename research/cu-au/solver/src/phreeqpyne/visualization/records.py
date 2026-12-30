"""A compact view of checked, accepted states only. No chemistry or interpolation."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from ..particle.verification import require

PHASES = ("Hem", "Ccp", "Bn", "Py", "Mag", "Cc", "Cu", "Au")
COPPER = ("Ccp", "Bn", "Cc", "Cu")
ELEMENTS = ("Cu", "Fe", "S", "Au")
COLORS = dict(Hem="#b54b36", Ccp="#e8a21b", Bn="#654684", Py="#007c83", Mag="#314966",
              Cc="#986047", Cu="#8d5600", Au="#5a7434", Pore="#cde6f2")


def digest(file):
    with file.open("rb") as f:
        h = sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def checked(folder):
    """Older release exports use the enclosing experiment's per-file manifest."""
    files = ("metadata.json", "grain.csv", "shell.csv")
    sums = {name: digest(folder/name) for name in files}
    meta = json.loads((folder/"metadata.json").read_bytes())
    require(meta["verification"]["verification_status"] == "NUMERICAL_PASS", "unverified run")
    manifest = folder.parent/"SHA256SUMS"
    if manifest.is_file():
        refs = dict(reversed(line.split("  ", 1)) for line in manifest.read_text("utf8").splitlines())
        if folder.name+"/metadata.json" in refs or "table_sha256" not in meta:
            for key, checksum in sums.items():
                require(refs.get(folder.name+"/"+key) == checksum, "changed release "+key)
    if "table_sha256" in meta:
        for key in files[1:]:
            require(meta["table_sha256"].get(key) == sums[key], "changed "+key)
    else:
        require(manifest.is_file(), "missing table digests, run particle analyze again")
    return meta, sums


def value(row, name, *, nullable=False):
    if nullable and row[name] == "":
        return None
    n = float(row[name])
    require(math.isfinite(n), "non-finite "+name)
    return n


def solid(row):
    five = [value(row, k+"_wt_pct", nullable=True) for k in PHASES[:5]]
    defined = value(row, "M5_g") > 0
    if defined:
        require(all(v is not None and v >= 0 for v in five) and abs(sum(five)-100.) <= 1e-9,
                "five-phase mass fraction")
    else:
        require(all(v is None for v in five), "undefined mass denominator")
    return {k+"_wt_pct": v for k, v in zip(PHASES, five)}


def local(row, radius, lo, k):
    hi = value(row, "outer_um")
    require(int(row["shell"]) == k and value(row, "inner_um") == lo and hi > lo, "shell order")
    vol = 4*math.pi/3*(hi**3-lo**3)*1e-18
    phase = {key+"_vol_pct": 100*value(row, key+"_m3")/vol for key in PHASES}
    phase["Pore_vol_pct"] = 100*value(row, "phi")
    # Display check in percentage points for rounded radius and volume columns.
    # Never rescale the solids to force closure or use this as a solver gate.
    require(min(phase.values()) >= 0 and abs(math.fsum(phase.values())-100.) <= 1e-5,
            "geometric volume discrepancy")
    delta = value(row, "delta_Ccp_Bn_pp", nullable=True)
    weights = solid(row)
    if weights["Ccp_wt_pct"] is not None:
        require(delta == weights["Ccp_wt_pct"]-weights["Bn_wt_pct"], "incorrect Ccp and Bn contrast")
    else:
        require(delta is None, "undefined contrast")
    return dict(shell=k, inner_um=lo, outer_um=hi, r_R_low=lo/radius, r_R_high=hi/radius,
                depth_near_um=radius-hi, depth_far_um=radius-lo, X_Hem=value(row, "X_Hem", nullable=True),
                delta_Ccp_Bn_pp=delta, pH=value(row, "pH"), pe=value(row, "pe"), **weights, **phase)


@dataclass
class History:
    metadata: dict
    checksums: dict
    grain: list[dict]
    layers: list[list[dict]]


def history(folder: Path) -> History:
    meta, sums = checked(folder)
    verified = meta["verification"]
    m = verified["shells"]
    grains, layers = [], []
    with ((folder/"grain.csv").open(encoding="utf-8-sig", newline="") as gf,
          (folder/"shell.csv").open(encoding="utf-8-sig", newline="") as sf):
        shells = csv.DictReader(sf)
        for i, g in enumerate(csv.DictReader(gf)):
            t = value(g, "t_s")
            require(int(g["step"]) == i and (t > grains[-1]["t_s"] if i else t == 0.), "time order")
            radius = value(g, "R_um")
            require(radius > 0, "non-positive radius")
            shared = dict(step=i, t_s=t, t_h=t/3600, t_d=t/86400)
            grain = dict(**shared, R_um=radius, X_Hem=value(g, "X_Hem"),
                         porosity=value(g, "porosity"), **solid(g),
                         cumulative_S_release_mol_vessel=value(g, "cumulative_S_release_mol_vessel"))
            for phase in COPPER:
                name = "Cu_in_"+phase+"_mol"
                grain[name] = value(g, name)
            for e in ELEMENTS:
                name = e+"_fixed_fraction"
                grain[name] = value(g, name, nullable=True)
                grain[name+"_status"] = g[name+"_status"]
                require((grain[name] is None) == (g[name+"_status"] != "defined"), "fraction flag")
            layer, lo = [], 0.
            for k in range(m):
                row = next(shells, None)
                require(row and int(row["step"]) == i and value(row, "t_s") == t, "shell time")
                item = local(row, radius, lo, k)
                layer.append(dict(**shared, **item))
                lo = item["outer_um"]
            require(lo == radius, "wrong outer radius")
            grains.append(grain)
            layers.append(layer)
        require(next(shells, None) is None, "unexpected extra shell")
    require(len(grains) == verified["steps"]+1 > 1 and grains[-1]["t_s"] == verified["final_time_s"],
            "incomplete history")
    require(all(digest(folder/key) == h for key, h in sums.items()), "input changed during read")
    return History(meta, sums, grains, layers)
