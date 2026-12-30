"""Explicit import of intact, pre-verified v7.0 control experiment slots only."""
import json

from ..runtime import sha, RESOURCES, DATABASE
from .cells import require
from .codec import match


def check_archive(image, current):
    manifest = RESOURCES / "v70_slots.json"
    sha(manifest, "f5dead486d9cd8ca9556693c14e413007ec479b18454e8bd3e3bec796bed6d0c")
    slot = json.loads(manifest.read_bytes()).get(sha(image.path))
    state = image.state
    old = state["inputs"]
    require(slot == [current["series"], current["template_sha256"],
                     state["generation"], state["time_s"]], "unverified v7.0 slot or scenario")
    keys = ("series", "template_sha256", "hours", "targets_s", "interval_s", "python", "numpy")
    match({k: old[k] for k in keys}, {k: current[k] for k in keys})
    runtime = old["frozen_runtime"]
    require(current["audit"] == "legacy" and current["solver"] == "v6_stepcons"
            and current["shells"] == 4, "v7.0 requires original four-shell legacy audit")
    for key, name in (("rm_dll", "PhreeqcRM.dll"), ("database", DATABASE)):
        require(runtime[key]["sha256"] == current["runtime"][name], f"incompatible {key}")
    for key, name in (("bridge", "rm_cell_checkpoint.dll"), ("order", "rm_basis_order.dll"),
                      ("bridge_sha256", "selected_output_bridge.dll")):
        require(old[key] == current["runtime"][name], f"incompatible {name}")
