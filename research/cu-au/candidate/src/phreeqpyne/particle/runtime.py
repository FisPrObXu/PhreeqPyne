"""Relocatable input and Windows binary identities of the verified v7 runtime."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path

RESOURCES = Path(__file__).resolve().parent / "resources"
DATABASE = "PHREEQC_ThermoddemV1.10_15Dec2020.dat"
MANIFEST_SHA256 = "58345210fd4c6ed6cc7ea541b969429e15f2b50a152e467f0aa408395b4ddbf1"


def runtime_dir() -> Path:
    override = os.environ.get("PYNERAL_RUNTIME")
    if override:
        return Path(override).resolve(strict=True)
    return Path(__file__).resolve().parents[3] / "releases/pyneral/runtime/win-x64"


def sha(path: Path, expected: str | None = None) -> str:
    actual = sha256(path.read_bytes()).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"incompatible file {path.name}: SHA-256 {actual}, expected {expected}")
    return actual


def verify_runtime() -> dict[str, str]:
    base = runtime_dir()
    manifest = base / "manifest.json"
    sha(manifest, MANIFEST_SHA256)
    files = json.loads(manifest.read_bytes())["files"]
    for name, digest in files.items():
        sha(base / name, digest)
    return files


def _runtime_paths(config):
    base = runtime_dir()
    files = verify_runtime()
    database = base / DATABASE
    rm = base / "PhreeqcRM.dll"
    return database, rm, {
        "database_path": str(database), "database_sha256": files[DATABASE],
        "dll_path": str(rm), "dll_sha256": files[rm.name],
    }


def loading_config():
    from .loading import _load_config
    from . import vessel
    # A dedicated v7 process supplies its own data root. Frozen CFAS and queued
    # Stage B processes keep their original module and file identities.
    vessel.ROOT = RESOURCES
    cfg = _load_config(RESOURCES / "loading.json")
    cfg["manuscript_config"] = "cases/cfas/experiment/manuscript_0909.json"
    for name in ("source_loading_csv", "source_recipes_csv"):
        cfg[name] = str(RESOURCES / cfg[name])
    return cfg


def _ledger_row(config, series, volume):
    from .loading import read_loading
    for row in read_loading(config):
        if row["series"] == series and row["name"] == volume:
            return row
    raise ValueError(f"no loading row for {series}/{volume}")
