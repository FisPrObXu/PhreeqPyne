"""PhreeqcRM-backed ``Stage10Chemistry`` adapter (performance-upgrade Phase 1).

Each ``ChemicalState.domain`` owns one PhreeqcRM instance (``nxyz=1`` cell,
``nthreads=1``) so the per-domain isolation of ``SavedStateChemistry`` is kept:
no residual engine workspace from another domain can become a numerical
back-channel.

Execution modes
---------------
``replay`` (default; compared against the IPhreeqc baseline in
``tests/test_stage10_rm_chemistry.py``, see VERIFICATION_LOG.md V11i):
    every PHREEQC input string is byte-identical to ``Stage10Chemistry`` and
    is executed on the domain module's worker IPhreeqc through ``RM_RunString``
    (the extension, KNOBS and input strings are run at the same points).  The
    selected-output table and the DUMP string are read back through the worker
    IPhreeqc C API exported by ``PhreeqcRM.dll`` (``RM_GetIPhreeqcId``).

``persistent`` (Phase-1 performance mode; validated in
``tests/test_stage10_rm_chemistry.py`` ``persistent_react`` and
``persistent_sequence``):
    the domain worker cell is kept between calls.  The first ``react`` of a
    domain (or after ``reset_engine``/``initialize`` without a loaded cell)
    goes through the replay path once; every further ``react`` of that domain
    sends only ``SOLUTION_MODIFY 1`` (the same -total_h/-total_o/-cb/
    -mass_water/-totals block as the baseline, plus -temp/-pressure from the
    state raw), ``EQUILIBRIUM_PHASES 1`` rebuilt from the state raw's phase
    blocks (or ``DELETE -equilibrium_phases 1`` for a fluid-only state) and
    ``RUN_CELLS``: no seed solution, no raw re-load, no selected-output
    re-definition.  Read-back, scaling, charge restoration and the charge
    residual are shared with the replay path (``Stage10Chemistry._finish_react``).
    Only the phase fields the baseline can define (target SI and moles) are
    carried; a nonzero equality/solubility constraint flag or a phase outside
    ``linked.STOICH`` raises ``PhreeqcRmError`` instead of being dropped.

``threads`` (serial+OpenMP build only; default 1 = current single-thread
behaviour): adds a fixed pool of worker threads and a ``react_batch`` method.
Domains are assigned round-robin to worker slots in ``initialize`` order (for
the stage-10 5-domain layout and ``threads=4``: bulk and shell3 share slot 0,
the same slot layout as the MPI worker ranks).  ``react_batch`` groups the
batch by owning slot and each slot thread executes its states sequentially in
batch order; the calling (main) thread stays the single coordinator.  Every
thread keeps its own active domain engine in thread-local storage, so the
per-domain RM modules and their call order stay isolated; ctypes releases the
GIL for the RM calls, so slot threads run PHREEQC concurrently in one process.
The OpenMP-enabled DLL is used with ``RM_Create(1, 1)`` per domain: the
parallelism comes from the slot threads driving independent modules, not from
an OpenMP team inside one module (a 1-cell module has no intra-module cell
parallelism).  ``threads > 1`` is rejected for the MPI build of the DLL.

Numerical agreement is tolerance-level, not bitwise: the bundled
IPhreeqcPhast engine is the same upstream source as IPhreeqcCOM 3.8.6-17100
but compiled with MSVC 14.52 / UCRT instead of VS2005 / MSVCR80, so exp, log,
log10 and pow can differ by 1 ULP.  The resulting Newton trajectories can
differ: on one C0 shell state the RM worker converges directly (150 iterations
at step_size 100) through an Au(element) precipitation excursion (|delta| up
to 2.2e6 scaled mol; CHEMISTRY_EXTENSIVE_SCALE = 1000) whose float rounding
leaves a 2.96e-10 scaled (= 2.96e-13 mol/kgw, 2.26e-9 relative to the phase
amount) Au(element) phase deficit, while the reference engine exceeds
itmax = 200 on attempt 1 and retries at step_size 10.  Per the documented
amendment A of the pre-registration (user decision 2026-12-19,
PERFORMANCE_UPGRADE_PLAN_CN.md section 5.5, VERIFICATION_LOG.md V11k) the
phase-mole criterion accepts relative <= 1e-9 or absolute <= 1e-12 mol/kgw
(this item is 2.96e-13 mol/kgw); all other pre-registered C0/C0i/C1 criteria
pass as written (smallest margin ~10x, on the water channel; >= 30x
elsewhere; V11i/V11k), and the formal test is 5/5 PASS.  Note that
``SELECTED_OUTPUT ... -high_precision true`` inside ``self.output`` resets
PHREEQC's convergence_tolerance to 1e-12 at every RUN_CELLS
(read.cpp:5146-5157).  The v5_refbudget profile appends its KNOBS block
after the selected-output block in replay/initialize inputs and prepends it
before RUN_CELLS in the persistent input, so the effective engine settings
are convergence_tolerance 1e-6 / iterations 100 (PHREEQC itmax default)
rather than the high_precision reset.  KNOBS_STRING is also
1e-6 / 100 at engine creation.

``RM_LoadDatabase`` writes three benign ``WARNING: Unknown input, no keyword
has been specified.`` lines to stderr per engine for the Thermoddem database
(one per internal IPhreeqc instance: worker, initial-phreeqc, utility).  They
are raised inside ``IPhreeqc::LoadDatabase`` and are only visible because
PhreeqcRM attaches ``std::cerr`` to its worker error streams
(PhreeqcRM.cpp:307-309); the adapter never sends text that triggers them.

The DLL path must be supplied explicitly (``rm_dll=...``); nothing is chosen
silently.  ``dll`` is kept in the constructor signature for provenance and for
callers that only know the IPhreeqc baseline paths.
"""
from __future__ import annotations

import ctypes
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import chemistry as s10  # noqa: F401  (installs the 15-channel layout)
from .chemistry import (  # noqa: E402
    ACETATE_EXTENSION, CHEMISTRY_EXTENSIVE_SCALE, STAGE10_CHANNELS, STAGE10_ELEMENTS,
    Stage10Chemistry,
)
from . import mpi as s10mpi  # noqa: E402
from .selection import Stage10PhaseSelectiveChemistry  # noqa: E402
import phreeqpyne.icdr.linked as linked  # noqa: E402

KNOBS_STRING = "KNOBS\n -convergence_tolerance 1e-6\n -iterations 100\nEND\n"
from ..runtime import runtime_dir
DEFAULT_RM_DLL = runtime_dir() / "PhreeqcRM.dll"


class PhreeqcRmError(RuntimeError):
    """Non-zero return from a PhreeqcRM / IPhreeqc C call."""


def _pe_imported_dlls(path: Path | str) -> set[str]:
    """Lower-case names of the DLLs imported by a PE image.

    ``RM_GetMpiTasks``/``RM_MpiWorker`` are exported by both PhreeqcRM builds
    (the C wrappers are compiled unconditionally), so symbol presence cannot
    tell the MPI build from the serial+OpenMP build.  The MPI build imports
    the MPI runtime (``msmpi.dll`` here); the serial build does not.
    """
    data = Path(path).read_bytes()
    if data[:2] != b"MZ":
        return set()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        return set()
    coff = pe + 4
    n_sections = struct.unpack_from("<H", data, coff + 2)[0]
    opt_size = struct.unpack_from("<H", data, coff + 16)[0]
    opt = coff + 20
    magic = struct.unpack_from("<H", data, opt)[0]
    dd_off = opt + (112 if magic == 0x20B else 96)
    import_rva, _import_size = struct.unpack_from("<II", data, dd_off + 8)
    sections = []
    sec = opt + opt_size
    for i in range(n_sections):
        s = sec + 40 * i
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vaddr, max(vsize, raw_size), raw_ptr))

    def rva_to_off(rva: int) -> int | None:
        for vaddr, span, raw_ptr in sections:
            if vaddr <= rva < vaddr + span:
                return raw_ptr + (rva - vaddr)
        return None

    names: set[str] = set()
    if import_rva == 0:
        return names
    off = rva_to_off(import_rva)
    if off is None:
        return names
    while True:
        oft, ts, fwd, name_rva, ft = struct.unpack_from("<IIIII", data, off)
        if not (oft or ts or fwd or name_rva or ft):
            break
        noff = rva_to_off(name_rva)
        if noff is not None:
            end = data.index(b"\0", noff)
            names.add(data[noff:end].decode("ascii", "replace").lower())
        off += 20
    return names


class _RmApi:
    """ctypes binding of the PhreeqcRM v3.8.6 C API + exported IPhreeqc C API."""

    def __init__(self, rm_dll: Path | str):
        self.dll_path = str(rm_dll)
        lib = ctypes.CDLL(self.dll_path)
        self.lib = lib
        c_int, c_double, c_char_p = ctypes.c_int, ctypes.c_double, ctypes.c_char_p

        def bind(name, argtypes, restype):
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        # PhreeqcRM module C API (RM_interface_C.h)
        self._rm_create = bind("RM_Create", [c_int, c_int], c_int)
        self._rm_destroy = bind("RM_Destroy", [c_int], c_int)
        self._rm_load_database = bind("RM_LoadDatabase", [c_int, c_char_p], c_int)
        self._rm_run_string = bind("RM_RunString", [c_int, c_int, c_int, c_int, c_char_p], c_int)
        self._rm_run_cells = bind("RM_RunCells", [c_int], c_int)
        self._rm_get_iphreeqc_id = bind("RM_GetIPhreeqcId", [c_int, c_int], c_int)
        self._rm_get_error_length = bind("RM_GetErrorStringLength", [c_int], c_int)
        self._rm_get_error = bind("RM_GetErrorString", [c_int, c_char_p, c_int], c_int)
        self._rm_set_screen_on = bind("RM_SetScreenOn", [c_int, c_int], c_int)
        self._rm_set_selected_output_on = bind("RM_SetSelectedOutputOn", [c_int, c_int], c_int)
        self._rm_get_sel_cols = bind("RM_GetSelectedOutputColumnCount", [c_int], c_int)
        self._rm_get_sel_rows = bind("RM_GetSelectedOutputRowCount", [c_int], c_int)
        self._rm_get_selected_output = bind(
            "RM_GetSelectedOutput", [c_int, ctypes.POINTER(c_double)], c_int)
        self._rm_get_thread_count = bind("RM_GetThreadCount", [c_int], c_int)
        self._rm_get_grid_cell_count = bind("RM_GetGridCellCount", [c_int], c_int)
        # MPI build (RM_interface_C.h with USE_MPI): RM_Create(nxyz, MPI_Comm)
        # takes a communicator instead of nthreads.  Detected from the MPI
        # runtime import, not from symbol presence (both builds export the
        # RM_GetMpiTasks/RM_MpiWorker wrappers).
        self.is_mpi_build = "msmpi.dll" in _pe_imported_dlls(self.dll_path)
        self._rm_get_mpi_tasks = (
            bind("RM_GetMpiTasks", [c_int], c_int) if self.is_mpi_build else None)
        self._rm_get_mpi_myself = (
            bind("RM_GetMpiMyself", [c_int], c_int) if self.is_mpi_build else None)

        # IPhreeqc C API exported by PhreeqcRM.dll (IPhreeqc.h)
        self._ipq_run_string = bind("RunString", [c_int, c_char_p], c_int)
        self._ipq_set_dump_string_on = bind("SetDumpStringOn", [c_int, c_int], c_int)
        self._ipq_get_dump_string = bind("GetDumpString", [c_int], c_char_p)
        self._ipq_get_sel_rows = bind("GetSelectedOutputRowCount", [c_int], c_int)
        self._ipq_get_sel_cols = bind("GetSelectedOutputColumnCount", [c_int], c_int)
        self._ipq_get_sel_value2 = bind(
            "GetSelectedOutputValue2",
            [c_int, c_int, c_int, ctypes.POINTER(c_int), ctypes.POINTER(c_double),
             c_char_p, ctypes.c_uint],
            c_int)
        self._ipq_get_error_string = bind("GetErrorString", [c_int], c_char_p)

    # -- RM module calls ---------------------------------------------------
    def error_string(self, rm_id: int) -> str:
        n = self._rm_get_error_length(rm_id)
        if n <= 0:
            return ""
        buf = ctypes.create_string_buffer(n + 2)
        self._rm_get_error(rm_id, buf, n + 1)
        return buf.value.decode("utf-8", "replace")

    def rm_create(self, nxyz: int, nthreads: int | None = None, *,
                  comm: int | None = None) -> int:
        """Create one RM module.  The MPI build takes an MPI_Comm as the second
        RM_Create argument; stage-10 domain modules are created on
        ``MPI_COMM_SELF`` so the module's communicator is the calling rank
        alone (``RM_GetMpiTasks`` == 1, ``RM_GetMpiMyself`` == 0)."""
        if self.is_mpi_build:
            if nthreads is not None:
                raise PhreeqcRmError(
                    "MPI-build RM_Create(nxyz, MPI_Comm) takes a communicator, "
                    f"not nthreads={nthreads}")
            comm_value = s10mpi.MPI_COMM_SELF if comm is None else int(comm)
            rm_id = self._rm_create(int(nxyz), comm_value)
            if rm_id < 0:
                raise PhreeqcRmError(
                    f"RM_Create({nxyz}, comm={comm_value:#x}) failed: {rm_id}")
        else:
            if comm is not None:
                raise PhreeqcRmError(
                    "non-MPI PhreeqcRM build: RM_Create(nxyz, nthreads) takes no communicator")
            nt = int(1 if nthreads is None else nthreads)
            rm_id = self._rm_create(int(nxyz), nt)
            if rm_id < 0:
                raise PhreeqcRmError(f"RM_Create({nxyz}, {nt}) failed: {rm_id}")
        self._rm_set_screen_on(rm_id, 0)
        return rm_id

    def rm_destroy(self, rm_id: int) -> None:
        rc = self._rm_destroy(rm_id)
        if rc != 0:
            raise PhreeqcRmError(f"RM_Destroy({rm_id}) failed: {rc}")

    def rm_load_database(self, rm_id: int, database: Path | str) -> None:
        rc = self._rm_load_database(rm_id, str(database).encode("utf-8"))
        if rc != 0:
            raise PhreeqcRmError(
                f"RM_LoadDatabase({database}) failed ({rc}): {self.error_string(rm_id)}")

    def rm_run_string(self, rm_id: int, text: str, *,
                      workers: int = 1, initial: int = 0, utility: int = 0) -> None:
        rc = self._rm_run_string(rm_id, workers, initial, utility, text.encode("utf-8"))
        if rc != 0:
            raise PhreeqcRmError(
                f"RM_RunString failed ({rc}): {self.error_string(rm_id)}")

    def rm_run_cells(self, rm_id: int) -> None:
        rc = self._rm_run_cells(rm_id)
        if rc != 0:
            raise PhreeqcRmError(
                f"RM_RunCells failed ({rc}): {self.error_string(rm_id)}")

    def rm_get_iphreeqc_id(self, rm_id: int, index: int = 0) -> int:
        ipq_id = self._rm_get_iphreeqc_id(rm_id, int(index))
        if ipq_id < 0:
            raise PhreeqcRmError(f"RM_GetIPhreeqcId({rm_id}, {index}) failed: {ipq_id}")
        return ipq_id

    # -- worker IPhreeqc calls --------------------------------------------
    def ipq_run_string(self, ipq_id: int, text: str) -> None:
        rc = self._ipq_run_string(ipq_id, text.encode("utf-8"))
        if rc != 0:
            err = self._ipq_get_error_string(ipq_id)
            raise PhreeqcRmError(
                f"RunString failed ({rc}): {err.decode('utf-8', 'replace') if err else ''}")

    def ipq_set_dump_string_on(self, ipq_id: int, on: int = 1) -> None:
        rc = self._ipq_set_dump_string_on(ipq_id, int(on))
        if rc != 0:
            raise PhreeqcRmError(f"SetDumpStringOn failed: {rc}")

    def ipq_get_dump_string(self, ipq_id: int) -> str:
        s = self._ipq_get_dump_string(ipq_id)
        return s.decode("utf-8") if s else ""

    def ipq_selected_output_array(self, ipq_id: int) -> list[list]:
        nrows = self._ipq_get_sel_rows(ipq_id)
        ncols = self._ipq_get_sel_cols(ipq_id)
        if nrows < 0 or ncols < 0:
            raise PhreeqcRmError(
                f"selected output shape invalid for IPhreeqc {ipq_id}: "
                f"{nrows} x {ncols}")
        lib = self.lib
        vtype = ctypes.c_int()
        dval = ctypes.c_double()
        sbuf = ctypes.create_string_buffer(256)
        rows: list[list] = []
        for r in range(nrows):
            row: list = []
            for c in range(ncols):
                rc = lib.GetSelectedOutputValue2(
                    ipq_id, r, c, ctypes.byref(vtype), ctypes.byref(dval), sbuf, 256)
                if rc != 0:
                    raise PhreeqcRmError(
                        f"GetSelectedOutputValue2({ipq_id}, {r}, {c}) failed: {rc}")
                t = vtype.value
                if t == 3:
                    row.append(dval.value)
                elif t == 4:
                    row.append(sbuf.value.decode("utf-8"))
                elif t == 0:
                    row.append(None)
                elif t == 1:
                    raise PhreeqcRmError(
                        f"selected output cell ({r}, {c}) is an error value")
                else:
                    raise PhreeqcRmError(
                        f"unexpected selected output type {t} at ({r}, {c})")
            rows.append(row)
        return rows


class RmDomainEngine:
    """Per-domain PhreeqcRM module behind the IPhreeqc-like interface used by
    ``SavedStateChemistry``/``Stage10Chemistry`` (``id_``, ``run_string``,
    ``get_selected_output_array``, ``row_count``, ``column_count``,
    ``destroy_iphreeqc``)."""

    def __init__(self, api: _RmApi, rm_id: int, domain: str, *,
                 nxyz: int = 1, nthreads: int = 1):
        self._api = api
        self.rm_id = int(rm_id)
        self.domain = domain
        self.nxyz = int(nxyz)
        self.nthreads = int(nthreads)
        self.ipq_id = api.rm_get_iphreeqc_id(self.rm_id, 0)
        self._destroyed = False

    @property
    def id_(self) -> int:
        return self.ipq_id

    def run_string(self, cmd_string: str) -> None:
        self._api.rm_run_string(self.rm_id, cmd_string, workers=1, initial=0, utility=0)

    def run_string_all_instances(self, cmd_string: str) -> None:
        self._api.rm_run_string(self.rm_id, cmd_string, workers=1, initial=1, utility=1)

    @property
    def row_count(self) -> int:
        return self._api._ipq_get_sel_rows(self.ipq_id)

    @property
    def column_count(self) -> int:
        return self._api._ipq_get_sel_cols(self.ipq_id)

    def get_selected_output_array(self) -> list[list]:
        return self._api.ipq_selected_output_array(self.ipq_id)

    def destroy_iphreeqc(self) -> None:
        if not self._destroyed:
            self._destroyed = True
            self._api.rm_destroy(self.rm_id)


def _build_output(extra_species) -> str:
    """Byte-identical reconstruction of the SavedStateChemistry +
    ExtendedChemistry SELECTED_OUTPUT/USER_PUNCH definition."""
    from phreeqpyne.icdr.linked import AU_SPECIES, ELEMENTS, GASES, STOICH
    headings = ["pH", "pe", "water_kg_per_reference_kg", "density_kg_L",
                *[f"aq_{e}_mol_per_kgw" for e in ELEMENTS]]
    expr = ['-LA("H+")', '-LA("e-")', 'TOT("water")', 'RHO',
            *[f'TOT("{e}")' for e in ELEMENTS]]
    for phase in STOICH:
        headings += [f"phase_{phase}_mol_per_reference_kg", f"SI_{phase}"]
        expr += [f'EQUI("{phase}")', f'SI("{phase}")']
    for species in AU_SPECIES:
        headings += [f"m_{species}", f"la_{species}"]
        expr += [f'MOL("{species}")', f'LA("{species}")']
    headings += [f"total_{e}_mol_per_reference_kg" for e in (*ELEMENTS, "H", "O")]
    expr += [f'TOTMOLE("{e}")' for e in (*ELEMENTS, "H", "O")]
    headings += ["Fe2_mol_per_kgw", "Fe3_mol_per_kgw",
                 "Sminus2_mol_per_kgw", "S6_mol_per_kgw"]
    expr += ['TOT("Fe(2)")', 'TOT("Fe(3)")', 'TOT("S(-2)")', 'TOT("S(6)")']
    headings += ["water_activity", "ionic_strength_mol_kgw", "pressure_atm"]
    expr += ['ACT("H2O")', 'MU', 'PRESSURE']
    headings += [f"equilibrium_fugacity_{g}_atm" for g in GASES]
    expr += [f'SR("{g}")' for g in GASES]
    extra_headings = [f"sp_{name}" for name in extra_species]
    extra_expr = [f'MOL("{name}")' for name in extra_species]
    all_headings = headings + extra_headings
    all_expr = expr + extra_expr
    chunks = [all_expr[i:i + 4] for i in range(0, len(all_expr), 4)]
    punch = "\n".join(
        f"{10 * (i + 1)} PUNCH " + ", ".join(chunk) for i, chunk in enumerate(chunks))
    return ("SELECTED_OUTPUT 1\n -reset false\n -high_precision true\n"
            "USER_PUNCH 1\n -headings " + " ".join(all_headings)
            + "\n -start\n" + punch + "\n -end\n")


def _phase_definitions(raw: str) -> list[tuple[str, float, float]]:
    """``(phase, target SI, moles)`` from the raw ``EQUILIBRIUM_PHASES_RAW`` blocks."""
    marker = raw.find("EQUILIBRIUM_PHASES_RAW")
    if marker < 0:
        return []
    end = raw.find("  -eltList", marker)
    body = raw[marker:end if end >= 0 else None]
    blocks: list[dict] = []
    current: dict | None = None
    for line in body.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "-component" and len(words) >= 2:
            current = {"name": words[1], "si": None, "moles": None}
            blocks.append(current)
        elif current is not None and len(words) == 2:
            key, value = words
            if key == "-si":
                current["si"] = float(value)
            elif key == "-moles":
                current["moles"] = float(value)
            elif key in ("-force_equality", "-dissolve_only", "-precipitate_only") \
                    and float(value) != 0.0:
                raise PhreeqcRmError(
                    f"persistent mode cannot carry {key}={value} for phase "
                    f"{current['name']!r}")
    out: list[tuple[str, float, float]] = []
    for item in blocks:
        name = item["name"]
        if name not in linked.STOICH:
            raise PhreeqcRmError(
                f"persistent mode: phase {name!r} is not a stage-10 STOICH phase")
        if item["si"] is None or item["moles"] is None:
            raise PhreeqcRmError(
                f"persistent mode: phase {name!r} has no -si/-moles in the raw state")
        out.append((name, item["si"], item["moles"]))
    return out


def _raw_temperature_pressure(raw: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for line in raw.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "EQUILIBRIUM_PHASES_RAW":
            break
        if words[0] in ("-temp", "-pressure") and len(words) == 2:
            out.append((words[0], float(words[1])))
    return out


def _persistent_input(state, a: dict, scale: float, knobs_block: str = "") -> str:
    """In-place worker update: phase definition + SOLUTION_MODIFY + RUN_CELLS."""
    lines: list[str] = []
    if knobs_block:
        lines.append(knobs_block)
    phases = _phase_definitions(state.raw)
    if phases:
        lines.append("EQUILIBRIUM_PHASES 1")
        lines += [f" {p} {si:.17g} {moles * scale:.17g}" for p, si, moles in phases]
        lines.append("END")
    else:
        lines += ["DELETE", " -equilibrium_phases 1", "END"]
    lines.append("SOLUTION_MODIFY 1")
    lines += [f" {key} {value:.17g}" for key, value in _raw_temperature_pressure(state.raw)]
    lines += [f" -total_h {a['H']:.17g}", f" -total_o {a['O']:.17g}",
              f" -cb {a['charge_positive'] - a['charge_negative']:.17g}",
              f" -mass_water {a['water']:.17g}", " -totals"]
    lines += [f"  {e} {a[e]:.17g}" for e in STAGE10_ELEMENTS]
    lines += ["RUN_CELLS", " -cells 1", "END", ""]
    return "\n".join(lines)


class Stage10RmChemistry(Stage10Chemistry):
    """Stage10Chemistry with each domain engine hosted by PhreeqcRM.

    ``mode="replay"`` reproduces the reference strings byte-for-byte on the
    RM worker IPhreeqc; ``mode="persistent"`` updates the per-domain worker
    cell in place between calls (see the module docstring).  Both modes agree
    with the IPhreeqc baseline at the pre-registered tolerance level.
    """

    mode = "replay"
    MODES = ("replay", "persistent")
    # Phase-selection subclass kept by enable_phase_selection for local RM
    # hosting (assigned after Stage10RmPhaseSelectiveChemistry is defined).
    _phase_selective_class: type | None = None

    def __init__(self, database: Path, dll: Path, *, rm_dll: Path | str,
                 extra_species=s10.STAGE10_EXTRA_SPECIES, mode: str = "replay",
                 threads: int = 1, engine_knobs: dict | None = None):
        if mode not in self.MODES:
            raise ValueError(f"unsupported Stage10RmChemistry mode: {mode!r}")
        self.engine_knobs = s10.normalize_engine_knobs(engine_knobs)
        self.threads = int(threads)
        if self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")
        self.mode = mode
        self._database = str(database)
        self._dll = str(dll)
        self._rm_dll = str(rm_dll)
        self._api = _RmApi(rm_dll)
        if self.threads > 1 and self._api.is_mpi_build:
            raise PhreeqcRmError(
                "threaded Stage10RmChemistry requires the serial+OpenMP PhreeqcRM "
                "build; the MPI build takes an MPI_Comm in RM_Create and hosts "
                "chemistry in worker ranks (Stage10MpiRmChemistry)")
        self.lib = self._api.lib
        self.extension_script = ACETATE_EXTENSION
        self.output = _build_output(extra_species)
        self._engines: dict[str, RmDomainEngine] = {}
        self._loaded: set[str] = set()
        self._ext_domains: set[str] = set()
        self.solution_extras: dict[str, float] = {}
        self.pH_charge_mode = True
        self._domains: dict[str, int] = {}
        self._next_slot = 0
        self._engine_lock = threading.Lock()
        self._tls = threading.local()
        self._pool: ThreadPoolExecutor | None = None
        self._activate("shared")

    @property
    def engine(self) -> RmDomainEngine:
        eng = getattr(self._tls, "engine", None)
        if eng is None:
            eng = self._engines.get("shared")
            if eng is None:
                raise RuntimeError("no active PhreeqcRM domain engine")
            self._tls.engine = eng
        return eng

    @engine.setter
    def engine(self, value: RmDomainEngine) -> None:
        self._tls.engine = value

    def _create_engine(self, domain: str) -> RmDomainEngine:
        api = self._api
        if api.is_mpi_build:
            rm_id = api.rm_create(1, comm=s10mpi.MPI_COMM_SELF)
        else:
            rm_id = api.rm_create(1, 1)
        try:
            if api.is_mpi_build:
                tasks = int(api._rm_get_mpi_tasks(rm_id))
                myself = int(api._rm_get_mpi_myself(rm_id))
                if tasks != 1 or myself != 0:
                    raise PhreeqcRmError(
                        "MPI-build domain module is not rank-local: "
                        f"RM_GetMpiTasks={tasks} RM_GetMpiMyself={myself} (expected 1 and 0)")
            api.rm_load_database(rm_id, self._database)
            api.rm_run_string(rm_id, KNOBS_STRING, workers=1, initial=1, utility=1)
            api.rm_run_string(rm_id, self.extension_script, workers=1, initial=1, utility=1)
            engine = RmDomainEngine(api, rm_id, domain)
            api.ipq_set_dump_string_on(engine.ipq_id, 1)
        except Exception:
            api.rm_destroy(rm_id)
            raise
        return engine

    def _activate(self, domain: str) -> None:
        engine = self._engines.get(domain)
        if engine is None:
            with self._engine_lock:
                engine = self._engines.get(domain)
                if engine is None:
                    engine = self._create_engine(domain)
                    self._engines[domain] = engine
        self._ext_domains.add(domain)
        self.engine = engine

    def _slot(self, domain: str) -> int:
        slot = self._domains.get(domain)
        if slot is None:
            slot = self._next_slot % self.threads
            self._next_slot += 1
            self._domains[domain] = slot
        return slot

    def domain_assignment(self) -> dict[str, int]:
        """Domain -> worker-slot index (slot 0 = first worker thread; the MPI
        proxy's ``domain_assignment`` maps to worker ranks 1..N-1 instead)."""
        return dict(self._domains)

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            if self.threads <= 1:
                raise PhreeqcRmError("react_batch requires threads > 1")
            self._pool = ThreadPoolExecutor(
                max_workers=self.threads, thread_name_prefix="stage10rm")
        return self._pool

    def _batch_slot(self, idxs: list[int], states: list):
        items: list = []
        for i in idxs:
            try:
                items.append(self.react(states[i]))
            except Exception as exc:  # per-state error, keep the batch (MPI parity)
                items.append(exc)
        return items

    def react_batch(self, states):
        """Evaluate a batch of states; items are grouped by owning slot and
        each slot's states run sequentially on its worker thread (or on the
        caller thread when ``threads == 1``).  Per-item exceptions are
        returned in place of states, matching ``Stage10MpiRmChemistry``."""
        states = list(states)
        if not states:
            return []
        if self.threads <= 1:
            return self._batch_slot(list(range(len(states))), states)
        pool = self._ensure_pool()
        by_slot: dict[int, list[int]] = {}
        for idx, st in enumerate(states):
            by_slot.setdefault(self._slot(str(st.domain)), []).append(idx)
        futures = {
            slot: pool.submit(self._batch_slot, idxs, states)
            for slot, idxs in sorted(by_slot.items())
        }
        out: list = [None] * len(states)
        for slot in sorted(by_slot):
            items = futures[slot].result()
            for i, item in zip(by_slot[slot], items):
                out[i] = item
        return out

    def reset_engine(self, domain: str) -> None:
        self._loaded.discard(domain)
        engine = self._engines.pop(domain, None)
        self._ext_domains.discard(domain)
        if engine is not None:
            engine.destroy_iphreeqc()
        self._activate(domain)

    def initialize(self, *args, **kwargs):
        state = super().initialize(*args, **kwargs)
        self._loaded.add(state.domain)
        self._slot(str(state.domain))
        return state

    def react(self, state):
        if self.mode != "persistent" or state.domain not in self._loaded:
            # Replay path: byte-identical baseline input on a fresh worker cell
            # (also the loader for the first state of a domain).
            result = super().react(state)
            self._loaded.add(state.domain)
            return result
        self._activate(state.domain)
        scale = CHEMISTRY_EXTENSIVE_SCALE
        a = dict(zip(STAGE10_CHANNELS, np.array(state.amounts, dtype=float) * scale))
        self.engine.run_string(_persistent_input(
            state, a, scale, self._engine_knobs_block()))
        return self._finish_react(state, a, scale)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for engine in list(self._engines.values()):
            engine.destroy_iphreeqc()
        self._engines.clear()
        self._loaded.clear()
        self._tls.engine = None


class Stage10RmPhaseSelectiveChemistry(Stage10PhaseSelectiveChemistry,
                                       Stage10RmChemistry):
    """PhreeqcRM-backed phase-selective chemistry (worker-side class).

    MRO: Stage10RmPhaseSelectiveChemistry -> Stage10PhaseSelectiveChemistry
    (``react`` nucleation suppression) -> Stage10RmChemistry (persistent /
    replay engine hosting) -> Stage10Chemistry.  Hosted on MPI worker ranks;
    the phase-selection attributes are set from the coordinator payload
    (stage10_mpi._apply_phase_selection).  On non-MPI RM chemistries
    ``enable_phase_selection`` switches the instance class to this subclass.
    """


Stage10RmChemistry._phase_selective_class = Stage10RmPhaseSelectiveChemistry

class Stage10MpiRmChemistry(Stage10PhaseSelectiveChemistry):
    """Rank-0 coordinator proxy: forwards every chemistry call to MPI workers.

    The proxy owns no PHREEQC/PhreeqcRM engine.  Domains are assigned to
    worker ranks round-robin on first use; every worker hosts the domain's
    engine in its own MPI-build PhreeqcRM module
    (``RM_Create(1, MPI_COMM_SELF)``).  ``react_batch`` sends all states of a
    batch to their owning workers before receiving any reply, so the
    per-domain call order (and therefore the engine trajectory) is the same
    as the serial ``Stage10RmChemistry`` sequence.
    """

    _keep_class_on_phase_selection = True
    mode = "persistent"

    def __init__(self, database: Path, dll: Path, *, rm_dll: Path | str,
                 extra_species=s10.STAGE10_EXTRA_SPECIES,
                 mode: str = "persistent", mpi=None,
                 engine_knobs: dict | None = None):
        if mpi is None:
            raise ValueError("Stage10MpiRmChemistry requires an Mpi runtime")
        self.engine_knobs = s10.normalize_engine_knobs(engine_knobs)
        if mode not in Stage10RmChemistry.MODES:
            raise ValueError(f"unsupported Stage10MpiRmChemistry mode: {mode!r}")
        workers = list(range(1, int(mpi.size)))
        if not workers:
            raise ValueError(
                "Stage10MpiRmChemistry requires at least one worker rank (mpi.size >= 2)")
        self.mpi = mpi
        self.mode = mode
        self._database = str(database)
        self._dll = str(dll)
        self._rm_dll = str(rm_dll)
        self.workers = workers
        self.extension_script = ACETATE_EXTENSION
        self.output = _build_output(extra_species)
        self.solution_extras: dict[str, float] = {}
        self.pH_charge_mode = True
        self._domains: dict[str, int] = {}
        self._next_worker = 0
        self._worker_info: dict[int, dict] = {}
        self._closed = False
        init_msg = {
            "cmd": "init", "database": self._database, "dll": self._dll,
            "rm_dll": self._rm_dll, "mode": self.mode,
            "extra_species": list(extra_species),
            "engine_knobs": dict(self.engine_knobs) if self.engine_knobs else None,
        }
        for w in workers:
            mpi.send_obj(w, s10mpi.TAG_CMD, init_msg)
        failure = None
        for w in workers:
            reply = mpi.recv_obj(w, s10mpi.TAG_RES)
            if not reply.get("ok"):
                failure = (w, reply)
                break
            self._worker_info[w] = reply.get("result") or {}
        if failure is not None:
            for w in workers:
                try:
                    mpi.send_obj(w, s10mpi.TAG_CMD, {"cmd": "close"})
                except Exception:
                    pass
            for w in workers:
                try:
                    mpi.recv_obj(w, s10mpi.TAG_RES)
                except Exception:
                    pass
            w, reply = failure
            raise PhreeqcRmError(
                f"MPI worker rank {w} init failed: "
                f"{reply.get('error_type')}: {reply.get('error')}")

    # -- worker routing ---------------------------------------------------
    def domain_assignment(self) -> dict[str, int]:
        return dict(self._domains)

    def worker_info(self) -> dict[int, dict]:
        return {int(k): dict(v) for k, v in self._worker_info.items()}

    def _owner(self, domain: str) -> int:
        rank = self._domains.get(domain)
        if rank is None:
            rank = self.workers[self._next_worker % len(self.workers)]
            self._next_worker += 1
            self._domains[domain] = rank
        return rank

    def _ps_payload(self) -> dict | None:
        ps = getattr(self, "phase_selection", None)
        if not ps:
            return None
        return {
            "suppressed_phases": list(self.suppressed_phases),
            "shell_scope": str(self.shell_scope),
            "n_shells": None if self.n_shells is None else int(self.n_shells),
            "phase_selection": ps,
        }

    @staticmethod
    def _raise_reply(error_type, error) -> None:
        text = str(error)
        if error_type == "PhreeqcRmError":
            raise PhreeqcRmError(text)
        raise RuntimeError(text)

    @staticmethod
    def _item_exception(item: dict) -> Exception:
        text = str(item.get("error", ""))
        if item.get("error_type") == "PhreeqcRmError":
            return PhreeqcRmError(text)
        return RuntimeError(text)

    def _call(self, rank: int, msg: dict):
        if self._closed:
            raise RuntimeError("Stage10MpiRmChemistry proxy is closed")
        self.mpi.send_obj(rank, s10mpi.TAG_CMD, msg)
        reply = self.mpi.recv_obj(rank, s10mpi.TAG_RES)
        if not reply.get("ok"):
            self._raise_reply(reply.get("error_type"), reply.get("error"))
        return reply.get("result")

    # -- chemistry interface ---------------------------------------------
    def initialize(self, solution, hematite_per_reference_kg, minerals, *,
                   gold_only=False, domain="shared", excluded_phases=()):
        rank = self._owner(str(domain))
        return self._call(rank, {
            "cmd": "initialize",
            "solution": solution,
            "hematite_per_reference_kg": float(hematite_per_reference_kg),
            "minerals": minerals,
            "gold_only": bool(gold_only),
            "domain": str(domain),
            "excluded_phases": list(excluded_phases),
            "solution_extras": dict(self.solution_extras),
            "pH_charge_mode": bool(self.pH_charge_mode),
            "ps": self._ps_payload(),
        })

    def react_batch(self, states):
        states = list(states)
        if not states:
            return []
        if self._closed:
            raise RuntimeError("Stage10MpiRmChemistry proxy is closed")
        by_rank: dict[int, list[int]] = {}
        for idx, st in enumerate(states):
            by_rank.setdefault(self._owner(st.domain), []).append(idx)
        ps = self._ps_payload()
        for owner, idxs in by_rank.items():
            self.mpi.send_obj(owner, s10mpi.TAG_CMD, {
                "cmd": "react_batch",
                "states": [states[i] for i in idxs],
                "ps": ps,
            })
        out: list = [None] * len(states)
        for owner, idxs in by_rank.items():
            reply = self.mpi.recv_obj(owner, s10mpi.TAG_RES)
            if not reply.get("ok"):
                self._raise_reply(reply.get("error_type"), reply.get("error"))
            items = reply.get("result") or []
            if len(items) != len(idxs):
                raise PhreeqcRmError(
                    f"worker rank {owner} returned {len(items)} results "
                    f"for {len(idxs)} states")
            for i, item in zip(idxs, items):
                out[i] = (item["state"] if item.get("ok")
                          else self._item_exception(item))
        return out

    def react(self, state):
        result = self.react_batch([state])[0]
        if isinstance(result, Exception):
            raise result
        return result

    def reset_engine(self, domain):
        rank = self._owner(str(domain))
        self._call(rank, {"cmd": "reset_engine", "domain": str(domain)})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for w in self.workers:
            try:
                self.mpi.send_obj(w, s10mpi.TAG_CMD, {"cmd": "close"})
            except Exception:
                pass
        first_err = None
        for w in self.workers:
            try:
                reply = self.mpi.recv_obj(w, s10mpi.TAG_RES)
                if reply.get("ok") is not True and first_err is None:
                    first_err = f"worker rank {w} close failed: {reply.get('error')}"
            except Exception as exc:
                if first_err is None:
                    first_err = f"worker rank {w} close reply failed: {exc}"
        self._domains.clear()
        if first_err is not None:
            raise PhreeqcRmError(first_err)
