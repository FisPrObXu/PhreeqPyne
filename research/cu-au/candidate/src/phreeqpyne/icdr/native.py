"""ctypes binding for the native ICDR kernel.

Design rules
------------
* One numerical implementation lives in ``native/icdr``; this module only
  marshals arrays and errors.
* A missing or incompatible library raises :class:`NativeKernelUnavailable`.
  There is no silent fallback to a Python solver.
* Every kernel call returns a status code that is converted into an exception
  with the symbolic name (``ICDR_ERR_CONSERVATION`` etc.), so a rejected step is
  never mistaken for a completed one.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CANDIDATE_RELATIVE_PATHS = (
    Path("native") / "build" / "bin" / "Release" / "icdr.dll",
    Path("native") / "build" / "bin" / "Debug" / "icdr.dll",
    Path("native") / "build" / "bin" / "Release" / "libicdr.so",
    Path("native") / "build" / "bin" / "Release" / "libicdr.dylib",
    Path("native") / "build" / "bin" / "libicdr.so",
)

STATUS_NAMES = {
    0: "ICDR_OK",
    1: "ICDR_ERR_ARGUMENT",
    2: "ICDR_ERR_STATE",
    3: "ICDR_ERR_GEOMETRY",
    4: "ICDR_ERR_NOT_IMPLEMENTED",
    5: "ICDR_ERR_NONFINITE",
    6: "ICDR_ERR_NEGATIVE",
    7: "ICDR_ERR_CONSERVATION",
}

BOUNDARY_CLOSED = 0
BOUNDARY_FIXED_BATH = 1
BOUNDARY_FINITE_BATH = 2


class NativeKernelUnavailable(RuntimeError):
    """Raised when the native ICDR library cannot be located or loaded."""


class IcdrKernelError(RuntimeError):
    """Raised when a kernel call returns a non-OK status."""

    def __init__(self, function: str, status: int) -> None:
        self.function = function
        self.status = status
        super().__init__(f"{function} failed with {STATUS_NAMES.get(status, status)}")


def available_kernel_path() -> Path | None:
    """Return the path of the first usable ICDR library, if any."""

    override = os.environ.get("PHREEQPYNE_ICDR_LIBRARY")
    candidates = [Path(override)] if override else []
    candidates.extend(PROJECT_ROOT / relative for relative in _CANDIDATE_RELATIVE_PATHS)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_kernel(path: Path | str | None = None) -> ctypes.CDLL:
    """Load the ICDR shared library and declare its C signatures."""

    resolved = Path(path) if path is not None else available_kernel_path()
    if resolved is None or not Path(resolved).is_file():
        raise NativeKernelUnavailable(
            "The native ICDR kernel library was not found. Build it with:\n"
            "  cmake -S native -B native/build -DPHREEQPYNE_BUILD_ICDR=ON\n"
            "  cmake --build native/build --config Release --target icdr\n"
            "or set PHREEQPYNE_ICDR_LIBRARY to an existing icdr library."
        )
    library = ctypes.CDLL(str(resolved))
    _declare_signatures(library)
    return library


def _declare_signatures(library: ctypes.CDLL) -> None:
    double_p = ctypes.POINTER(ctypes.c_double)

    library.icdr_create.argtypes = [ctypes.c_int, double_p]
    library.icdr_create.restype = ctypes.c_void_p
    library.icdr_destroy.argtypes = [ctypes.c_void_p]
    library.icdr_destroy.restype = None

    library.icdr_shell_count.argtypes = [ctypes.c_void_p]
    library.icdr_shell_count.restype = ctypes.c_int
    library.icdr_face_count.argtypes = [ctypes.c_void_p]
    library.icdr_face_count.restype = ctypes.c_int
    library.icdr_get_shell_volumes.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_get_shell_volumes.restype = ctypes.c_int
    library.icdr_get_face_areas.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_get_face_areas.restype = ctypes.c_int
    library.icdr_total_volume.argtypes = [ctypes.c_void_p]
    library.icdr_total_volume.restype = ctypes.c_double

    library.icdr_configure_elements.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.icdr_configure_elements.restype = ctypes.c_int
    library.icdr_set_porosity.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_set_porosity.restype = ctypes.c_int
    library.icdr_set_water_mass_kg.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_set_water_mass_kg.restype = ctypes.c_int
    library.icdr_set_element_totals.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_set_element_totals.restype = ctypes.c_int
    library.icdr_set_diffusion.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.icdr_set_diffusion.restype = ctypes.c_int
    library.icdr_set_interfacial_transfer.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.icdr_set_interfacial_transfer.restype = ctypes.c_int
    library.icdr_set_boundary_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.icdr_set_boundary_mode.restype = ctypes.c_int
    library.icdr_set_bath.argtypes = [ctypes.c_void_p, double_p, ctypes.c_double, ctypes.c_double]
    library.icdr_set_bath.restype = ctypes.c_int
    library.icdr_get_bath_totals.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_get_bath_totals.restype = ctypes.c_int
    library.icdr_bath_inventory_mol.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.icdr_bath_inventory_mol.restype = ctypes.c_double
    library.icdr_bath_water_kg.argtypes = [ctypes.c_void_p]
    library.icdr_bath_water_kg.restype = ctypes.c_double
    library.icdr_capture_initial_state.argtypes = [ctypes.c_void_p]
    library.icdr_capture_initial_state.restype = ctypes.c_int
    library.icdr_set_source_mol.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_set_source_mol.restype = ctypes.c_int

    library.icdr_step.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.icdr_step.restype = ctypes.c_int

    library.icdr_get_element_totals.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_get_element_totals.restype = ctypes.c_int
    library.icdr_get_element_inventory.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_get_element_inventory.restype = ctypes.c_int
    library.icdr_get_initial_inventory.argtypes = [ctypes.c_void_p, double_p]
    library.icdr_get_initial_inventory.restype = ctypes.c_int
    library.icdr_cumulative_out_mol.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.icdr_cumulative_out_mol.restype = ctypes.c_double
    library.icdr_cumulative_in_mol.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.icdr_cumulative_in_mol.restype = ctypes.c_double
    library.icdr_max_relative_drift.argtypes = [ctypes.c_void_p]
    library.icdr_max_relative_drift.restype = ctypes.c_double


def _double_array(values: Sequence[float]) -> tuple[ctypes.Array[ctypes.c_double], list[float]]:
    data = [float(value) for value in values]
    return (ctypes.c_double * len(data))(*data), data


class SphericalDiffusion:
    """Spherical finite-volume diffusion with finite inventories.

    Parameters
    ----------
    face_radii_m:
        ``n+1`` radii, ``face_radii_m[0] == 0`` (the particle centre).
    porosity:
        ``n`` porosities in (0, 1].
    water_mass_kg:
        ``n`` solvent-water masses per shell, kg.
    n_elements:
        Number of independent dissolved elements.

    Diffusivity convention
    ----------------------
    ``set_diffusion`` takes the **bulk-referenced effective diffusivity**
    ``D_eff`` of the porous medium, i.e. the coefficient in

    .. math:: \\partial(\\phi c)/\\partial t = \\nabla\\cdot(D_{eff}\\nabla c)

    The kernel conserves ``N_i = m_i b_i`` with ``m_i = rho phi V_i`` and stores
    ``c_i = N_i / V_pore_i``; its flux uses *geometric* face areas.  Dividing the
    balance by ``V_pore = phi V`` therefore gives

    .. math:: \\partial b/\\partial t = (D_{eff}/\\phi)\\,\\nabla^2 b

    so the pore-water concentration ``b`` appears to diffuse with
    ``D_eff / porosity``.  This is the standard effective-diffusivity convention
    (``D_eff = phi D_pore / tortuosity``) and not an extra factor: quoting
    ``D_eff`` as if it were the pore-water diffusivity would understate the
    transport by ``1/porosity``.
    """

    def __init__(
        self,
        face_radii_m: Sequence[float],
        porosity: Sequence[float],
        water_mass_kg: Sequence[float],
        n_elements: int,
        *,
        library: ctypes.CDLL | None = None,
    ) -> None:
        self._library = library or load_kernel()
        radii, _ = _double_array(face_radii_m)
        self._n_shells = len(face_radii_m) - 1
        self._n_elements = int(n_elements)
        if self._n_shells < 1:
            raise ValueError("face_radii_m must contain at least two faces")
        if self._n_elements < 1:
            raise ValueError("n_elements must be positive")

        self._ctx = self._library.icdr_create(self._n_shells, radii)
        if not self._ctx:
            raise IcdrKernelError("icdr_create", 3)

        self._call("icdr_configure_elements", ctypes.c_int(self._n_elements))
        porosity_array, _ = _double_array(porosity)
        water_array, self._water_mass = _double_array(water_mass_kg)
        self._call("icdr_set_porosity", porosity_array)
        self._call("icdr_set_water_mass_kg", water_array)

    # -- context management ------------------------------------------------
    def __enter__(self) -> "SphericalDiffusion":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._library.icdr_destroy(self._ctx)
            self._ctx = None

    # -- helpers -----------------------------------------------------------
    def _call(self, name: str, *args) -> None:
        status = getattr(self._library, name)(self._ctx, *args)
        if status != 0:
            raise IcdrKernelError(name, status)

    # -- geometry ----------------------------------------------------------
    @property
    def n_shells(self) -> int:
        return self._n_shells

    @property
    def n_elements(self) -> int:
        return self._n_elements

    @property
    def water_mass_kg(self) -> list[float]:
        return list(self._water_mass)

    def shell_volumes_m3(self) -> list[float]:
        output = (ctypes.c_double * self._n_shells)()
        self._call("icdr_get_shell_volumes", output)
        return list(output)

    def face_areas_m2(self) -> list[float]:
        output = (ctypes.c_double * (self._n_shells + 1))()
        self._call("icdr_get_face_areas", output)
        return list(output)

    def total_volume_m3(self) -> float:
        return float(self._library.icdr_total_volume(self._ctx))

    # -- state -------------------------------------------------------------
    def set_diffusion(self, d_eff_m2_per_s: float) -> None:
        self._call("icdr_set_diffusion", ctypes.c_double(float(d_eff_m2_per_s)))

    def set_interfacial_transfer(self, k_if_m_per_s: float | None) -> None:
        """Set optional finite interfacial exchange coefficient (m/s).

        ``None`` or a nonpositive value disables the extra resistance and
        restores the historical half-cell diffusion boundary.  A positive
        finite ``k_if`` adds ``1 / (k_if * A_outer)`` in series with the outer
        diffusive resistance, giving
        ``g_outer = A_outer / (L / D_eff + 1 / k_if)``.
        """

        value = 0.0 if k_if_m_per_s is None else float(k_if_m_per_s)
        self._call("icdr_set_interfacial_transfer", ctypes.c_double(value))

    def set_boundary_closed(self) -> None:
        self._call("icdr_set_boundary_mode", ctypes.c_int(BOUNDARY_CLOSED))

    def set_boundary_fixed_bath(
        self,
        totals_mol_per_kgw: Sequence[float],
        solvent_water_kg: float,
        volume_m3: float,
    ) -> None:
        array, _ = _double_array(totals_mol_per_kgw)
        self._call("icdr_set_boundary_mode", ctypes.c_int(BOUNDARY_FIXED_BATH))
        self._call("icdr_set_bath", array, ctypes.c_double(solvent_water_kg), ctypes.c_double(volume_m3))

    def set_boundary_finite_bath(
        self,
        totals_mol_per_kgw: Sequence[float],
        solvent_water_kg: float,
        volume_m3: float,
    ) -> None:
        """Use a finite boundary layer that is depleted/enriched by the flux."""

        array, _ = _double_array(totals_mol_per_kgw)
        self._call("icdr_set_boundary_mode", ctypes.c_int(BOUNDARY_FINITE_BATH))
        self._call("icdr_set_bath", array, ctypes.c_double(solvent_water_kg), ctypes.c_double(volume_m3))

    def set_totals(self, totals_mol_per_kgw: Sequence[Sequence[float]]) -> None:
        """Set per-shell totals, shape ``(n_shells, n_elements)``."""

        rows = [list(map(float, row)) for row in totals_mol_per_kgw]
        if len(rows) != self._n_shells or any(len(row) != self._n_elements for row in rows):
            raise ValueError("totals must be shaped (n_shells, n_elements)")
        flat = [value for row in rows for value in row]
        array, _ = _double_array(flat)
        self._call("icdr_set_element_totals", array)

    def capture_initial_state(self) -> None:
        self._call("icdr_capture_initial_state")

    def set_source_mol(self, source_mol: Sequence[Sequence[float]]) -> None:
        """Reaction source for the next step only, shape ``(n_shells, n_elements)``.

        Positive values dissolve material into the cell fluid, negative values
        precipitate it.  The native kernel applies the source inside the same
        implicit transport solve, so reaction and transport are not split.
        """

        rows = [list(map(float, row)) for row in source_mol]
        if len(rows) != self._n_shells or any(len(row) != self._n_elements for row in rows):
            raise ValueError("source_mol must be shaped (n_shells, n_elements)")
        flat = [value for row in rows for value in row]
        array, _ = _double_array(flat)
        self._call("icdr_set_source_mol", array)

    def clear_source_mol(self) -> None:
        zeros = [[0.0] * self._n_elements for _ in range(self._n_shells)]
        self.set_source_mol(zeros)

    def step(self, dt_s: float) -> None:
        """Advance one accepted step; raises :class:`IcdrKernelError` if rejected."""

        self._call("icdr_step", ctypes.c_double(float(dt_s)))

    # -- diagnostics -------------------------------------------------------
    def totals(self) -> list[list[float]]:
        flat = (ctypes.c_double * (self._n_shells * self._n_elements))()
        self._call("icdr_get_element_totals", flat)
        values = list(flat)
        return [values[i * self._n_elements:(i + 1) * self._n_elements] for i in range(self._n_shells)]

    def inventory_mol(self) -> list[float]:
        output = (ctypes.c_double * self._n_elements)()
        self._call("icdr_get_element_inventory", output)
        return list(output)

    def bath_totals(self) -> list[float]:
        output = (ctypes.c_double * self._n_elements)()
        self._call("icdr_get_bath_totals", output)
        return list(output)

    def bath_inventory_mol(self, element: int) -> float:
        return float(self._library.icdr_bath_inventory_mol(self._ctx, int(element)))

    def bath_water_kg(self) -> float:
        return float(self._library.icdr_bath_water_kg(self._ctx))

    def initial_inventory_mol(self) -> list[float]:
        output = (ctypes.c_double * self._n_elements)()
        self._call("icdr_get_initial_inventory", output)
        return list(output)

    def cumulative_out_mol(self, element: int) -> float:
        return float(self._library.icdr_cumulative_out_mol(self._ctx, int(element)))

    def cumulative_in_mol(self, element: int) -> float:
        return float(self._library.icdr_cumulative_in_mol(self._ctx, int(element)))

    def max_relative_drift(self) -> float:
        return float(self._library.icdr_max_relative_drift(self._ctx))
