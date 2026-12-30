"""Mechanism-decomposed gold pathway accounting with explicit synthetic transfer labels."""
from __future__ import annotations

from math import fsum, isfinite

RESERVOIRS = (
    "aqueous",
    "chalcopyrite_host",
    "bornite_host",
    "independent",
    "other",
)
HOST_RESERVOIRS = ("chalcopyrite_host", "bornite_host")
PARTICLE_RESERVOIRS = ("chalcopyrite_host", "bornite_host", "independent")
MECHANISM_ROUTES = {
    "fluid_direct_precipitation": (("aqueous",), ("independent",)),
    "fluid_direct_dissolution": (("independent",), ("aqueous",)),
    "host_mineral_release": (HOST_RESERVOIRS, ("aqueous",)),
    "host_mineral_uptake": (("aqueous",), HOST_RESERVOIRS),
    "reprecipitation": (("aqueous",), ("independent",)),
    "reprecipitation_dissolution": (("independent",), ("aqueous",)),
}
GOLD_MOLAR_MASS_G_PER_MOL = 196.96657
ROUTING_CAVEAT = (
    "Mechanism labels are caller-supplied accounting partitions; without isotopic "
    "tracers or independent pathway measurements, direct fluid precipitation and "
    "reprecipitation from host-released Au are not experimentally identifiable."
)


def _nonnegative_finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite nonnegative number")
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return result


def host_concentration_decomposition(
    *,
    mass_before_g: float,
    mass_after_g: float,
    au_before_mol: float,
    au_after_mol: float,
    au_molar_mass_g_per_mol: float = GOLD_MOLAR_MASS_G_PER_MOL,
) -> dict:
    mass_before = _nonnegative_finite(mass_before_g, "mass_before_g")
    mass_after = _nonnegative_finite(mass_after_g, "mass_after_g")
    before = _nonnegative_finite(au_before_mol, "au_before_mol")
    after = _nonnegative_finite(au_after_mol, "au_after_mol")
    molar_mass = _nonnegative_finite(au_molar_mass_g_per_mol, "au_molar_mass_g_per_mol")
    if molar_mass <= 0:
        raise ValueError("au_molar_mass_g_per_mol must be positive")
    if mass_before == 0 and before != 0:
        raise ValueError("host Au must be zero when initial host mass is zero")
    if mass_after == 0 and after != 0:
        raise ValueError("host Au must be zero when final host mass is zero")

    def ppm(amount: float, mass: float):
        return None if mass == 0 else amount * molar_mass / mass * 1.0e6

    ppm_before = ppm(before, mass_before)
    ppm_after = ppm(after, mass_after)
    if mass_before > 0 and mass_after > 0:
        growth_dilution = (before / mass_after - before / mass_before) * molar_mass * 1.0e6
        exchange = (after - before) / mass_after * molar_mass * 1.0e6
        delta = ppm_after - ppm_before
        if abs(growth_dilution + exchange - delta) > 1.0e-9 * max(1.0, abs(delta)):
            raise RuntimeError("host concentration decomposition failed to close")
        status = "decomposed_positive_host_mass"
    else:
        growth_dilution = None
        exchange = None
        status = (
            "host_absent_both_states"
            if mass_before == 0 and mass_after == 0
            else "host_nucleated_concentration_undefined"
            if mass_before == 0
            else "host_fully_dissolved_concentration_undefined"
        )
    return {
        "status": status,
        "host_mass_before_g": mass_before,
        "host_mass_after_g": mass_after,
        "host_au_before_mol": before,
        "host_au_after_mol": after,
        "ppm_before": ppm_before,
        "ppm_after": ppm_after,
        "growth_dilution_ppm": growth_dilution,
        "host_au_exchange_ppm": exchange,
        "delta_ppm": None
        if ppm_before is None or ppm_after is None
        else ppm_after - ppm_before,
    }


def _validate_transfer(raw: dict) -> tuple[str, str, str, float]:
    if not isinstance(raw, dict) or set(raw) != {"mechanism", "source", "destination", "mol"}:
        raise ValueError("each transfer requires mechanism, source, destination and mol")
    mechanism = raw["mechanism"]
    source = raw["source"]
    destination = raw["destination"]
    if mechanism not in MECHANISM_ROUTES:
        raise ValueError(f"unknown gold transfer mechanism: {mechanism}")
    allowed_sources, allowed_destinations = MECHANISM_ROUTES[mechanism]
    if source not in allowed_sources or destination not in allowed_destinations:
        raise ValueError(
            f"disallowed route for {mechanism}: {source} -> {destination}")
    amount = _nonnegative_finite(raw["mol"], "transfer mol")
    return mechanism, source, destination, amount


class GoldPathwayLedger:
    """Conservative five-reservoir Au ledger with caller-labelled forward/reverse fluxes."""

    def __init__(
        self,
        reservoirs_mol: dict,
        *,
        host_mass_g: dict,
        initial_time_s: float = 0.0,
        au_molar_mass_g_per_mol: float = GOLD_MOLAR_MASS_G_PER_MOL,
    ):
        if set(reservoirs_mol) != set(RESERVOIRS):
            raise ValueError("reservoirs_mol must contain exactly the five gold reservoirs")
        if set(host_mass_g) != set(HOST_RESERVOIRS):
            raise ValueError("host_mass_g must contain exactly the two host reservoirs")
        self.reservoirs_mol = {
            key: _nonnegative_finite(reservoirs_mol[key], key) for key in RESERVOIRS
        }
        self.host_mass_g = {
            key: _nonnegative_finite(host_mass_g[key], key) for key in HOST_RESERVOIRS
        }
        if not isfinite(float(initial_time_s)) or initial_time_s < 0:
            raise ValueError("initial_time_s must be finite and nonnegative")
        if host_mass_g["chalcopyrite_host"] == 0 and reservoirs_mol["chalcopyrite_host"] != 0:
            raise ValueError("chalcopyrite host Au requires positive host mass")
        if host_mass_g["bornite_host"] == 0 and reservoirs_mol["bornite_host"] != 0:
            raise ValueError("bornite host Au requires positive host mass")
        self.time_s = float(initial_time_s)
        self.au_molar_mass_g_per_mol = _nonnegative_finite(
            au_molar_mass_g_per_mol, "au_molar_mass_g_per_mol")
        if self.au_molar_mass_g_per_mol == 0:
            raise ValueError("au_molar_mass_g_per_mol must be positive")
        self.initial_total_mol = fsum(self.reservoirs_mol.values())
        self.initial_particle_mol = fsum(
            self.reservoirs_mol[key] for key in PARTICLE_RESERVOIRS)
        self.cumulative_by_mechanism_mol = {key: 0.0 for key in MECHANISM_ROUTES}

    def snapshot(self) -> dict:
        total = fsum(self.reservoirs_mol.values())
        particle = fsum(self.reservoirs_mol[key] for key in PARTICLE_RESERVOIRS)
        hosts = {}
        for key in HOST_RESERVOIRS:
            decomposition = host_concentration_decomposition(
                mass_before_g=self.host_mass_g[key],
                mass_after_g=self.host_mass_g[key],
                au_before_mol=self.reservoirs_mol[key],
                au_after_mol=self.reservoirs_mol[key],
                au_molar_mass_g_per_mol=self.au_molar_mass_g_per_mol,
            )
            hosts[key] = decomposition
        return {
            "time_s": self.time_s,
            "reservoirs_mol": dict(self.reservoirs_mol),
            "total_Au_mol": total,
            "closure_residual_mol": total - self.initial_total_mol,
            "particle_associated_Au_mol": particle,
            "particle_associated_fraction_of_initial": (
                None if self.initial_particle_mol == 0
                else particle / self.initial_particle_mol),
            "host_concentrations": hosts,
        }

    def step(
        self,
        dt_s: float,
        *,
        host_mass_g_after: dict,
        transfers: list[dict],
        conservation_tolerance_mol: float = 1.0e-15,
    ) -> dict:
        dt = float(dt_s)
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt_s must be finite and positive")
        if set(host_mass_g_after) != set(HOST_RESERVOIRS):
            raise ValueError("host_mass_g_after must contain exactly the two host reservoirs")
        masses_after = {
            key: _nonnegative_finite(host_mass_g_after[key], key)
            for key in HOST_RESERVOIRS
        }
        tolerance = _nonnegative_finite(conservation_tolerance_mol, "conservation_tolerance_mol")
        if not isinstance(transfers, list):
            raise ValueError("transfers must be a list")
        parsed = [_validate_transfer(item) for item in transfers]
        updated = dict(self.reservoirs_mol)
        step_by_mechanism = {key: 0.0 for key in MECHANISM_ROUTES}
        for mechanism, source, destination, amount in parsed:
            updated[source] -= amount
            updated[destination] += amount
            step_by_mechanism[mechanism] += amount
            if updated[source] < 0:
                raise ValueError(
                    f"negative {source} reservoir after {mechanism}: {updated[source]}")
        for key in RESERVOIRS:
            updated[key] = _nonnegative_finite(updated[key], key)
        for key in HOST_RESERVOIRS:
            if masses_after[key] == 0 and updated[key] != 0:
                raise ValueError(
                    f"{key} Au must be zero when final host mass is zero")

        total_before = fsum(self.reservoirs_mol.values())
        total_after = fsum(updated.values())
        closure = total_after - total_before
        if abs(closure) > tolerance * max(1.0, total_before):
            raise ValueError(f"gold pathway step is not conservative: {closure} mol")

        decomposition = {}
        for key in HOST_RESERVOIRS:
            decomposition[key] = host_concentration_decomposition(
                mass_before_g=self.host_mass_g[key],
                mass_after_g=masses_after[key],
                au_before_mol=self.reservoirs_mol[key],
                au_after_mol=updated[key],
                au_molar_mass_g_per_mol=self.au_molar_mass_g_per_mol,
            )

        self.reservoirs_mol = updated
        self.host_mass_g = masses_after
        self.time_s += dt
        for key in MECHANISM_ROUTES:
            self.cumulative_by_mechanism_mol[key] += step_by_mechanism[key]

        total = fsum(self.reservoirs_mol.values())
        particle = fsum(self.reservoirs_mol[key] for key in PARTICLE_RESERVOIRS)
        return {
            "time_s": self.time_s,
            "dt_s": dt,
            "step_transfers_mol": step_by_mechanism,
            "cumulative_by_mechanism_mol": dict(self.cumulative_by_mechanism_mol),
            "reservoirs_mol": dict(self.reservoirs_mol),
            "total_Au_mol": total,
            "closure_residual_mol": total - self.initial_total_mol,
            "step_conservation_residual_mol": closure,
            "particle_associated_Au_mol": particle,
            "particle_associated_fraction_of_initial": (
                None if self.initial_particle_mol == 0
                else particle / self.initial_particle_mol),
            "host_concentrations": decomposition,
            "homogeneous_step_conservation_scale": abs(total_before),
            "routing_caveat": ROUTING_CAVEAT,
        }
