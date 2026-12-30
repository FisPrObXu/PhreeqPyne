"""Strict thermodynamic-dialect support for PhreeSCALE/HyPiT data.

Standard PHREEQC and the PhreeSCALE extension reuse the same keyword names
(``-B0``, ``-B1``, ``-PSI`` ...) with *different parameter semantics*.  Every
module in this package therefore refuses to infer a dialect from the number of
coefficients on a line: the caller must declare it explicitly.

Public modules
--------------
``units``               explicit unit conversions (no implicit scaling)
``pitzer_temperature``  the nine-coefficient PhreeSCALE temperature function, the
                        six-coefficient standard PHREEQC function, and the
                        volumetric polynomial of Lach et al. (2016) Eq. (30)
``pitzer_parameters``   strict reader for ``PITZER`` blocks
``pitzer_activity``     the complete Pitzer activity model (gamma, phi, a_w)
``water_properties``    pure-water density, dielectric constant, A_phi and A_V
``dialect``             dialect identifiers and strict resolution
``database``            read-only structural reader for HyPiT-style databases
"""

from .dialect import ThermodynamicDialect, resolve_dialect
from .pitzer_activity import (
    ActivityModelError,
    ActivityResult,
    etheta_values,
    evaluate_pitzer_activity,
    mean_activity_coefficient,
)
from .pitzer_parameters import PitzerDatabase, PitzerDatabaseError, parse_pitzer_block, species_charge
from .pitzer_temperature import (
    PHREESCALE_T_MAX_K,
    PHREESCALE_T_MIN_K,
    DialectMismatchError,
    standard_derivative,
    standard_value,
    temperature_derivative,
    temperature_value,
    validate_temperature,
    volumetric_value,
)
from .units import CM3_PER_MOL_TO_M3_PER_MOL, cm3_per_mol_to_m3_per_mol
from .water_properties import WaterPropertyError, WaterState, water_state

__all__ = [
    "CM3_PER_MOL_TO_M3_PER_MOL",
    "PHREESCALE_T_MAX_K",
    "PHREESCALE_T_MIN_K",
    "ActivityModelError",
    "ActivityResult",
    "DialectMismatchError",
    "PitzerDatabase",
    "PitzerDatabaseError",
    "ThermodynamicDialect",
    "WaterPropertyError",
    "WaterState",
    "cm3_per_mol_to_m3_per_mol",
    "etheta_values",
    "evaluate_pitzer_activity",
    "mean_activity_coefficient",
    "parse_pitzer_block",
    "resolve_dialect",
    "species_charge",
    "standard_derivative",
    "standard_value",
    "temperature_derivative",
    "temperature_value",
    "validate_temperature",
    "volumetric_value",
    "water_state",
]
