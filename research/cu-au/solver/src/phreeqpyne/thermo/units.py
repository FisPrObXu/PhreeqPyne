"""Explicit unit conversions used by the ICDR/thermodynamic code.

PHREEQC databases write molar volumes in cm3/mol; the ICDR kernel works in SI
(m3/mol).  Conversions are named so that no call site can silently mix the two.
"""

from __future__ import annotations

CM3_PER_MOL_TO_M3_PER_MOL = 1.0e-6
"""One cm3/mol equals 1e-6 m3/mol (exact by definition of the litre)."""

BAR_TO_PA = 1.0e5
"""One bar equals 1e5 Pa (exact)."""

ATM_TO_PA = 101325.0
"""One standard atmosphere equals 101325 Pa (exact)."""

KG_PER_MOL_WATER = 0.01801528
"""Molar mass of water, kg/mol (IUPAC 2013 atomic weights; document if changed)."""


def cm3_per_mol_to_m3_per_mol(value_cm3_per_mol: float) -> float:
    """Convert a molar volume from cm3/mol to m3/mol."""

    return float(value_cm3_per_mol) * CM3_PER_MOL_TO_M3_PER_MOL


def m3_per_mol_to_cm3_per_mol(value_m3_per_mol: float) -> float:
    """Convert a molar volume from m3/mol to cm3/mol."""

    return float(value_m3_per_mol) / CM3_PER_MOL_TO_M3_PER_MOL


def bar_to_pa(value_bar: float) -> float:
    """Convert a pressure from bar to pascal."""

    return float(value_bar) * BAR_TO_PA


def pa_to_bar(value_pa: float) -> float:
    """Convert a pressure from pascal to bar."""

    return float(value_pa) / BAR_TO_PA
