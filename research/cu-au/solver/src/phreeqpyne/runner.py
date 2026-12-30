"""Runtime integration with IPhreeqc.

The import of :mod:`phreeqpy` is intentionally local to ``run_simulation`` so
configuration and PHREEQC input generation remain testable on machines that do
not have the IPhreeqc DLL/SO installed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ModelConfig
from .phreeqc_builder import build_phreeqc_script


@dataclass(slots=True)
class SimulationResult:
    """In-memory result returned by a PHREEQC execution."""

    script: str
    selected_output: object


def run_simulation(config: ModelConfig) -> SimulationResult:
    """Run IPhreeqc with the configured database and return selected output."""

    import pandas as pd
    import phreeqpy.iphreeqc.phreeqc_dll as phreeqc_mod

    script = build_phreeqc_script(config)
    phreeqc = phreeqc_mod.IPhreeqc(config.runtime.dll_path)
    phreeqc.load_database(config.runtime.database_path)
    phreeqc.run_string(script)

    output = phreeqc.get_selected_output_array()
    if not output:
        return SimulationResult(script=script, selected_output=pd.DataFrame())

    header = [str(column).strip() for column in output[0]]
    selected_output = pd.DataFrame(output[1:], columns=header)
    selected_output = prepare_selected_output(selected_output, config)
    return SimulationResult(script=script, selected_output=selected_output)


def prepare_selected_output(selected_output: object, config: ModelConfig) -> object:
    """Apply workflow-aware selected-output post-processing."""

    if config.simulation_kind == "transport":
        selected_output = add_cell_columns(selected_output)
    selected_output = add_phase_percent_columns(selected_output, config)
    return selected_output


def add_cell_columns(selected_output: object) -> object:
    """Add notebook-compatible cell coordinate columns to selected output."""

    import pandas as pd

    if not isinstance(selected_output, pd.DataFrame) or selected_output.empty:
        return selected_output
    if "cell" in selected_output.columns and "cell_plot" in selected_output.columns:
        return selected_output

    source_column = None
    for candidate in ["soln", "solution"]:
        if candidate in selected_output.columns:
            source_column = candidate
            break
    if source_column is None:
        return selected_output

    result = selected_output.copy()
    cell_values = pd.to_numeric(result[source_column], errors="coerce")
    if "cell" not in result.columns:
        insert_at = result.columns.get_loc(source_column) + 1
        result.insert(insert_at, "cell", cell_values)
    if "cell_plot" not in result.columns:
        insert_at = result.columns.get_loc("cell") + 1
        result.insert(insert_at, "cell_plot", cell_values)
    return result


def add_phase_percent_columns(selected_output: object, config: ModelConfig | None = None) -> object:
    """Add explicit phase-fraction columns to selected output.

    The historical ``<phase>_pct`` column normalises the *selected phases only*
    by their own mole sum.  It is **not** a solid volume fraction, a mass
    fraction or a fraction of the whole system.  The same values are therefore
    also written as ``<phase>_selected_phase_mole_percent``, which names the
    quantity unambiguously.

    Negative amounts are never clipped silently: any row containing a negative
    phase amount produces ``NaN`` in every derived percent column and sets
    ``phase_amounts_negative`` so that a solver or inventory problem is visible
    instead of being hidden by a plot-friendly clip.
    """

    import pandas as pd

    if not isinstance(selected_output, pd.DataFrame) or selected_output.empty:
        return selected_output

    result = selected_output.copy()
    phase_columns = _phase_amount_columns(result, config)
    if not phase_columns:
        return result

    amounts = result[phase_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    negative_mask = (amounts < 0.0).any(axis=1)
    positive = amounts.clip(lower=0.0)
    row_sum = positive.sum(axis=1)
    valid = (row_sum > 0) & (~negative_mask)
    for column in phase_columns:
        values = pd.Series(0.0, index=result.index)
        values.loc[valid] = positive.loc[valid, column] / row_sum.loc[valid] * 100.0
        values.loc[negative_mask] = float("nan")
        result[f"{column}_pct"] = values
        result[f"{column}_selected_phase_mole_percent"] = values
    if bool(negative_mask.any()):
        result["phase_amounts_negative"] = negative_mask
    return result


def _phase_amount_columns(selected_output: object, config: ModelConfig | None = None) -> list[str]:
    configured_phases: list[str] = []
    if config is not None:
        configured_phases.extend(str(phase[0]) for phase in config.equilibrium_phases)
        configured_phases.extend(str(name) for name in config.selected_output.get("kinetic_reactants", []))
    candidates = [
        "HematitePK_m",
        *configured_phases,
        "Magnetite",
        "Chalcocite(alpha)",
        "Chalcopyrite(alpha)",
        "Bornite(alpha)",
        "Au(element)",
        "Pyrite",
        "Cu(element)",
    ]
    columns: list[str] = []
    for candidate in candidates:
        if candidate in selected_output.columns and candidate not in columns:
            columns.append(candidate)
    return columns
