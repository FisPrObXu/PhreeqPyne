# Selective bath Cu₂S sensitivity on H08

This research driver uses the frozen H-A source tree. Its input is the same H08 geometry and setup for A and B, with the single additional Cu₂S reservoir specified in `condition.json`. The chemical selection is bound before the first shell equilibrium. The open arm creates an independent bath domain with only Chalcocite(alpha), starting at zero. The old supply_v1 equilibrium target, finite growth fraction and unrestricted dissolution are retained. None of these rates were measured. The script checks the domain selection, runtime manifest, source and input hashes before launching. It copies the matching H-A source into an isolated work directory and replaces only the worker metadata hook and bath phase module. There is no installation step and no environment variable to enable precipitation. See DESIGN.md for the comparison and stopping rules.

Use a Windows x64 environment with the dependencies of the accompanying Pyneral source snapshot. Supply the matching H-A source root containing `phreeqpyne`, together with an independently obtained compatible PhreeqcRM runtime including the project bridges and Thermoddem data. The package contains no DLL or third-party database. Set HA_SOURCE and PYNERAL_RUNTIME in the shell to those directories. Preserve source line endings for identity checks. Run in a fresh working directory with these scripts and configuration files.

```powershell
python -B -X utf8 experiment.py check --source "$env:HA_SOURCE" --runtime "$env:PYNERAL_RUNTIME" --output preflight
```

The check does not launch integration. Once H-A qualification permits comparison, use a new output directory for the A/B pair. Reuse the verified H08 control directory containing A and B. The control audit can run separately without `--on`. Never overwrite a previous run.

```powershell
python -B -X utf8 experiment.py run --source "$env:HA_SOURCE" --runtime "$env:PYNERAL_RUNTIME" --output on
python -B -X utf8 audit.py --off "$env:HA_CONTROL" --on on --output results
```

The outputs include native states and rolling checkpoints in separate A and B directories. Preserve those directories with their launch receipts. The temporary source copy under the named output directory may be removed once processes have ended and the matching candidate and scripts are retained. The audit verifies full-vessel totals, separate phase selections, accepted-step conservation, rollback records, and the cumulative drift diagnostic. Regional conservation ratios are reported separately. Surface mineral proportions exclude the bath. The reported outer gold inventory is the metal in the outer numerical shell. It does not identify grain size, mineral contact or visible particles.
