# Pyneral particle solver research snapshot

This source snapshot retains the default `legacy` nonlinear solver and time controller. An optional experimental rejection rule uses the existing 24-iteration repeated-failure check and a single check at iteration 48. It can reject a trial only. The reset/replay fix stores the actual solution cell immediately before the first equilibrium evaluation on a replacement PhreeqcRM handle. Historical checkpoints keep their own source fingerprints and require their matching software. No changes to phase kinetics or chemical databases are included in the package.

The project supplies the GNU General Public License version 3 in LICENSE. The Windows chemical-engine runtime, database and any third-party rights to those materials are separate. The package version remains 7.1.0.dev0. Use the source hashes to distinguish it from previous development builds.

The public copy leaves two machine-specific defaults in the separate notebook helper (`src/phreeqpyne/config.py`) empty. Users of that helper must supply their own library and database paths. The particle driver reads `PYNERAL_RUNTIME` through its own runtime module. All particle source and resource files match the research build byte for byte.

## Unit tests without a chemical engine

Use an existing environment with the dependencies in pyproject.toml and pytest. The local verification environment used Python 3.12.3, NumPy 1.26.4, pandas 2.3.3, psutil 5.9.8 and pytest 8.3.4. Run from this directory.

```powershell
python -B -X utf8 -m pytest -p no:cacheprovider -q tests/test_particle_prefix48.py tests/test_pyneral_progress.py
```

These tests use synthetic iteration traces and simulated engine callbacks. They do not establish thermodynamic validity, convergence, conservation or speed.

## Native usage on Windows x64

Set PYNERAL_RUNTIME in the shell to an independently obtained, compatible runtime directory with the project manifest. The worker checks the manifest and every listed member. The expected manifest SHA-256 is `58345210fd4c6ed6cc7ea541b969429e15f2b50a152e467f0aa408395b4ddbf1`. That runtime uses USGS PhreeqcRM 3.8.6, one thread, the project bridges and PHREEQC_ThermoddemV1.10_15Dec2020.dat (SHA-256 `91530960368980a452a7c890b24ed40822076fd445e62c286723615f73cf564f`). No binaries, database or runtime archive are supplied here. The native examples need these assets. Use a fresh output directory per command.

```powershell
$env:PYTHONPATH = (Resolve-Path ./src).Path
python -B -X utf8 -m phreeqpyne.cli particle validate --config numerical_test/optional.json --series A --hours 2 --interval-s 600
python -B -X utf8 -m phreeqpyne.cli particle run --config numerical_test/optional.json --series A --hours 2 --interval-s 600 --output before --interrupt-at 1800
python -B -X utf8 -m phreeqpyne.cli particle resume --config numerical_test/optional.json --series A --hours 2 --interval-s 600 --resume-dir before --output after
```

A deliberate interruption returns exit code 75 after a safe boundary. Resume only after verifying the interrupt event. The example sets `execution.rollback` to `rm_cells_v1` and `execution.nonlinear` to `repeat_prefix48_v1`. Omit the execution block to retain the defaults. The optional rule has no claim of general acceleration. The example uses a synthetic release schedule.

## Separate numerical comparison

The 24 h B comparison uses the conditional first-order sulfur-release scenario in numerical_test/B_off4.json with a 1,800 s initial target. It tests a separate pre-equilibrium phase-selection order for this case only. The paired driver creates a local copy of the same source tree in a new work directory and applies the same test-only initialization order to both arms. All shell chalcocite and magnetite start at zero and remain excluded. The vessel has no bulk mineral sink. The legacy arm records iteration diagnostics without early rejection. Both arms use verified RM rollback and a cold restart. The configuration is a numerical diagnostic, unsuitable for kinetic calibration.

```powershell
python -B -X utf8 numerical_test/paired.py
```

The paired driver requires the same independently supplied runtime. It writes two subdirectories under numerical_test/paired and a source copy under numerical_test/_temp/paired. The driver refuses to overwrite an existing run. Remove the temporary copy only after the processes exit and a matching source version is preserved. The acceptance and stopping rules are in numerical_test/DESIGN.md.
