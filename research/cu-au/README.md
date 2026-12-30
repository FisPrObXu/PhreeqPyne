# Copper and gold during hydrothermal replacement of hematite

This research snapshot accompanies a simulation study at 240 °C and 33 bar. Its reference path comprises 253 hours in acetate fluid A and 480 hours in phosphate-bearing fluid B. The short experiments use the same chemistry within each controlled pair. They test which features can survive changes in geometry, time resolution, reservoir competition and the timing of aqueous sampling.

**Scope.** The simulation misses the observed switch in the dominant copper sulfide in B. A was stopped safely before days 15 and 20. There are no day-1 diffraction data. No parameter is fitted to crystal counts. The natural-gold inventory gives neither a particle size nor a number density. The original reference closes the external reservoir to solid precipitation. The independent Cu₂S sensitivity has a bath-only solid store. No precipitate is moved from the bath to the grain.

## Reproduce the numerical analysis

Start from this directory in an unpacked copy or a clean checkout of this research branch. Use Python 3.12, NumPy 1.26.4 and pandas 2.3.3 as in the reference environment. The data checks do not invoke a chemical solver. A new result directory is required.

```text
python -B -X utf8 verify.py
python -B -X utf8 analyse.py rebuilt
python -B -X utf8 crosscheck/rebuild.py --data reduced --supply tables/ha/supply --out checked
python -B -X utf8 ha/supply.py --input tables/ha/supply/supply_input.csv --out bounds_rebuilt
python -B -X utf8 threshold.py threshold_rebuilt.csv
python -B -X utf8 gold/verify.py
python -B -X utf8 gold/conditional/verify.py
python -B -X utf8 gold/conditional/rates.py
python -B -X utf8 native/verify.py
```

Use a new scratch folder containing a copy of bath900/results900/states.csv to run bath900/interpretation.py with --h-summary bath/results and --t-summary followed by the scratch path. The result should match bath900/results900/log_ratio.csv. The additional linear programming check in ha/supply_check.py uses SciPy. See crosscheck/README.md.

## Start native cases

Supply the exact Windows x64 runtime described in native/README.md and runtime/win-x64/manifest.json. The frozen loaders check the original engine, project bridges, headers where required by a build, and the original database fingerprints. No DLL, external engine source archive, or Thermoddem database is distributed. The fresh build recipe has not been validated for binary identity. An alternative build needs separate validation and its own manifest. No identity guard is disabled here.

```text
python -B -X utf8 baseline.py A
python -B -X utf8 baseline.py B
python -B -X utf8 ha/experiment.py prepare --candidate candidate/src --runtime runtime/win-x64 --out plan
```

The baseline commands validate the supplied runtime, source identity, inputs and targets. Adding --run with an unused path requests a fresh trajectory. The launch wrapper reproduces the settings and target schedule, including the historical proposal rule in cost_control.py. The archived long trajectories were continued from checkpoints at 24, 96 and 216 h. A fresh single run is not asserted to be a byte-identical checkpoint replay. Use the archived state tables for the exact reported numbers. No new long reference calculation was needed to prepare this snapshot.

For the 24 h tests use ha/README.md and pass --candidate candidate/src --runtime runtime/win-x64 from the package root. The reference source is candidate/src, not solver/src. bath/ and bath900/ contain the separate on-arm drivers at 1,800 and 900 s. Point HA_SOURCE to the absolute path of candidate/src. Use separate fresh output directories as described by the two README files. Compare with H08 and T08 respectively. The paired on-minus-off analysis reuses the off arms. See gold/README.md and gold/conditional/README.md for separate chemical projections. These projections never replace the accepted path.

## Data map and units

- reference/A and reference/B contain the input JSON and lossless gzipped CSV files for particle and bath inventories, solutions, time steps with face transport, water exchange, precursor release and conservation. The scale is mol per representative particle for shell inventories, mol per vessel for bulk terms and seconds for time. Multiply particle amounts by population_count once. Shell indices start at zero in the core. Face transport is positive inward. Independent and nested regions must not be summed.
- derived/ contains the six-hundred-plus-step and nine-hundred-plus-step reference diagnostics. R is the mass of bornite divided by that of chalcopyrite, chi is their joint molar Cu/Fe ratio and Hem_consumed_pct uses the original hematite inventory. Hem_pct uses the five-phase denominator. The saturation indices and activity differences in activity.csv are base-ten logarithms. limits.csv uses a chalcopyrite saturation tolerance of 1e-6. source_budget.csv supplies independent reference values for the gold source-bound checks. Missing cells are unavailable or undefined.
- diagnostics/ includes all ten 24 h controls and their numerical checks. H denotes the 1,800 s cap, C matches the actual first-hour steps of A on the finest mesh, T denotes the 900 s cap. The two-digit number counts shells. Positions and inventories refer to the original material zones. Volume-weighted transfers, shell budgets and source data are in transport, regions and states. Time is in h where marked h. Element amounts in the reduced tables are µmol per vessel except Au in nmol. Drift and residual columns explicitly marked mol retain mol. See ha/README.md for definitions. Local flags are retained, including the cumulative excursions in H16A.
- reduced/ contains the ten-case independent extraction. tables/ha/ contains the first grid comparison, the ten-case supply budgets and the three vertices of the analytical Fe and S constraints. No fitted kinetic law is implied. The earlier four-shell runs use a different first-step schedule.
- bath/results and bath900/results900 contain the 24 h paired reservoir results and error checks. The synthetic supply time is unchanged. The difference in log mass ratios partitions algebraically into log changes of numerator and denominator. It does not identify a physical reaction path.
- gold/ and gold/conditional/ contain aqueous species, state and step identities, conditional projections, nine threshold crossings and checks. tables/au/static_bath.csv gives the isolated reservoir tests. No isolated inventory is counted in the coupled vessel.
- figures/ contains the numerical Origin source coordinates for quantitative panels. Figures 1e,f and 3–13 use historical/ and tables/. Figures 14–17 use derived/activity.csv, the two regions/endpoints tables, tables/ha/threshold.csv and tables/au/threshold_transitions.csv. Within-category offsets only separate symbols. Refer to historical/index.csv and units.csv using the original data/ basename convention. Table 1 is tables/gradual_release.csv and Table 2 is tables/access.csv. The earlier phases are chart readings from incompletely recovered solids. Laser values are reported summaries. Instrument signals, image plates and qualitative Figure 2 are outside this numerical deposit. The experimental material requires separate permission for reuse.
- solver/ is a later development snapshot with the opt-in early rejection and replay correction. See diagnostics/solver_pair.json. Its default remains legacy. The timing case has a distinct gradual sulfur source. It does not validate the rapid-release geological model.
- SHA256SUMS covers this tree except itself. Preserve the exact line endings. Only the notebook DLL/database defaults and auxiliary CFAS output locations were made portable. They do not enter the particle worker.

## Provenance and rights

Project software is subject to the accompanying GPL version 3 license. External materials retain their own terms. PhreeqcRM 3.8.6 comes from [USGS](https://github.com/phreeqc-dev/phreeqcrm/tree/v3.8.6). The Thermoddem V1.10 database dated 15 December 2020 is from [BRGM](https://thermoddem.brgm.fr/). The acetate definitions in the chemistry module identify the LLNL-derived parameters separately. The runtime license does not relicense that database or those parameters. Data authorship, reuse terms and archival identifiers await author confirmation. Cite the precise Git commit for this review snapshot.
