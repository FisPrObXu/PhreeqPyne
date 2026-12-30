# H-A1 | Matched outer-cell experiment

This experiment asks whether interior radial refinement changes phase allocation when the outer reacting control volume has fixed initial volume, area, porosity and conductance. It leaves the outer cell unresolved. The model has no particle-size prediction for gold, and no independent bath sink in these controls.

## Requirements

Use the frozen research candidate for the PK k040 D050 24 h study. The defaults are `candidate/src/phreeqpyne` and `runtime/win-x64` under this directory. Supply `--candidate path/to/src --runtime path/to/win-x64` to use another folder layout. The files in `protocol.json` identify the expected solver source, resources, runtime and native inputs by SHA-256. Keep line endings of the frozen code and binary-verified inputs unchanged. The runtime includes PhreeqcRM, the selected-output and checkpoint libraries and the Thermoddem V1.10 database. The reference environment was Windows x64, CPython 3.12.3 and NumPy 1.26.4. The extraction program uses the Python standard library.

## Commands

Use a fresh output root. The first command only checks solver identity and writes input files. The second invokes isolated native workers sequentially. The 24 h run includes an exact 4 h target. The third reconstructs endpoints, conductances and numerical comparisons from native outputs. Existing case directories and summary directories are never overwritten.

```text
python -B -X utf8 experiment.py prepare --out runs
python -B -X utf8 experiment.py run --out runs
python -B -X utf8 extract.py --runs runs --out results24
python -B -X utf8 inventory.py --runs runs --file results24/inventory.csv
python -B -X utf8 supply.py --runs runs --out results24/supply
```

To run only the 4 h H08 A/B pair, use the separate commands below. Skip this if the full 24 h runs already exist.

```text
python -B -X utf8 experiment.py run H08A H08B --hours 4 --out short
python -B -X utf8 extract.py H08A H08B --runs short --out results4
```

An optional temporal sensitivity uses the same H08 geometry with a 900 s upper bound. Request it after verifying the spatial comparisons.

```text
python -B -X utf8 experiment.py run T08A T08B --out runs
python -B -X utf8 extract.py H04A H08A H16A H04B H08B H16B C04A C08A T08A T08B --runs runs --out results_time
```

The portable command checks the numerical identities and shell geometry. It omits the local cross-reference to earlier private trajectories, local priority receipts and extra snapshots, which were outside the physical solve. Native outputs include the trial metadata, control and closure tables, rollback journal, rolling restart slots, native tables and final checkpoint. The checksums of run metadata and timing files can change across machines. A 4 h run ends at its final checkpoint. A 24 h run records 4 h in the trajectory tables. Distinct bath chemistry must be applied before initialization in a separate case directory. Never initialize a new bath condition by relabelling a control checkpoint.

## Design and interpretation

- All grids retain faces at radii 37.5, 43.75 and 50 µm. H04 has an extra face at 18.75 µm. H08 divides the inner 37.5 µm into six equal radial intervals. H16 halves those six intervals and splits 37.5–43.75 µm into three. The outer 6.25 µm cell is unchanged. The face coordinates identify initial material regions.
- The scenarios share a spherical grain, initial porosity 0.2, k₀ = 6.4 × 10⁻⁸ mol m⁻² s⁻¹, effective diffusivity D = 5 × 10⁻¹⁴ m² s⁻¹, interfacial transfer coefficient k = 1.8709303412809725 × 10⁻⁸ m s⁻¹ and porosity exponent zero. Area is 1.875 times the initial external area distributed by initial hematite inventory. Complete sulfur release at the start of the hot hold is a conditional end member. The inputs are uncalibrated. Magnetite and chalcocite are excluded from the shells from the outset. Chalcopyrite, bornite, pyrite and native gold remain available. The bulk solution forms no solid in these controls.
- The common time-step cap is 1800 s. In the reference H16A trajectory two nonlinear failures in the first hour caused a rollback and subdivision. The accepted intervals were 1800, 900, 450 and 450 s. C04A and C08A impose the corresponding extra target times. Compare these with H16A and compare H04B, H08B and H16B within B. Check `first_hour_synchronized` for each aligned pair on a new system. Subsequent step sizes remain adaptive.
- In `endpoints.csv`, Ccp, Bn and Py are formula-unit inventories in µmol per vessel, Au is native gold in nmol per vessel, and R is the bornite/chalcopyrite mass ratio. An absent denominator yields an empty R. Hematite consumption is 100 times the fractional loss relative to its own initial inventory. Cu and S are signed cumulative inward amounts at the particle surface from the face table, in µmol per vessel. The outer pair-Cu share equals 100 times the fraction of Cu in chalcopyrite and bornite held by the outermost cell. The outer gold stock is in nmol.
- In `conductance.csv`, G is in m³ s⁻¹ per grain. The spherical outer-cell centroid determines the distance from the cell centre to its exterior. Resistances from that distance divided by D and from the reciprocal of k are added, then external area is divided by the resulting resistance. Independently, net inward Cu transfer divided by the time interval, population and pre-morph aqueous concentration difference gives two reconstructions. One uses the face table including local closure residuals. The other uses the pre-reaction transport balance.
- In `inventory.csv`, the local hematite requirement is a conservative inventory bound at the accepted time steps. For each shell, subtract all initial aqueous and non-hematite Fe, every inward Fe contribution across both faces and the moving boundary, absolute local residuals and budget errors from the final paired sulfide Fe. Keep the positive part and sum over the indicated shells. Even re-entering iron counts as an import. The result does not trace atoms or resolve turnover within a time step. The all-shell gross arrival total includes internal exchange and cannot be interpreted as an external flux.
- For the two sulfides, let z be their combined molar Cu/Fe ratio. Their formula-unit ratio Bn/Ccp equals (z−1)/(5−z). The logarithmic sensitivity of the mass ratio R to z is 4z/[(z−1)(5−z)]. A large value flags amplification near a small phase denominator. This is a stoichiometric identity and carries no kinetic information.
- Compare every required adjacent pair at 24 h in `comparisons.csv`. The absolute relative changes in R and both phase inventories must remain within 15% and 10%, respectively. Hematite consumption must differ by at most 1 percentage point, and the range in each conductance estimate over all intervals in each pair must be below 1% relative to the minimum. All use the coarser or original control as the reference for response changes. A positive result applies only to the tested geometry and time. An independent 96 h check would be needed to assess day 4. The 24 h model has no corresponding experimental diffraction point.

## Exploratory supply bounds

The supply diagnostic is a post hoc balance test at 24 h. To reproduce it from a released aggregate table without the native runtime, run `python -B -X utf8 supply.py --input supply_input.csv --out bounds_rebuilt`. This stage reads the packaged protocol but performs no new reactive-transport solve. Native reconstruction instead uses the run directories as in the first command block.

An optional independent check uses `python -B -X utf8 supply_check.py bounds_rebuilt` with SciPy (tested with 1.16.2). It solves linear programs in chalcopyrite, bornite and pyrite formula units and throughput, using the mass inequality and elemental formulas directly. The programs examine a relaxed set of necessary inequalities. They cannot prove that a particular mineral assemblage forms.

All stock and transfer columns in `supply_input.csv` are µmol per vessel. M_Ccp and M_Bn are formula masses in g/mol, calculated from native phase masses and moles. Initial and final aqueous and solid inventories refer to all particle shells, excluding the bath. Cu and S net input is cumulative signed aqueous transport across the exterior, reconstructed from each accepted transport balance before the moving-boundary adjustment. Gross gains and losses from that adjustment are recorded separately. The absolute-error allowances include local residuals and absolute closure discrepancies.

Let α and β be fractions of the reference net Cu and S influxes. The conditional lower bound C on Cu in the two sulfides is initial Cu plus α times the reference influx, less all final reference aqueous and other solid Cu, gross Cu lost to boundary adjustment and the Cu error allowance, with a floor of zero. This limits alternative Cu sinks to their reference budgets. The Fe cap F combines the outer cell’s net hematite release, all its initial non-hematite Fe, every gross signed-face or moving-boundary contribution into that cell and its absolute Fe error allowance. All Cu retained below that cell is additionally allowed to bind one Fe per Cu, the chalcopyrite limit. This assumes subsurface Cu storage does not exceed its reference value.

At equal phase masses, z* = (M_Bn + 5 M_Ccp)/(M_Bn + M_Ccp). For whole-particle R ≤ 1, the two sulfides need at least C/z* Fe and C(1+3/z*)/2 S. This gives the maximum admissible α at fixed F. The S cap grants all initial S, β times net S influx, every positive moving-boundary contribution and the S error allowance to the products. Allocating all S remaining after the minimum paired demand to pyrite gives an upper bound on its inventory. The baseline Py abundance is a conditional reference only. No pyrite reaction is suppressed, and no solid is transferred.

The `common_limit` rows use the largest common α=β feasible by the Fe bound in both fluids. The code also checks the endpoints and the possible kink of this piecewise-linear sulfur budget. It reports a separate maximum if required. Identical fractional throttling is a limiting scenario. A common diffusion coefficient alone does not impose it, because the two concentration gradients can change independently. The `Fe_only` rows keep both fluxes at their reference values and report the additional Fe needed and any S shortfall for retaining reference Py. A positive slack gives no kinetic guarantee. Enhanced inward Cu penetration, a changed alternate Cu sink, different moving-boundary transfers or a new Fe source would require a new calculation.
