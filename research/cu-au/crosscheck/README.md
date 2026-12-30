# Reconstructing H-A1 from reduced tables

The four reduced tables are `endpoints.csv`, `inventory.csv`, `conductance.csv` and `comparisons.csv`. Use the joint ten-case set, including both T08 cases. The two supply tables are `supply_input.csv` and `bounds.csv`. Use the versions that include the same ten cases. The examples below use folders named `reduced`, `supply`, `crosscheck` and `portable`. The folder arguments may be relative to any working directory.

```text
python -B -X utf8 crosscheck/rebuild.py --data reduced --supply supply --out checked
python -B -X utf8 portable/supply.py --input supply/supply_input.csv --out bounds_rebuilt
python -B -X utf8 portable/supply_check.py bounds_rebuilt
```

Use fresh output directory names. The first two commands require only Python's standard library and the adjacent protocol files. The last command is optional and requires SciPy. It checks the conditional feasibility bounds using independent linear programs in formula units. The `portable` folder includes the method definitions and full native run instructions.

The first command reconstructs 24 h bornite/chalcopyrite mass ratios from phase formula units and formula masses. It recovers hematite consumption by subtracting Fe in the three sulfides from final solid Fe, then comparing the remaining hematite Fe against initial solid Fe. This works for the specified zero-magnetite phase set. It checks solid sulfur, initial plus net native Au, the outer cell's two-sulfide Cu share and the conservative bound on the contribution from the initial outer hematite inventory. It compares these calculations with the released endpoints. It then rebuilds pairwise response differences and the full-step ranges in the three supplied conductance series. `checked/summary24.csv` and `checked/comparisons.csv` are the resulting tables. Stocks are in µmol per vessel, except native gold in nmol. Consumption and shares are in percent. G is in m³ s⁻¹ per grain.

The second command reconstructs the supply limits from initial and final solids and waterborne elements, signed aqueous transport, separate moving-boundary gains and losses, and numerical allowances. Compare `bounds_rebuilt/bounds.csv` with `supply/bounds.csv`. The sulfur and iron tests are post hoc accounting limits. They do not estimate a pore law, a crystallization rate or a solid replacement sequence.

These reductions do not contain all shell states, numerical retries or native restart data. Re-deriving conductance from concentrations and fluxes, or rechecking per-step mass balances and rollback, requires the native runs described in the portable guide.
