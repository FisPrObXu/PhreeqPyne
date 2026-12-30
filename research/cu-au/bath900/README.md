# Paired temporal contrast on the H08 grid

This optional comparison requires exactly the frozen H-A source and compatible, independently obtained Windows x64 runtime described by the H08 bath experiment. The T08 open runs use the same model, shell selection, bath-only supply parameters, 8 cells, release schedule and targets. The maximum time step changes from 1800 s to 900 s. The grid identifier records that change. The H08 checks inside the reused worker refer to the geometry shared by H08 and T08. SHA-256 identities in protocol.json bind the separate T08 input. Preserve the original line endings.

Set HA_SOURCE to the source root containing the frozen phreeqpyne package and PYNERAL_RUNTIME to the verified native runtime. Use four distinct directories for the complete H08 and T08 runs. Each run directory contains A and B case folders. H08_OFF and T08_OFF point to the corresponding closed-bath controls, H08_ON to the previous open-bath run, and H08_RESULTS to its audited summary containing states.csv. Use fresh names for outputs. The integration validates configuration and identities again in both workers. The optional check launches no numerical integration.

```powershell
python -B -X utf8 experiment.py check --source "$env:HA_SOURCE" --runtime "$env:PYNERAL_RUNTIME" --output check900
python -B -X utf8 experiment.py run --source "$env:HA_SOURCE" --runtime "$env:PYNERAL_RUNTIME" --output on900
python -B -X utf8 audit.py --off "$env:T08_OFF" --on on900 --output results900
python -B -X utf8 effects.py --h-summary "$env:H08_RESULTS" --h-off "$env:H08_OFF" --h-on "$env:H08_ON" --t-summary results900 --t-off "$env:T08_OFF" --t-on on900
```

The optional H08 comparison against neighboring closed-bath grids reads the raw H-A parent directory containing H04, H08, H16, C04, C08 and T08. It writes a separate discretization.csv under H08_RESULTS and refuses to replace an existing file.

```powershell
python -B -X utf8 discretization.py --ha "$env:HA_CASES" --on "$env:H08_ON" --results "$env:H08_RESULTS"
```

In paired_effects.csv, change_1800 and change_900 are the signed on-minus-off effects at each step cap. The reported percentage gap divides their absolute difference by the absolute 1800 s effect and is blank for a zero denominator. The direction flag requires the same nonzero sign above a cumulative atomic-drift diagnostic in both intervals. The amplitude flag additionally requires an effect gap of at most 10%. Individual time shifts of each arm are reported next to the paired effects. This diagnostic is conditional on the chosen geometry, chemistry and synthetic supply hypothesis. It supplies no spatial error bound for the open arms and no measurement of bath precipitation kinetics.
