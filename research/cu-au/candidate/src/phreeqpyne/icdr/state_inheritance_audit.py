"""Controlled live-memory versus reconstructed-input PHREEQC state audit.

No historical live engine is claimed to exist. A common full equilibrium is
first generated from the actual saved composition, then both paths start from
its measured native-double physical inventory. Only tagged diagnostic tasks
use this harness; all untagged calls retain the original adapter verbatim.
"""
import copy,re
import numpy as np
from .linked import CHANNELS,ELEMENTS,STOICH,CHEMISTRY_EXTENSIVE_SCALE,scale_raw_extensive
from .checkpoint_io import atomic_json


def identity_output(output):
    return output.replace(' -headings ',' -headings identity_actual_cb_scaled identity_soln_vol_scaled ').replace(
        '10 PUNCH ','10 PUNCH CHARGE_BALANCE, SOLN_VOL, ')


def install_live_state_audit(chemistry,directory):
    original_react=chemistry.react;original_command=chemistry.engine.run_string
    original_table=chemistry.engine.get_selected_output_array
    context={'canonical_seed':None,'native_table':None}
    def selected_table():
        table=original_table()
        if len(table)>1:context['native_table']=copy.deepcopy(table)
        return table
    chemistry.engine.get_selected_output_array=selected_table
    def command(text):
        if 'SOLUTION 999\n' in text:context['canonical_seed']=text
        return original_command(text)
    chemistry.engine.run_string=command
    def read_normalized(domain,charge_target):
        table=chemistry.engine.get_selected_output_array()
        d=dict(zip(map(str,table[0]),map(float,table[-1])))
        state=chemistry._read();state.amounts=(np.asarray(state.amounts)/CHEMISTRY_EXTENSIVE_SCALE).tolist()
        state.raw=scale_raw_extensive(state.raw,1/CHEMISTRY_EXTENSIVE_SCALE)
        for key in d:
            if key.endswith('_mol_per_reference_kg') or key=='water_kg_per_reference_kg':d[key]/=CHEMISTRY_EXTENSIVE_SCALE
        state.domain=domain;state.diagnostics=d
        state.diagnostics['charge_solver_residual_eq_per_reference_kg']=d['identity_actual_cb_scaled']/CHEMISTRY_EXTENSIVE_SCALE-(charge_target[0]-charge_target[1])
        state.amounts[10:12]=charge_target
        return state
    def react(state):
        if not state.domain.startswith('livepair/'):return original_react(state)
        # The common construction and the native-memory path use exactly the
        # same long-lived instance owned by this rank.
        common=original_react(state)
        # DUMP is a separate run_string and clears IPhreeqc's selected table.
        # Capture native doubles BEFORE that DUMP through the reader hook.
        table=context['native_table']
        if table is None:raise RuntimeError('Common native accepted doubles were not captured')
        physical=dict(zip(map(str,table[0]),map(float,table[-1])))
        raw_cpp=chemistry.lib.GetDumpString(chemistry.engine.id_).decode()
        seed=context['canonical_seed']
        if seed is None:raise RuntimeError('Canonical original transaction was not captured')
        initial={'aqueous_moles':{e:physical['total_'+e+'_mol_per_reference_kg'] for e in (*ELEMENTS,'H','O')},
            'water_kg':physical['water_kg_per_reference_kg'],'charge_eq':physical['identity_actual_cb_scaled'],
            'solution_volume_L':physical['identity_soln_vol_scaled'],'density_kg_L':physical['density_kg_L'],
            'mineral_moles':{p:physical['phase_'+p+'_mol_per_reference_kg'] for p in STOICH},
            'note':'These are actual native scaled quantities, before division by the1000 representative-size factor.'}
        domain=state.domain.removeprefix('livepair/');charge=list(state.amounts[10:12])
        # A: stay in the actual accepted native solution and assemblage memory.
        chemistry.engine.run_string(chemistry.output+'\nRUN_CELLS\n -cells 1\nEND\n')
        live=read_normalized(domain,charge)
        # B: canonical reset, complete RAW, total-element MODIFY, RUN_CELLS.
        # Preserve native-double phase moles instead of silently accepting the
        # 14-digit DUMP serialization as exactly equal to live memory.
        blocks=re.split(r'(?m)(?=^\s{2}-component\s+)',raw_cpp)
        for i,block in enumerate(blocks):
            match=re.match(r'\s*-component\s+(\S+)',block)
            if match and match[1] in STOICH:
                amount=initial['mineral_moles'][match[1]]
                blocks[i],count=re.subn(r'(?m)^(\s*-moles\s+)\S+',lambda m:m[1]+format(amount,'.17g'),block,count=1)
                if count!=1:raise ValueError('Missing actual mineral mole field')
        raw_cpp=''.join(blocks)
        scalars={'-total_h':initial['aqueous_moles']['H'],'-total_o':initial['aqueous_moles']['O'],
            '-cb':initial['charge_eq'],'-mass_water':initial['water_kg'],'-soln_vol':initial['solution_volume_L'],
            '-density':initial['density_kg_L']}
        for key,value in scalars.items():
            raw_cpp,count=re.subn(r'(?m)^(\s*'+re.escape(key)+r'\s+)\S+',lambda m:m[1]+format(value,'.17g'),raw_cpp,count=1)
            if count!=1:raise ValueError('Missing complete RAW scalar '+key)
        modify=['SOLUTION_MODIFY 1',f' -total_h {initial["aqueous_moles"]["H"]:.17g}',
            f' -total_o {initial["aqueous_moles"]["O"]:.17g}',f' -cb {initial["charge_eq"]:.17g}',
            f' -mass_water {initial["water_kg"]:.17g}',' -totals']
        modify.extend(f'  {e} {initial["aqueous_moles"][e]:.17g}' for e in ELEMENTS)
        chemistry.engine.run_string(seed)
        exact_command='DELETE\n -all\nEND\n'+raw_cpp+'\nEND\n'+chemistry.output+'\n'.join(modify)+'\nRUN_CELLS\n -cells 1\nEND\n'
        chemistry.engine.run_string(exact_command)
        rebuilt=read_normalized(domain,charge)
        name='state_pair_'+domain+'.json'
        if (directory/name).exists():raise ValueError('Live-state evidence may not be overwritten')
        atomic_json(directory/name,{'common_constructed_equilibrium':vars(common),
            'common_native_double_physical_input':initial,'A_live':vars(live),'B_reconstructed':vars(rebuilt),
            'B_exact_input':exact_command,'same_persistent_engine_instance':True,
            'scope':'Controlled live accepted state; original historical engine memory is unavailable',
            'charge_bookkeeping':'Both returned external states retain the original transported charge target; both PHREEQC trial inputs used the same measured native accepted charge.',
            'physical_input_matching':'B quantities encoded with17 significant digits from the measured A input, including actual EQUI phase moles; master-activity workspace is reconstructed from RAW.'})
        return rebuilt
    chemistry.react=react
