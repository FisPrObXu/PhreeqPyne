"""Summarize only completed, inventory/time-matched causal experiments."""
import json
import numpy as np
from .next_stage import ROOT,OUT,atomic_json,write_csv
from .next_comparison import load_baseline
from .linked import CHANNELS

def summarize_causal():
    path=OUT/'causal_protocol.json'
    if not path.exists():return
    protocol=json.loads(path.read_text(encoding='utf8'));completed={}
    for job in protocol['jobs']:
        p=OUT/'p0'/job['name']/'result.json'
        if p.exists():completed[job['name']]=json.loads(p.read_text(encoding='utf8'))
    cut=[]
    for level in ('coarse','fine'):
        full=completed.get('causal_'+level+'_feedback_cut_full');off=completed.get('causal_'+level+'_feedback_cut_hematite_off')
        if full is not None and off is not None:
            matched=np.array_equal([r['time_s'] for r in full['trace']],[r['time_s'] for r in off['trace']])
            unchanged=all(full['checkpoint'][d]==off['checkpoint'][d] for d in ('bulk','surface'))
            cut.append({'resolution':level,'physical_times_identical':matched,'entire_bulk_surface_state_exactly_equal':unchanged,'passed':matched and unchanged})
    baselines={'coarse':load_baseline(protocol['full_coarse_reference'])}
    p=OUT/'p0'/'full_joint_refined'/'result.json'
    if p.exists():baselines['fine']=json.loads(p.read_text(encoding='utf8'))
    rows=[]
    metric_names=['interior_Cu_aq_mol','interior_Cu_solid_mol','interior_Fe_aq_mol','interior_Fe_solid_mol',
        'interior_Pyrite_mol','interior_Chalcopyrite(alpha)_mol','interior_Bornite(alpha)_mol','interior_Au(element)_mol',
        'surface_pH','surface_pe',*[f'surface_{e}_aq_mol' for e in ('Cu','Fe','S','Au')],'surface_Au(element)_mol']
    def value(result,quantity):
        if quantity.startswith('exchange_'):
            e=quantity[len('exchange_'):]
            return float(result['legacy_trace']['cumulative_surface_to_interior_'+e+'_mol']) if 'legacy_trace' in result else float(result['cumulative_inner'][CHANNELS.index(e)])
        return float(result['metrics'][quantity])
    for intervention in ('surface_Cu_sulfides_off','interior_hematite_off'):
        if 'fine' not in baselines or any('causal_'+level+'_'+intervention not in completed for level in ('coarse','fine')):continue
        for level,base in baselines.items():
            result=completed['causal_'+level+'_'+intervention]
            reference=[float(r['time_s']) for r in base['trace']] if 'trace' in base else base['legacy_times_s']
            if reference is not None and not np.array_equal(reference,[r['time_s'] for r in result['trace']]):raise ValueError('causal physical intervals differ')
            for e in ('Cu','Fe','S','Au'):
                np.testing.assert_allclose(base['metrics']['initial_'+e+'_mol'],result['metrics']['initial_'+e+'_mol'],rtol=1e-14,atol=1e-25)
        for quantity in [*metric_names,*['exchange_'+e for e in ('Cu','Fe','S','Au')]]:
            values={level:[value(baselines[level],quantity),value(completed['causal_'+level+'_'+intervention],quantity)] for level in ('coarse','fine')}
            coarse,fine=values['coarse'],values['fine'];effect=fine[1]-fine[0];envelope=abs(fine[0]-coarse[0])+abs(fine[1]-coarse[1])
            rows.append({'intervention':intervention,'quantity':quantity,'coarse_full':coarse[0],'coarse_intervention':coarse[1],
                'fine_full':fine[0],'fine_intervention':fine[1],'fine_effect':effect,'coarse_effect':coarse[1]-coarse[0],
                'observed_resolution_change_envelope':envelope,'effect_over_observed_change':abs(effect)/max(envelope,1e-30),
                'scope':'Combined observed mesh/time changes; neither confidence interval nor rigorous continuum-error bound. Net transport is not source attribution.'})
    write_csv(OUT/'causal_effects.csv',rows);write_csv(OUT/'feedback_cut_acceptance.csv',cut)
    atomic_json(OUT/'causal_status.json',{'declared_cases':len(protocol['jobs']),'completed_cases':list(completed),
        'status':'INCOMPLETE' if len(completed)!=len(protocol['jobs']) or len(rows)==0 or len(cut)<2 else 'FAILED_FEEDBACK_CUT' if not all(r['passed'] for r in cut) else 'COMPUTED_EFFECTS_REQUIRE_GLOBAL_CONVERGENCE_REVIEW',
        'feedback_cut_checks':cut,'effects_rows':len(rows)})
