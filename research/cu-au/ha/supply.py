"""Conditional 0-24 h Fe and S feasibility bounds. No equilibrium or transport is rerun."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from experiment import PRIMARY, PROTOCOL, config, digest, require
from extract import read, write


def extract_budget(root, case):
    n = int(case[1:3])
    d = root / case[:3] / case[-1]
    out = d / 'out' / case[-1]
    trial = read(d/'trial.json')
    require(trial['template_sha256'] == digest(config(case)) and trial['series'] == case[-1], case)
    require(all(trial[k] == PROTOCOL[k] for k in ('runtime','resources','sources')), case)
    require(read(d/'performance.json')['controls'] and not trial['pilot_bulk_chc']['enabled'], case)
    meta = read(d/'output_commit.json')['tables']
    def table(name):
        path = out / (name + '.csv')
        require(digest(path.read_bytes()) == meta[path.name]['sha256'], name)
        with path.open('r',encoding='utf8',newline='') as f:
            yield from csv.DictReader(f)
    p = {(int(x['step_index']),int(x['shell_index'])):x for x in table('particle_trajectory')}
    scale = float(p[0,0]['population_count'])*1e6
    last = max(j for j,i in p)
    require(float(p[last,0]['time_s'])==86400 and float(p[0,0]['time_s'])==0,case)
    m = {(int(x['step_index']),int(x['shell_index'])):x for x in table('morph_ledger')}
    a = {(int(x['step_index']),int(x['shell_index']),x['element']):x
         for x in table('step_conservation_regions_v6') if x['element'] in ('Cu','Fe','S') and int(x['region_index'])>0}
    def amount(j,key,indices=range(n)):
        return scale * sum(float(p[j,i][key]) for i in indices)
    def total(j,e,indices=range(n)):
        return amount(j,'total_'+e+'_mol',indices)
    def phase(j,tag,indices=range(n)):
        return amount(j,'phase_'+tag+'_mol',indices)
    outer=[n-1]
    values = dict(case=case)
    for e in ('Cu','Fe','S'):
        for label,j in [('initial',0),('final',last)]:
            aq = amount(j,'aq_'+e+'_mol')
            solid = amount(j,'solid_'+e+'_mol')
            require(abs(total(j,e)-aq-solid)<1e-8,(case,label,e))
            values[label+'_aq_'+e] = aq
            values[label+'_solid_'+e] = solid
        signed = gain = loss = epsilon = correction = arrivals = outer_error = 0.
        for j in range(1,last+1):
            face = 0.
            for i in range(n):
                row = a[j,i,e]
                inner_face = face
                face += float(row['baseline_mol'])*scale-total(j-1,e,[i])
                transfer = float(m[j,i]['transfer_'+e+'_mol_per_particle'])*scale
                residual = float(row['residual_mol'])*scale
                err = total(j,e,[i])-total(j-1,e,[i])-face+inner_face+transfer-residual
                require(abs(err)<1e-8,(case,e,j,i))
                budget_error = abs(residual)+abs(err)
                epsilon += budget_error
                correction += residual+err
                gain += max(-transfer,0.)
                loss += max(transfer,0.)
                if i==n-1:
                    arrivals += max(face,0.)+max(-inner_face,0.)+max(-transfer,0.)
                    outer_error += budget_error
            signed += face
        error = total(last,e)-total(0,e)-signed-gain+loss-correction
        require(abs(error)<1e-8,(case,e,error))
        values[e+'_net_in'] = signed
        values[e+'_morph_gain'] = gain
        values[e+'_morph_loss'] = loss
        values[e+'_absolute_error'] = epsilon+abs(error)
        values[e+'_budget_error'] = error
        if e=='Fe':
            values['outer_Fe_gross_arrivals'] = arrivals
            values['outer_Fe_error'] = outer_error
    values['outer_Hem_release_Fe'] = 2*(phase(0,'Hematite',outer)-phase(last,'Hematite',outer))
    values['outer_nonHem_initial_Fe'] = total(0,'Fe',outer)-2*phase(0,'Hematite',outer)
    values['subsurface_final_Cu'] = total(last,'Cu',range(n-1))
    for tag,name in [('Ccp','Chalcopyrite_alpha'),('Bn','Bornite_alpha')]:
        values[tag] = phase(last,name)
        values['M_'+tag] = amount(last,'phase_'+name+'_mass_g')/values[tag]
    values['Py'] = phase(last,'Pyrite')
    values['nonpair_solid_Cu'] = values['final_solid_Cu']-values['Ccp']-5*values['Bn']
    require(abs(values['nonpair_solid_Cu']-phase(last,'Cu_element'))<1e-8,case)
    require(abs(values['final_solid_S']-(2*values['Py']+2*values['Ccp']+4*values['Bn']))<1e-8,case)
    return values


def bounds(row):
    case = row['case']
    z = (row['M_Bn']+5*row['M_Ccp'])/(row['M_Bn']+row['M_Ccp'])
    sulfur_per_cu = .5*(1+3/z)
    keep = row['initial_solid_Cu']+row['initial_aq_Cu']-row['final_aq_Cu']-max(0.,row['nonpair_solid_Cu'])
    keep -= row['Cu_morph_loss']+row['Cu_absolute_error']
    available = (row['outer_Hem_release_Fe']+row['outer_nonHem_initial_Fe']+row['outer_Fe_gross_arrivals']+
                 row['outer_Fe_error']+row['subsurface_final_Cu'])
    incoming = row['Cu_net_in']
    sulfur = row['S_net_in']
    S0 = row['initial_aq_S']+row['initial_solid_S']+row['S_morph_gain']+row['S_absolute_error']
    require(incoming>0 and sulfur>0 and available>0 and 1<z<5,case)
    cap = min(1.,(z*available-keep)/incoming)
    require(cap>=0,(case,'no admissible common scaling even with zero entry'))
    return dict(z=z,s=sulfur_per_cu,F=available,keep=keep,S0=S0,U=incoming,V=sulfur,cap=cap)


def evaluate(row, alpha, tag):
    z,s,F,keep,S0,U,V,cap = bounds(row).values()
    C = max(0.,keep+alpha*U)
    beta = 1. if tag=='Fe_only' else alpha
    S = S0+beta*V
    pair_S = s*C
    py = row['Py']
    extra_Fe = max(0.,C/z-F)
    need_beta = max(0.,(pair_S+2*py-S0)/V)
    return dict(case=row['case'],scenario=tag,z_equal=z,minimum_S_per_Cu=s,Fe_cap_umol=F,
                alpha_cap=cap,alpha=alpha,beta=beta,C_lower_umol=C,Fe_pair_min_umol=C/z,
                additional_Fe_min_umol=extra_Fe,S_cap_umol=S,pair_S_min_umol=pair_S,
                Py_reference_umol=py,Py_cap_umol=(S-pair_S)/2 if S>=pair_S else None,
                Py_cap_pct=100*(S-pair_S)/(2*py) if S>=pair_S else None,
                beta_min_to_keep_Py=need_beta,additional_S_min_to_keep_Py_umol=max(0.,pair_S+2*py-S),
                nonselective_margin_slope_umol=V-s*U)


def predictions(rows):
    # Both groups face the same relative throughput in the common-throughput envelope.
    lookup = {r['case']:r for r in rows}
    require(len(lookup)==len(rows), 'duplicate case')
    for r in rows:
        b = bounds(r)
        yield evaluate(r,1.,'Fe_only')
        grid = r['case'][:3]
        if grid+'A' not in lookup or grid+'B' not in lookup:
            continue
        other = lookup[grid+('B' if r['case'][-1]=='A' else 'A')]
        limit = min(b['cap'],bounds(other)['cap'])
        # Py slack is piecewise linear in alpha, with at most one kink.
        extrema = [0.,limit,max(0.,min(limit,-b['keep']/b['U']))]
        best = max(extrema, key=lambda t: b['S0']+t*b['V']-b['s']*max(0.,b['keep']+t*b['U']))
        yield evaluate(r,limit,'common_limit')
        if best!=limit:
            yield evaluate(r,best,'max_Py')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cases',nargs='*')
    parser.add_argument('--runs',type=Path,default=Path('runs'))
    parser.add_argument('--input',type=Path,help='recompute bounds from released aggregate budgets')
    parser.add_argument('--out',type=Path,default=Path('supply'))
    args = parser.parse_args()
    if args.input:
        require(not args.cases,'supply either inputs or case names')
        with args.input.open('r',encoding='utf8',newline='') as f:
            rows = [{k:(v if k=='case' else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
    else:
        rows = [extract_budget(args.runs,case) for case in args.cases or PRIMARY]
    results = list(predictions(rows))
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/'supply_input.csv',rows)
    write(args.out/'bounds.csv',results)
    for x in results:
        print(x['case'],x['scenario'],x['alpha'],x['additional_Fe_min_umol'],x['Py_cap_pct'],x['beta_min_to_keep_Py'])


if __name__=='__main__':
    main()
