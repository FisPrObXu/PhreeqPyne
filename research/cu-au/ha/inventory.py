"""Local Fe source bound and stoichiometric sensitivity of Bn/Ccp.
Uses accepted-state inventories and gross inward Fe allowances, per vessel.
"""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from experiment import PRIMARY, PROTOCOL, config, digest, require
from extract import read, write


def positive(x):
    return max(x, 0.0)


def readcase(root, case):
    n = int(case[1:3])
    d = root / case[:3] / case[-1]
    out = d / 'out' / case[-1]
    trial = read(d/'trial.json')
    require(trial['template_sha256'] == digest(config(case)) and trial['series'] == case[-1], case)
    require(all(trial[k] == PROTOCOL[k] for k in ('runtime','resources','sources')), case)
    require(read(d/'performance.json')['controls'], case)
    meta = read(d/'output_commit.json')['tables']
    def table(name):
        p = out / (name + '.csv')
        require(digest(p.read_bytes()) == meta[p.name]['sha256'], name)
        with p.open('r',encoding='utf8',newline='') as f:
            yield from csv.DictReader(f)
    particle = {(int(x['step_index']),int(x['shell_index'])):x for x in table('particle_trajectory')}
    pop = float(particle[0,0]['population_count'])
    umol = pop*1e6
    times = {float(x['time_s'])/3600:int(x['step_index']) for x in table('bulk_trajectory')}
    require(0 in times and 1 in times and 4 in times and max(times)==trial['hours'],case)
    reg = {(int(x['step_index']),int(x['shell_index'])):x for x in table('step_conservation_regions_v6')
           if x['element']=='Fe' and int(x['region_index'])>0}
    morph = {(int(x['step_index']),int(x['shell_index'])):x for x in table('morph_ledger')}
    state = {}
    balance = {}
    for step in range(max(times.values())+1):
        inward = 0.0
        for i in range(n):
            x = particle[step,i]
            def amount(k):
                return float(x[k])*umol
            ccp = amount('phase_Chalcopyrite_alpha_mol')
            bn = amount('phase_Bornite_alpha_mol')
            state[step,i]=dict(hem=2*amount('phase_Hematite_mol'),py=amount('phase_Pyrite_mol'),
                               aq=amount('aq_Fe_mol'),pair=ccp+bn,cu=ccp+5*bn,ccp=ccp,bn=bn,
                               au=1e3*amount('phase_Au_element_mol'),total=amount('total_Fe_mol'))
            z=state[step,i]
            require(abs(z['total']-sum(z[k] for k in ('hem','py','aq','pair')))<1e-8,case)
            if step==0:
                continue
            old=state[step-1,i]
            row=reg[step,i]
            outward=inward
            inward+=float(row['baseline_mol'])*umol-old['total']
            transfer=float(morph[step,i]['transfer_Fe_mol_per_particle'])*umol
            residual=float(row['residual_mol'])*umol
            error=sum(z[k]-old[k] for k in ('hem','py','aq','pair'))-inward+outward+transfer-residual
            require(abs(error)<1e-8,(case,step,i))
            # Every inward term counts as a potential new source, including re-entry.
            balance[step,i]=dict(inward=positive(inward)+positive(-outward)+positive(-transfer),
                                 allowance=abs(residual)+abs(error),
                                 py_loss=positive(old['py']-z['py']),
                                 pair_growth=positive(z['pair']-old['pair']))
    rows=[]
    for start,end in [(0,4)]+([(4,24),(0,24)] if trial['hours']==24 else []):
        a,b=times[start],times[end]
        for zone,shells in [('surface',[n-1]),('all',list(range(n)))]:
            def stock(k,step):
                return sum(state[step,i][k] for i in shells)
            def flow(k):
                return sum(balance[step,i][k] for i in shells for step in range(a+1,b+1))
            def bound(i):
                imports=sum(balance[step,i]['inward']+balance[step,i]['allowance'] for step in range(a+1,b+1))
                return positive(state[b,i]['pair']-sum(state[a,i][k] for k in ('pair','py','aq'))-imports)
            local=sum(bound(i) for i in shells)
            pair=stock('pair',b)
            cu=stock('cu',b)
            ratio=cu/pair if pair>0 else None
            sensitivity=4*ratio/((ratio-1)*(5-ratio)) if ratio is not None and 1<ratio<5 else None
            require(all(bound(i)<=state[a,i]['hem']+1e-8 for i in shells),case)
            rows.append(dict(case=case,zone=zone,start_h=start,end_h=end,hem_Fe_release_umol=stock('hem',a)-stock('hem',b),
                pair_Fe_start_umol=stock('pair',a),pair_Fe_end_umol=pair,pair_Cu_end_umol=cu,py_Fe_end_umol=stock('py',b),
                aq_Fe_start_umol=stock('aq',a),py_Fe_start_umol=stock('py',a),prior_Au_nmol=stock('au',a),
                net_Au_nmol=stock('au',b)-stock('au',a),gross_Fe_arrivals_umol=flow('inward'),
                absolute_error_allowance_umol=flow('allowance'),py_loss_sum_umol=flow('py_loss'),
                pair_growth_sum_umol=flow('pair_growth'),minimum_local_Hem_Fe_umol=local,
                minimum_local_Hem_Fe_pct=100*local/pair if pair else None,pair_Cu_Fe_molar=ratio,
                log_R_sensitivity=sensitivity))
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='*')
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--file',type=Path,default=Path('inventory.csv'))
    args=p.parse_args()
    cases=args.cases or PRIMARY
    require(len(cases)==len(set(cases)), 'duplicate case')
    rows=[row for case in cases for row in readcase(args.runs,case)]
    write(args.file,rows)
    for x in rows:
        if x['zone']=='surface' and x['start_h']==0 and x['end_h']==24:
            print(x['case'],x['minimum_local_Hem_Fe_pct'],x['pair_Cu_Fe_molar'],x['log_R_sensitivity'])


if __name__=='__main__':
    main()
