"""Rebuild H-A1 endpoints and check numerical contrasts from aggregate tables. Standard library only."""
from pathlib import Path
import argparse
import csv
import math

def rows(path):
    with path.open('r',encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))

def export(path, records):
    with path.open('x',encoding='utf8',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def require(ok,key):
    if not ok:
        raise ValueError(key)

def check(x,y,tag):
    if not math.isclose(float(x),float(y),abs_tol=1e-9,rel_tol=1e-10):
        raise ValueError((tag,x,y))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('reduced'))
    parser.add_argument('--supply',type=Path,help='folder containing supply_input.csv (defaults to --data)')
    parser.add_argument('--out',type=Path,default=Path('checked'))
    args=parser.parse_args()
    data=args.data
    budgets=rows((args.supply or data)/'supply_input.csv')
    endpoints={x['case']:x for x in rows(data/'endpoints.csv') if float(x['h'])==24}
    stocks={(x['case'],x['zone']):x for x in rows(data/'inventory.csv') if float(x['start_h'])==0 and float(x['end_h'])==24}
    transport=rows(data/'conductance.csv')
    checks=rows(data/'comparisons.csv')
    final={}
    expected={'H04A','H08A','H16A','H04B','H08B','H16B','C04A','C08A','T08A','T08B'}
    require(set(endpoints)==expected and len(budgets)==len(expected),'24 h cases')
    for raw in budgets:
        case=raw['case']
        row={k:float(v) for k,v in raw.items() if k!='case'}
        point=endpoints[case]
        allrow=stocks[case,'all']
        outer=stocks[case,'surface']
        c,b,y=row['Ccp'],row['Bn'],row['Py']
        # No other Fe solids besides hematite, the two Cu-Fe sulfides and pyrite.
        fe0=row['initial_solid_Fe']
        loss=fe0-(row['final_solid_Fe']-c-b-y)
        check(loss,allrow['hem_Fe_release_umol'],case)
        check(c+b,allrow['pair_Fe_end_umol'],case)
        check(c+5*b,allrow['pair_Cu_end_umol'],case)
        check(2*c+4*b+2*y,row['final_solid_S'],case)
        ratio=b*row['M_Bn']/(c*row['M_Ccp'])
        bound=max(0.,float(outer['pair_Fe_end_umol'])-sum(float(outer[k]) for k in (
            'pair_Fe_start_umol','aq_Fe_start_umol','py_Fe_start_umol','gross_Fe_arrivals_umol','absolute_error_allowance_umol')))
        check(bound,outer['minimum_local_Hem_Fe_umol'],case)
        reconstructed=dict(case=case,R=ratio,Ccp=c,Bn=b,Py=y,X_Hem_pct_vessel=100*loss/fe0,
            Au_nmol=float(allrow['prior_Au_nmol'])+float(allrow['net_Au_nmol']),
            outer_Au_nmol=float(outer['prior_Au_nmol'])+float(outer['net_Au_nmol']),
            outer_pairCu_share_pct=100*float(outer['pair_Cu_end_umol'])/(c+5*b))
        for name,value in reconstructed.items():
            if name!='case':
                check(value,point[name],(case,name))
        reconstructed['minimum_outer_Hem_Fe_pct']=100*bound/float(outer['pair_Fe_end_umol'])
        check(reconstructed['minimum_outer_Hem_Fe_pct'],outer['minimum_local_Hem_Fe_pct'],case)
        final[case]=reconstructed
    require(set(final)==expected,'aggregate case set')
    pairs=[('H04A','H08A'),('H08A','H16A'),('C04A','C08A'),('C08A','H16A'),('H04B','H08B'),
           ('H08B','H16B'),('H04A','C04A'),('H08A','C08A'),('H08A','T08A'),('H08B','T08B')]
    require([(r['coarse'],r['fine']) for r in checks]==pairs,'pair ordering')
    results=[]
    for ref in checks:
        u,v=ref['coarse'],ref['fine']
        p,q=final[u],final[v]
        diff={key:100*(q[key]/p[key]-1) for key in ('R','Ccp','Bn')}
        ranges=[]
        for key in ('G_m3_s','G_face_m3_s','G_balance_m3_s'):
            t=[float(x[key]) for x in transport if x['case'] in (u,v)]
            require(len(t)==int(endpoints[u]['step'])+int(endpoints[v]['step']) and min(t)>0,key)
            ranges.append(100*(max(t)/min(t)-1))
        dx=q['X_Hem_pct_vessel']-p['X_Hem_pct_vessel']
        passed=(abs(diff['R'])<=15 and abs(diff['Ccp'])<=10 and abs(diff['Bn'])<=10 and abs(dx)<=1 and max(ranges)<1)
        same=endpoints[u]['first_hour_dt_s']==endpoints[v]['first_hour_dt_s']
        result=dict(coarse=u,fine=v,delta_R_pct=diff['R'],delta_Ccp_pct=diff['Ccp'],delta_Bn_pct=diff['Bn'],
            delta_X_Hem_pp=dx,range_G_model_pct=ranges[0],range_G_face_pct=ranges[1],range_G_balance_pct=ranges[2])
        for key,value in result.items():
            if key not in ('coarse','fine'):
                check(value,ref[key],(u,v,key))
        require(str(passed)==ref['numeric_ok'] and str(same)==ref['first_hour_synchronized'],(u,v))
        result.update(numeric_ok=passed,first_hour_synchronized=same)
        results.append(result)
    args.out.mkdir(parents=True,exist_ok=False)
    export(args.out/'summary24.csv',list(final.values()))
    export(args.out/'comparisons.csv',results)
    print('24 h criteria',all(r['numeric_ok'] for r in results) and all(r['first_hour_synchronized'] for r in results[2:6]))

if __name__=='__main__':
    main()
