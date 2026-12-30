"""Analytical conditions at the fixed 24 h B budget. Coordinates are not extra native runs."""
import sys,csv,math
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'ha'))
from supply import bounds,evaluate
data=base/'tables/ha/supply'
row=next(r for r in csv.DictReader((data/'supply_input.csv').open()) if r['case']=='H08B')
r={k:float(v) if k!='case' else v for k,v in row.items()}
alpha=bounds(r)['cap']
def state(x):
    q=evaluate(r,x,'scaled')
    return [100*x,q['Fe_pair_min_umol'],q['Fe_cap_umol'],q['beta_min_to_keep_Py']*100,100*x]
vals=[state(x) for x in [0,alpha,1]]
if abs(vals[1][1]-vals[1][2])>1e-10 or not (0<alpha<1):raise RuntimeError(vals)
if bounds(r)['keep']<0 or vals[0][3]<=0:raise RuntimeError('piecewise break point missing')
with Path(sys.argv[1]).open('x',newline='',encoding='utf8') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['Cu_in_pct','Fe_required_umol','Fe_cap_umol','S_for_Py_pct','matched_S_pct'])
    w.writerows(vals)
print(vals)
