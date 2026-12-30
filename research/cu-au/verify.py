"""Verify distributed bytes and primary scientific bounds. No native runtime required."""
from pathlib import Path
import csv,hashlib,sys
root=Path(__file__).resolve().parent
def need(x,msg):
    if not x: raise ValueError(msg)
for f in [root/'SHA256SUMS',*(root.rglob('*/SHA256SUMS'))]:
    if not f.is_file():raise FileNotFoundError(f)
    for row in f.read_text(encoding='utf-8-sig').splitlines():
        h,p=row.split(None,1)
        p=f.parent/p
        need(p.resolve().is_relative_to(root),p)
        need(hashlib.sha256(p.read_bytes()).hexdigest()==h,p)
def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
g=read('diagnostics/gates.csv')
need(len(g)==10 and sum(int(r['rejected']) for r in g)==194 and all(r['hard_gates']==r['rollback_equal']=='True' for r in g),'step checks')
need(len(read('diagnostics/regional_flags.csv'))==87,'local flags')
need(all(r['numeric_ok']=='True' for r in read('reduced/comparisons.csv')),'refinement')
need(len(read('tables/ha/supply/bounds.csv'))>=10,'supply')
need(len(read('tables/au/threshold_transitions.csv'))==9,'episodes')
need(all(r['pair_passed']=='True' for r in read('tables/au/static_bath.csv')),'isolated cases')
g=[r for r in read('derived/gold.csv') if r['group']=='B' and r['start_h']=='216']
need(len(g)==1 and abs(float(g[0]['bath_min_nmol'])-24.26714)<1e-5,'Au supply')
for r in read('bath900/results900/paired_effects.csv'):
    if r['metric']=='R' and float(r['h'])==24:
        need(float(r['change_1800'])<0 and float(r['change_900'])<0 and r['magnitude_within_10pct']=='True','bath contrast')
print('Verified hashes, numerical gates, supply, phase and Au diagnostics.')
