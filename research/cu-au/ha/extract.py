"""Rebuild H-A mass ratios, reaction extent, transport and sensitivity from native tables."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from experiment import PRIMARY, PROTOCOL, TIME, config, digest, require

csv.field_size_limit(16 * 1024**2)


def read(path):
    return json.loads(path.read_bytes())


def write(path, rows):
    if rows:
        with path.open('x', encoding='utf8', newline='') as dest:
            stream = csv.DictWriter(dest, fieldnames=list(rows[0]))
            stream.writeheader()
            stream.writerows(rows)


def extract(root, case):
    ix = int(case[1:3])
    g = case[-1]
    run = root / case[:3] / g
    out = run / 'out' / g
    trial = read(run / 'trial.json')
    meta = read(run / 'output_commit.json')['tables']
    require(trial['template_sha256'] == digest(config(case)), 'config')
    for key in ('runtime', 'resources', 'sources'):
        require(trial[key] == PROTOCOL[key], key)
    require(trial['series'] == g and int(trial['shells']) == ix, case)
    require(not trial['pilot_bulk_chc']['enabled'], 'bath precipitation')
    require(read(run / 'performance.json')['controls'], 'native controls')
    for row in (out / 'SHA256SUMS').read_text('utf8').splitlines():
        path = (out / row[66:]).resolve()
        require(path.is_relative_to(out.resolve()) and digest(path.read_bytes()) == row[:64], 'native output')
    def table(name):
        p = out / (name + '.csv')
        data = meta[p.name]
        require(digest(p.read_bytes()) == data['sha256'], name)
        with p.open('r', encoding='utf8', newline='') as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == data['rows'], name + ' rows')
        return rows
    steps = table('step_log')
    cons = table('step_conservation_v6')
    require(len(cons) == 12 * len(steps) and all(x['passed'] == 'True' and x['vessel_passed'] == 'True' for x in cons), 'step conservation')
    require(all(x['checkpoint_rollback_equal'] == 'True' for x in table('rejections')), 'rollback')
    require(all(all(x[k] == 'True' for k in ('step_closure_passed','morph_closure_passed','release_closure_passed','h_o_passed')) for x in steps), 'closure')
    p = sorted(table('particle_trajectory'), key=lambda x: (int(x['step_index']), int(x['shell_index'])))
    b = table('bulk_trajectory')
    require(len(p) == len(b)*ix == (len(steps)+1)*ix and float(b[-1]['time_s']) == trial['hours']*3600, 'trajectory shape')
    require(all(float(x[k]) == 0 for x in b for k in x if k.startswith(('solid_', 'phase_')) and k.endswith('_mol')), 'bath solids')
    require(all(float(x[k]) == 0 for x in p for k in ('phase_Chalcocite_alpha_mol', 'phase_Magnetite_mol')), 'forbidden shell solids')
    pop = float(p[0]['population_count'])
    faces = PROTOCOL['faces_um'][case[:3]]
    for j, x in enumerate(p[:ix]):
        require(abs(float(x['faces_um_high']) - faces[j+1]) < 1e-10, 'mesh')
    rate = read(out / 'rate_control_log.json')[0]['shells']
    for j, shell in enumerate(rate):
        target = 4*math.pi*(50e-6)**2*1.875*(faces[j+1]**3-faces[j]**3)/(50.**3)
        require(abs(shell['area_proxy_m2']/target-1) < 1e-12, 'initial area')
    f = {(int(x['step_index']), x['channel']):float(x['inward_mol_population_interval'])
         for x in table('face_fluxes') if int(x['face_index']) == ix and x['channel'] in ('Cu','S','Au')}
    r = {(int(x['step_index']),int(x['region_index'])):float(x['baseline_mol'])
         for x in table('step_conservation_regions_v6') if x['element'] == 'Cu'}
    v = {int(x['step_index']):float(x['bulk_volume_m3_before']) for x in table('morph_ledger') if int(x['shell_index']) == ix-1}
    transport = []
    for j, step in enumerate(steps, 1):
        old, new = p[ix*j-1], p[ix*(j+1)-1]
        lo, hi = float(old['faces_um_low'])*1e-6, float(old['faces_um_high'])*1e-6
        pore = 4*math.pi/3*(hi**3-lo**3)*float(old['kernel_porosity_effective'])
        gap = hi - .75*(hi**4-lo**4)/(hi**3-lo**3)
        G = 4*math.pi*hi**2 / (gap/5e-14+1/1.8709303412809725e-8)
        gradient = r[j,0]/v[j] - (r[j,ix]-float(new['solid_Cu_mol']))/pore
        den = pop*float(step['dt_s'])*gradient
        require(den != 0, 'undetermined G')
        baseline = pop * sum(r[j,i+1]-float(p[ix*(j-1)+i]['total_Cu_mol']) for i in range(ix))
        transport.append(dict(case=case,step=j,h=float(step['time_s'])/3600,
                              G_m3_s=G,G_face_m3_s=f[j,'Cu']/den,G_balance_m3_s=baseline/den))
    points = []
    Hem0 = sum(float(x['phase_Hematite_mol']) for x in p[:ix])
    for j, bulk in enumerate(b):
        hour = float(bulk['time_s']) / 3600
        if hour not in (0.,.5,1.,4.,24.):
            continue
        region = p[ix*j:ix*(j+1)]
        def total(phase, unit='mol', shell=False):
            return pop*sum(float(x['phase_'+phase+'_'+unit]) for x in (region[-1:] if shell else region))
        ccp, bn = 'Chalcopyrite_alpha', 'Bornite_alpha'
        mass_ccp, mass_bn = total(ccp, 'mass_g'),total(bn, 'mass_g')
        Cu = total(ccp) + 5*total(bn)
        Au = total('Au_element')
        points.append(dict(case=case,h=hour,step=j,R=mass_bn/mass_ccp if mass_ccp>0 else None,
                           Ccp=1e6*total(ccp),Bn=1e6*total(bn),Py=1e6*total('Pyrite'),
                           X_Hem_pct_vessel=100*(1-total('Hematite')/(pop*Hem0)),
                           Cu_face_in_umol=1e6*sum(f[i,'Cu'] for i in range(1,j+1)),
                           S_face_in_umol=1e6*sum(f[i,'S'] for i in range(1,j+1)),
                           Au_nmol=1e9*Au,outer_Au_nmol=1e9*total('Au_element',shell=True),
                           outer_pairCu_share_pct=100*(total(ccp,shell=True)+5*total(bn,shell=True))/Cu if Cu else None,
                           first_hour_dt_s=' '.join(x['dt_s'] for x in steps if float(x['time_s'])<=3600)))
    require(points[-1]['h'] == trial['hours'] and any(x['h']==4 for x in points), 'endpoint')
    return points,transport


def compare(points, transport):
    final = {x['case']:x for x in points if x['h']==24}
    for label, a, b in [('initial','H04A','H08A'),('initial','H08A','H16A'),('aligned','C04A','C08A'),
                        ('aligned','C08A','H16A'),('aligned','H04B','H08B'),('aligned','H08B','H16B'),
                        ('cold','H04A','C04A'),('cold','H08A','C08A'),
                        ('time','H08A','T08A'),('time','H08B','T08B')]:
        if a not in final or b not in final:
            continue
        x,y = final[a],final[b]
        delta = {k:100*(y[k]/x[k]-1) if x[k] and y[k] is not None else math.nan for k in ('R','Ccp','Bn')}
        ranges = []
        for k in ('G_m3_s','G_face_m3_s','G_balance_m3_s'):
            G = [row[k] for row in transport if row['case'] in (a,b)]
            ranges.append(100*(max(G)/min(G)-1) if all(t>0 and math.isfinite(t) for t in G) else math.nan)
        dX = y['X_Hem_pct_vessel']-x['X_Hem_pct_vessel']
        ok = (abs(delta['R'])<=15 and abs(delta['Ccp'])<=10 and abs(delta['Bn'])<=10 and
              abs(dX)<=1 and all(z<1 for z in ranges))
        yield dict(test=label,coarse=a,fine=b,delta_R_pct=delta['R'],delta_Ccp_pct=delta['Ccp'],
                   delta_Bn_pct=delta['Bn'],delta_X_Hem_pp=dX,range_G_model_pct=ranges[0],
                   range_G_face_pct=ranges[1],range_G_balance_pct=ranges[2],numeric_ok=ok,
                   first_hour_synchronized=x['first_hour_dt_s']==y['first_hour_dt_s'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='*')
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--out',type=Path,default=Path('summary'))
    args=p.parse_args()
    cases=args.cases or PRIMARY
    require(len(set(cases))==len(cases),'duplicate input')
    points,transport=[],[]
    for case in cases:
        q,t=extract(args.runs,case)
        points.extend(q)
        transport.extend(t)
        print(case,q[-1])
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/'endpoints.csv',points)
    write(args.out/'conductance.csv',transport)
    write(args.out/'comparisons.csv',list(compare(points,transport)))


if __name__ == '__main__':
    main()
