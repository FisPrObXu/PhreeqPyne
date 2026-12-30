"""MPI execution of independent interior chemistry at the existing split boundary."""
import copy
import hashlib
import math
import sys
import importlib.metadata
from pathlib import Path
import numpy as np
from .linked import LinkedEquilibriumModel,ChemicalState,CHANNELS,CHANNEL_UNITS
from .native import available_kernel_path

MAJOR_SPECIES=('H+','OH-','Na+','Cl-','K+','HS-','H2S','SO4-2','Cu+','Cu+2','CuCl','CuCl2-','CuCl2','Fe+2','Fe+3','FeCl+','FeCl+2','FeOH+','FeOH+2')


def add_species_output(output):
    return output.replace(' -headings pH',' -headings '+' '.join('major_m_'+s for s in MAJOR_SPECIES)+' pH').replace('10 PUNCH ','10 PUNCH '+', '.join(f'MOL("{s}")' for s in MAJOR_SPECIES)+', ')


class MPILinkedModel(LinkedEquilibriumModel):
    def __init__(self,pool,*args,**kwargs):
        self.pool=pool
        super().__init__(pool.chemistry,*args,**kwargs)
    def _react_cells(self,reaction):
        tasks=[{'kind':'chemical','key':cell.domain,'state':copy.deepcopy(vars(cell)),
                'inert':not self.internal_reaction,'inactive':list(self.interior_inactive)} for cell in self.cells]
        return [ChemicalState(**state) for state in self.pool.map(tasks)]


def scientific_identity(root,job):
    import json
    root=Path(root);original=json.loads((root/job['config']['source']).read_text('utf-8-sig'))
    kernel=available_kernel_path()
    if kernel is None:raise RuntimeError('Shared native transport kernel unavailable')
    paths=[root/job['config']['source'],Path(original['runtime']['database_path']),Path(original['runtime']['dll_path']),kernel]
    paths += [root/'src/phreeqpyne/icdr'/name for name in ('linked.py','native.py','cfas_research.py','performance.py','mpi_runtime.py','mpi_pool.py','mpi_cfas.py','durable_checkpoint.py','checkpoint_io.py')]
    return {'format':'STRICT_CFAS_MPI_V1','job':job,'files':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
            'chemistry':'Canonical seed + DELETE + complete RAW + MODIFY + RUN_CELLS + DUMP; 1e-14,200 input KNOBS; original engine retries unchanged',
            'channels':list(CHANNELS),'units':CHANNEL_UNITS,'observed_major_species':list(MAJOR_SPECIES),
            'runtime':{'python':sys.version,'numpy':importlib.metadata.version('numpy'),'phreeqpy':importlib.metadata.version('phreeqpy')}}


def next_dt(model):
    cfg=model.config;dt=min(cfg['dt_s'],cfg['end_time_s']-model.time_s)
    if 'time_growth_fraction' in cfg:dt=min(dt,cfg['time_growth_fraction']*(model.time_s+cfg['time_offset_s']))
    return dt


def mobile_bookkeeping(model):
    """Free solvent water (kg) and signed transported charge (eq), including export."""
    states=[(model.bulk,model.bulk_capacity),(model.surface,model.surface_capacity),*zip(model.cells,model.capacity)]
    return {'free_water_kg':sum(state.amounts[-1]*capacity for state,capacity in states)+model.export[-1],
            'transported_charge_eq':sum((state.amounts[-3]-state.amounts[-2])*capacity for state,capacity in states)+model.export[-3]-model.export[-2]}


def initial_record(model):
    initial_mobile=mobile_bookkeeping(model)
    return {'accepted_steps':0,'initial_mobile_bookkeeping':initial_mobile,'cumulative_outer':[0.]*len(CHANNELS),'cumulative_inner':[0.]*len(CHANNELS),
            'positive_inner':[0.]*len(CHANNELS),'negative_inner':[0.]*len(CHANNELS),'max_relative_drift':0.,'trace':[],
            'snapshots':[],'initial_profiles':None,'elapsed_s':0.}


def advance(model,record):
    dt=next_dt(model)
    if not math.isfinite(dt) or dt<=0:raise ValueError('Invalid physical interval')
    report=model.step(dt);record['accepted_steps']+=1
    for name,key in (('cumulative_outer','bulk_to_surface_mol'),('cumulative_inner','surface_to_interior_mol')):
        record[name]=(np.asarray(record[name])+report[key]).tolist()
    flux=np.asarray(report['surface_to_interior_mol'])
    record['positive_inner']=(np.asarray(record['positive_inner'])+np.maximum(flux,0)).tolist()
    record['negative_inner']=(np.asarray(record['negative_inner'])+np.minimum(flux,0)).tolist()
    record['max_relative_drift']=max(record['max_relative_drift'],max(map(abs,report['relative_drift'].values())))
    row={'time_s':model.time_s,'dt_s':dt,'surface_pH':model.surface.diagnostics['pH'],'surface_pe':model.surface.diagnostics['pe']}
    for element in ('Cu','Fe','S','Au'):
        index=CHANNELS.index(element);row['surface_aqueous_'+element+'_mol']=model.surface_capacity*model.surface.amounts[index]
        row['cumulative_outer_'+element+'_mol']=record['cumulative_outer'][index];row['cumulative_inner_'+element+'_mol']=record['cumulative_inner'][index]
    record['trace'].append(row)
    return report


def frame(model,record,pool=None):
    payload={'global_physical_time_s':model.time_s,'accepted_steps':record['accepted_steps'],'model':model.checkpoint(),
        'record':copy.deepcopy(record),'element_ledger':{'initial_mol':dict(model.initial),'current_with_external_export_mol':model.inventory(),
            'initial_mobile_bookkeeping':record['initial_mobile_bookkeeping'],'current_mobile_bookkeeping':mobile_bookkeeping(model),
            'initial_charge_adjustment_cl_mol':model.initial_charge_adjustment_cl_mol,'external_export':model.export.tolist(),
            'cumulative_outer':record['cumulative_outer'],'cumulative_inner':record['cumulative_inner'],'channel_units':CHANNEL_UNITS},
        'time_controller':{'mode':'frozen_growth' if 'time_growth_fraction' in model.config else 'fixed',
            'next_dt_s':next_dt(model) if model.time_s<model.config['end_time_s']-1e-10 else 0.,
            'accepted_steps':record['accepted_steps'],'rejected_steps':0,'config':copy.deepcopy(model.config)},
        'mpi':{'pending_tasks':[],'ranks_at_save':pool.mpi.size if pool else 1,'schedule_at_save':pool.schedule if pool else 'serial',
            'last_completed_assignment':dict(pool.last_mapping) if pool else {},'historical_wall_s':dict(pool.history) if pool else {},
            'restart_rule':'Rebuild tasks from globally ordered chemical states; assignments are execution metadata, never physical state.'}}
    validate_frame(payload)
    return payload


def validate_frame(payload):
    cp=payload['model'];record=payload['record'];controller=payload['time_controller']
    if payload['global_physical_time_s']!=cp['time_s'] or payload['accepted_steps']!=record['accepted_steps'] or controller['accepted_steps']!=record['accepted_steps']:
        raise ValueError('Global clock/accepted index mismatch')
    if len(cp['cells'])!=controller['config']['n_shells'] or payload['mpi']['pending_tasks']!=[]:raise ValueError('Incomplete global state')
    for state in [cp['bulk'],cp['surface'],*cp['cells']]:
        if not state['raw'].strip() or len(state['amounts'])!=len(CHANNELS) or any(not math.isfinite(v) for v in state['amounts']):
            raise ValueError('Incomplete regional chemistry')
        if not all(k in state['diagnostics'] for k in ('pH','pe')):raise ValueError('Missing chemical diagnostics')
    if len(record['trace'])!=record['accepted_steps']:raise ValueError('Incomplete accepted trace')


def restore_frame(model,payload,pool=None):
    validate_frame(payload)
    if model.time_s!=0 or mobile_bookkeeping(model)!=payload['element_ledger']['initial_mobile_bookkeeping']:
        raise ValueError('Restore requires the identical freshly initialized water/charge baseline')
    model.restore_checkpoint(payload['model'])
    ledger=payload['element_ledger'];record=payload['record']
    if model.config!=payload['time_controller']['config']:raise ValueError('Restored numerical/physical configuration mismatch')
    if model.initial!=ledger['initial_mol'] or model.export.tolist()!=ledger['external_export']:raise ValueError('Restored external/initial ledger mismatch')
    if mobile_bookkeeping(model)!=ledger['current_mobile_bookkeeping'] or record['initial_mobile_bookkeeping']!=ledger['initial_mobile_bookkeeping']:
        raise ValueError('Restored free-water/signed-charge bookkeeping mismatch')
    if record['cumulative_outer']!=ledger['cumulative_outer'] or record['cumulative_inner']!=ledger['cumulative_inner'] or ledger['channel_units']!=CHANNEL_UNITS:
        raise ValueError('Restored flux ledger/unit mismatch')
    if model.inventory()!=payload['element_ledger']['current_with_external_export_mol']:raise ValueError('Restored element/mineral ledger mismatch')
    if model.initial_charge_adjustment_cl_mol!=payload['element_ledger']['initial_charge_adjustment_cl_mol']:raise ValueError('Initial charge adjustment mismatch')
    if (next_dt(model) if model.time_s<model.config['end_time_s']-1e-10 else 0.)!=payload['time_controller']['next_dt_s']:raise ValueError('Restored time controller mismatch')
    if pool:pool.history=dict(payload['mpi']['historical_wall_s'])
    return copy.deepcopy(payload['record'])
