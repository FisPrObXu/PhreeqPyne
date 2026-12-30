"""Current CFAS scientific figures from computed CSV; vector and raster exports."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .linked import STOICH


def make_mechanism_figures(outdir, *, include_numerical=True):
    """Mechanism-first comparisons; direct frozen-stock zeros are not evidence."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .cfas_mechanisms import reaction_band_diagnostics,write_boundary_samples,thermal_profile_sensitivity
    write_boundary_samples(outdir)
    thermal_profile_sensitivity(outdir)
    plt.rcParams.update({'font.size':9,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42})
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#666666']
    def save(fig,folder,name):
        for ext in ('png','pdf','svg'):
            path=folder/f'{name}.{ext}';fig.savefig(path,dpi=300)
            if ext=='svg':path.write_text('\n'.join(s.rstrip() for s in path.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
        plt.close(fig)
    def style(ax,x,y):ax.set(xlabel=x,ylabel=y);ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    m=pd.read_csv(outdir/'mechanism_metrics.csv').set_index('experiment')
    trace=pd.read_csv(outdir/'mechanism_trace.csv');last=trace.sort_values('time_s').groupby('experiment').tail(1).set_index('experiment')
    names=['m_full','m_surface_no_cu_sulfides','m_surface_no_sulfides','m_surface_no_sulfides_or_magnetite',
        'm_surface_no_sulfides_or_iron_oxides','m_surface_only_gold','m_surface_no_gold','m_inert_surface']
    labels=['full','Cu sulfides off','all sulfides off','sulfides + magnetite off',
        'sulfides + Fe oxides off','only gold active','gold off','all solids off']
    fig,axes=plt.subplots(2,3,figsize=(15,8.5),layout='constrained')
    for ax,e in zip(axes[0,:2],('Cu','Fe')):
        ax.bar(np.arange(len(names)),[last.loc[n,f'cumulative_surface_to_interior_{e}_mol'] for n in names],color=colors[0]);ax.axhline(0,color='gray',lw=.7)
        ax.set(xticks=np.arange(len(names)),xticklabels=labels);ax.tick_params(axis='x',rotation=50,labelsize=7)
        ax.set_yscale('symlog',linthresh=1e-14);style(ax,'Surface access intervention',f'Net {e} entering interior (mol)')
    fe_names=names[:6];fe_bottom=np.zeros(len(fe_names));ax=axes[0,2]
    for phase,color in zip(('Chalcopyrite(alpha)','Pyrite','Bornite(alpha)','Magnetite','Hematite'),colors):
        value=np.array([m.loc[n,f'interior_{phase}_mol']*STOICH[phase]['Fe'] for n in fe_names])
        ax.bar(np.arange(len(fe_names)),value,bottom=fe_bottom,label=phase.replace('(alpha)',''),color=color);fe_bottom+=value
    ax.set(xticks=np.arange(len(fe_names)),xticklabels=labels[:6]);ax.tick_params(axis='x',rotation=50,labelsize=7)
    style(ax,'Surface access intervention','Internal solid Fe allocation (mol Fe)')
    ax.legend(ncol=3,fontsize=6,loc='lower center',bbox_to_anchor=(.5,1.01))
    ax=axes[1,0];ax.bar(np.arange(len(names)),[m.loc[n,'interior_Au_solid_mol'] for n in names],color=colors[2])
    ax.set(xticks=np.arange(len(names)),xticklabels=labels);ax.tick_params(axis='x',rotation=50,labelsize=7)
    ax.set_yscale('symlog',linthresh=1e-16);style(ax,'Surface access intervention','Internal native Au (mol)')
    feedback=pd.read_csv(outdir/'mechanism_feedback_trace.csv')
    for ax,column,label in [(axes[1,1],'delta_next_surface_input_mol','Next surface Cu input difference (mol)'),(axes[1,2],'delta_next_surface_pH','Next surface pH difference')]:
        for name,color in [('m_interior_no_hematite',colors[0]),('m_no_feedback_interior_no_hematite',colors[1])]:
            d=feedback[(feedback.experiment==name)&(feedback.element=='Cu')]
            ax.plot(d.next_interval_end_time_s,d[column],label='interior hematite off' if name.startswith('m_interior') else 'same intervention; feedback cut',color=color)
        ax.axhline(0,color='gray',lw=.7);style(ax,'Interval end time (s)',label);ax.legend()
    fig.suptitle('Selective surface access changes Cu/Fe transport and internal Fe allocation; gold responds to nucleation access\nMatched12 cells,20 s,dt=1/32 s; screening, not converged zoning. All plotted internal solids remain reactive; frozen-stock zeros are excluded.')
    save(fig,outdir,'selective_causality')

    sp=pd.read_csv(outdir/'mechanism_speciation.csv')
    fig,layout_axes=plt.subplots(2 if include_numerical else 1,3,squeeze=False,
        figsize=(13,8.5 if include_numerical else 4.8),layout='constrained');axes=layout_axes[0]
    gold_names=['m_full','m_bulk_gold','m_bulk_minerals','m_surface_no_gold','m_surface_only_gold']
    gold_labels=['bulk solids off','bulk Au on','bulk minerals on','surface Au off','only surface Au']
    x=np.arange(len(gold_names))
    for j,(domain,color) in enumerate(zip(('bulk','surface','interior'),colors)):
        axes[0].bar(x+(j-1)*.24,[m.loc[n,f'{domain}_Au(element)_mol'] for n in gold_names],width=.24,label=domain,color=color)
    axes[0].set(xticks=x,xticklabels=gold_labels);axes[0].tick_params(axis='x',rotation=35,labelsize=7)
    axes[0].set_yscale('symlog',linthresh=1e-16);style(axes[0],'Accessible solid configuration','Native Au inventory (mol)');axes[0].legend()
    selected=['m_full','m_bulk_gold','m_surface_no_gold']
    for j,(name,label) in enumerate(zip(selected,['full','bulk Au on','surface Au off'])):
        row=sp[(sp.experiment==name)&(sp.domain=='surface')].iloc[0]
        groups=[sum(row['m_'+s] for s in group) for group in [('Au(HS)2-','AuHS'),('AuCl','AuCl2-','AuCl3-2','AuCl4-'),('AuOH','Au(OH)2-')]]
        axes[1].bar(np.arange(3)+(j-1)*.24,groups,width=.24,label=label,color=colors[j])
    axes[1].set(xticks=np.arange(3),xticklabels=['Au–HS','Au–Cl','Au–OH']);axes[1].set_yscale('symlog',linthresh=1e-18)
    style(axes[1],'Surface aqueous complex family','Sum of species molality (mol/kgw)');axes[1].legend()
    for j,(domain,color) in enumerate(zip(('bulk','surface'),colors)):
        si=[sp[(sp.experiment==n)&(sp.domain==domain)]['SI_Au(element)'].iloc[0] for n in gold_names]
        axes[2].bar(x+(j-.5)*.32,si,width=.32,label=domain,color=color)
    axes[2].set(xticks=x,xticklabels=gold_labels);axes[2].tick_params(axis='x',rotation=35,labelsize=7)
    axes[2].axhline(0,color='gray',lw=.7);style(axes[2],'Accessible solid configuration','Native Au saturation index');axes[2].legend()
    selected_note=''
    if include_numerical:
        observed=pd.read_csv(outdir/'numerical_speciation.csv');q=observed[observed.domain.str.startswith('cell_')].sort_values('inner_radius_m')
        radius=q.outer_radius_m.max();edges=(radius-np.r_[q.inner_radius_m.to_numpy(),q.outer_radius_m.iloc[-1]])*1e6
        for species,label in [(('Au(HS)2-','AuHS'),'Au–HS'),(('AuCl','AuCl2-','AuCl3-2','AuCl4-'),'Au–Cl')]:
            values=q[['m_'+s for s in species]].sum(axis=1)
            layout_axes[1,0].stairs(values.to_numpy()[::-1],edges[::-1],label=label,baseline=None)
        layout_axes[1,0].set_yscale('log');layout_axes[1,0].legend()
        style(layout_axes[1,0],'Depth from rim (µm)','Au complex molality (mol/kgw)')
        layout_axes[1,1].stairs((q.solid_Au_mol/q.capacity_kg).to_numpy()[::-1],edges[::-1],baseline=None)
        layout_axes[1,1].set_ylim(bottom=0);style(layout_axes[1,1],'Depth from rim (µm)','Native Au (mol/kg initial pore water)')
        si=q['SI_Au(element)'];layout_axes[1,2].stairs(si.to_numpy()[::-1],edges[::-1],baseline=None)
        span=max(1.,float(si.abs().max()));layout_axes[1,2].set_ylim(-1.05*span,1.05*span)
        layout_axes[1,2].axhline(0,color='gray',lw=.7);style(layout_axes[1,2],'Depth from rim (µm)','Native Au saturation index')
        selected_note=f'\nBottom: {q.experiment.iloc[0]}, {q.time_s.iloc[0]:g}s; unresolved numerical/thermodynamic limits apply; no independent complex flux.'
    fig.suptitle('Gold location depends on nucleation access and fluid chemistry; top: matched12-cell20s screening\nDisabled-phase zeros are imposed, not evidence; no sulfide-lattice gold is represented.'+selected_note)
    save(fig,outdir,'au_speciation')

    tm=pd.read_csv(outdir/'thermal_metrics.csv').set_index('experiment');params=pd.read_csv(outdir/'mechanism_thermal_parameters.csv')
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    sets=[('Thermoddem',None),('LLNL cycle','llnl_cycle'),('overlay diagnostic','llnl_cycle_high')]
    for ax,phase in zip(axes[0,1:],('Chalcopyrite(alpha)','Bornite(alpha)')):
        for j,mode in enumerate(('full','surface_no_cu_sulfides')):
            vals=[m.loc['m_'+mode,f'interior_{phase}_mol'] if model is None else tm.loc[f't_{model}_{mode}',f'interior_{phase}_mol'] for _,model in sets]
            bars=ax.bar(np.arange(3)+(j-.5)*.3,vals,width=.3,label='full' if mode=='full' else 'surface Cu sulfides off',color=colors[j],alpha=.8)
            bars[2].set_hatch('///');bars[2].set_alpha(.45);bars[2].set_edgecolor('gray')
        ax.set(xticks=np.arange(3),xticklabels=[s[0] for s in sets]);style(ax,'Thermodynamic model',f'Internal {phase} (mol)');ax.legend()
    scan=pd.read_csv(outdir/'mechanism_thermal_temperature.csv')
    for j,model in enumerate(('Thermoddem','LLNL','CGL_literature_branches')):
        q=scan[scan.model==model].sort_values('temperature_c')
        axes[0,0].plot(q.temperature_c,q.standard_reaction_gibbs_kj_mol,label=model.replace('_',' '),color=colors[j],ls=('-','--',':')[j])
    axes[0,0].axvline(240,color='gray',lw=.7);axes[0,0].legend()
    axes[0,0].set_title('Bornite = chalcopyrite +2 chalcocite',fontsize=9)
    style(axes[0,0],'Temperature (°C)','Standard reaction ΔG (kJ/mol reaction)')
    mp=pd.read_csv(outdir/'mechanism_profiles.csv');tp=pd.read_csv(outdir/'thermal_profiles.csv')
    for ax,phase,mode in [(axes[1,0],'Chalcopyrite(alpha)','surface_no_cu_sulfides'),
            (axes[1,1],'Bornite(alpha)','surface_no_cu_sulfides'),(axes[1,2],'Pyrite','full')]:
        for name,p,label,color in [('m_'+mode,mp,'Thermoddem',colors[0]),('t_llnl_cycle_'+mode,tp,'LLNL cycle',colors[1])]:
            q=p[p.experiment==name].sort_values('inner_radius_m');r=q.outer_radius_m.max();edges=(r-np.r_[q.inner_radius_m.to_numpy(),q.outer_radius_m.iloc[-1]])*1e6
            ax.stairs((q[f'phase_{phase}_mol']/q.capacity_kg).to_numpy()[::-1],edges[::-1],label=label,color=color,baseline=None)
        ax.set_title('Full' if mode=='full' else 'Surface Cu sulfides inaccessible')
        style(ax,'Depth from rim (µm)',phase.replace('(alpha)','')+' (mol/kg initial pore water)');ax.legend()
    fig.suptitle('Solid-data selection changes mineral zoning as well as stock; original aqueous chemistry unchanged\nMatched12-cell20s screening: alternatives have no individual convergence certificate.\nHigh-branch overlay may double-count transitions and is diagnostic only; no pressure/EOS or stable-polymorph validation.')
    save(fig,outdir,'thermal_minerals')

    if include_numerical:
        nr=pd.read_csv(outdir/'numerical_reliability.csv');npf=pd.read_csv(outdir/'numerical_profiles.csv');nm=pd.read_csv(outdir/'numerical_metrics.csv').set_index('experiment')
        fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
        comparison_labels={'full_adaptive_time':'full: time1%→0.5%',
            'inert_surface_adaptive_time':'surface inert: time1%→0.5%',
            'inert_surface_adaptive_time_extra':'surface inert: time0.5%→0.25%',
            'surface_no_cu_sulfides_adaptive_time':'surface Cu sulfides off: time1%→0.5%',
            'surface_no_cu_sulfides_time_extension':'Cu sulfides off:tol0.5%→0.125%',
            'surface_no_cu_sulfides_time_fine':'Cu sulfides off:tol0.125%→0.0625%',
            'inert_surface_time_0.0025_to_0.000625':'surface inert: time0.25%→0.0625%',
            'inert_surface_time_0.000625_to_0.0003125':'surface inert: time0.0625%→0.03125%',
            'surface_no_cu_sulfides_targeted_space_matched_time':'Cu sulfides off:34→54; same times',
            'surface_no_cu_sulfides_front_space_extension':'Cu sulfides off:54→87; same times',
            'surface_no_cu_sulfides_front_space_matched_time':'Cu sulfides off:87→131; same times',
            'full_targeted_space_matched_time':'full:34→54; same times',
            'full_targeted_time_54':'full:54; time halved',
            'full_targeted_joint':'full:34→54 + time halved',
            'full_targeted_time_54_extra':'full:54; next time halving',
            'full_targeted_fine_space_matched_time':'full:54→91; same fine times',
            'full_targeted_joint_extra':'full:54→91 + time halved'}
        comparison_labels['interior_hematite_adaptive_time']='interior hematite off: time1%→0.5%'
        comparison_labels['full_targeted_time_91_next']='full:91; next time halving'
        comparison_labels['full_targeted_joint_next']='full:54→91 + next time halving'
        comparison_labels['interior_hematite_targeted_space_matched_time']='interior hematite off:34→54; same times'
        comparison_labels['interior_hematite_rim_space_matched_time']='interior hematite off:54→93; rim refinement'
        comparison_labels['full_rim_space_matched_time']='full:54→93; rim refinement'
        comparison_labels['interior_hematite_error_marked_space_matched_time']='interior hematite off:93→159; marked cells'
        comparison_labels['full_error_marked_space_matched_time']='full:93→159; marked cells'
        comparison_labels['full_copper_control_mesh_space_matched_time']='full:87→131; copper-control mesh'
        comparison_labels.update(interior_hematite_time_extension='interior hematite off: time0.5%→0.25%',
            interior_hematite_adaptive_time_fine='interior hematite off: time0.25%→0.125%',
            full_adaptive_time_fine='full: time0.25%→0.125%',
            inert_surface_local_space_replayed_halfsteps='surface inert:12→18; same halfsteps')
        for ax,key,norm,limit in [(axes[0,0],'Cu','unaveraged_union_L1',2),(axes[0,1],'Pyrite','phase_union_L1',5)]:
            q=nr[(nr.quantity==key)&(nr.norm==norm)];ax.barh(np.arange(len(q)),100*q.relative_difference,color=[colors[2] if p else colors[1] for p in q.passed]);ax.axvline(limit,color='black',ls='--',label=f'{limit}% criterion')
            ax.set(yticks=np.arange(len(q)),yticklabels=[comparison_labels.get(v,v) for v in q.comparison]);ax.tick_params(axis='y',labelsize=7);style(ax,'Unaveraged distribution difference (%)',key);ax.legend()
            if key=='Cu':
                ax.set_xscale('symlog',linthresh=1)
                ax.set_xticks([0,.5,1,2,5,10,20,50,100],labels=['0','.5','1','2','5','10','20','50','100'])
                ax.tick_params(axis='x',labelsize=7)
        for ax,key,y in [(axes[1,0],'total_Cu_mol','Total Cu'),(axes[1,1],'phase_Pyrite_mol','Pyrite')]:
            for name,q in npf[npf.experiment.str.startswith('n_full_local_')].groupby('experiment'):
                q=q.sort_values('inner_radius_m');r=q.outer_radius_m.max();edges=(r-np.r_[q.inner_radius_m.to_numpy(),q.outer_radius_m.iloc[-1]])*1e6
                ax.stairs((q[key]/q.capacity_kg).to_numpy()[::-1],edges[::-1],label=f'{len(q)} cells; g={nm.loc[name,"time_growth_fraction"]:g}',baseline=None)
            style(ax,'Depth from rim (µm)',y+' (mol/kg initial pore water)');ax.legend()
        fig.suptitle('Embedded time control and targeted local refinement; original acceptance thresholds retained\nMatched schedules separate grid/time checks; stock agreement does not certify fine zoning. Cu axis: symlog, linear below1%.\nBottom: primary full profiles. Earlier failed comparisons retained; frozen reference: validation_reliability.csv.')
        save(fig,outdir,'targeted_convergence')

        fig,axes=plt.subplots(2,3,figsize=(14,8.5),layout='constrained')
        local_names=['n_surface_no_cu_sulfides_local_54_g002','n_surface_no_cu_sulfides_front_87_g002','n_surface_no_cu_sulfides_front_131_g002']
        for ax,key,label in [(axes[0,0],'total_Cu_mol','Total Cu'),(axes[0,1],'phase_Chalcocite(alpha)_mol','Chalcocite')]:
            for name in local_names:
                q=npf[npf.experiment==name].sort_values('inner_radius_m');r=q.outer_radius_m.max();edges=(r-np.r_[q.inner_radius_m.to_numpy(),q.outer_radius_m.iloc[-1]])*1e6
                ax.stairs((q[key]/q.capacity_kg).to_numpy()[::-1],edges[::-1],label=f'{len(q)} cells',baseline=None)
            ax.set_xlim(0,40);style(ax,'Depth from rim (µm)',label+' (mol/kg initial pore water)');ax.legend()
            ax.set_title('Surface Cu sulfides inaccessible')
        ax=axes[0,2]
        for name in ('n_interior_no_hematite_local_34_g002','n_interior_no_hematite_local_54_g002','n_interior_no_hematite_rim_93_g002','n_interior_no_hematite_rim_159_g002'):
            q=npf[npf.experiment==name].sort_values('inner_radius_m')
            if q.empty:continue
            r=q.outer_radius_m.max();edges=(r-np.r_[q.inner_radius_m.to_numpy(),q.outer_radius_m.iloc[-1]])*1e6
            ax.stairs((q['phase_Chalcopyrite(alpha)_mol']/q.capacity_kg).to_numpy()[::-1],edges[::-1],label=f'{len(q)} cells',baseline=None)
        ax.set_xlim(0,20);ax.set_title('Interior hematite inaccessible');style(ax,'Depth from rim (µm)','Chalcopyrite (mol/kg initial pore water)');ax.legend()
        for ax,e in zip(axes[1,:2],('Cu','Au')):
            for name in ('n_inert_surface_r12_tol0.0003125','n_inert_surface_rim_18_replay'):
                q=npf[npf.experiment==name].sort_values('inner_radius_m')
                if q.empty:continue
                r=q.outer_radius_m.max();edges=(r-np.r_[q.inner_radius_m.to_numpy(),q.outer_radius_m.iloc[-1]])*1e6
                ax.stairs((q[f'total_{e}_mol']/q.capacity_kg).to_numpy()[::-1],edges[::-1],label=f'{len(q)} cells',baseline=None)
            ax.set_xlim(0,20);ax.set_title('Surface fully inert; accepted halfsteps replayed')
            style(ax,'Depth from rim (µm)',e+' (mol/kg initial pore water)');ax.legend()
        localized=pd.read_csv(outdir/'numerical_error_localization.csv');ax=axes[1,2]
        for offset,name,label in [(-.26,'interior_hematite_targeted_space_matched_time','34→54'),(0.,'interior_hematite_rim_space_matched_time','54→93'),(.26,'interior_hematite_error_marked_space_matched_time','93→159')]:
            q=localized[(localized.comparison==name)&(localized.quantity=='Chalcopyrite(alpha)')].set_index('region')
            if q.empty:continue
            q=q.loc[['core_half_radius','middle','outer_10_um']]
            ax.bar(np.arange(3)+offset,q.unaveraged_error_L1_mol,width=.26,label=label)
        ax.set(xticks=np.arange(3),xticklabels=['core≤100µm','100–190µm','outer10µm']);ax.legend()
        ax.set_title('Hematite-off chalcopyrite error location');style(ax,'Disjoint physical regions','Unaveraged L1 error (mol)')
        fig.suptitle('Intervention-specific local meshes,20 s: Cu-rich rim, minor chalcopyrite, fully inert surface\nActual FV step profiles; each grid pair uses identical physical time steps, with only selected parent cells subdivided.\nTime and grid checks remain separate; stock agreement does not certify zoning or joint convergence.')
        save(fig,outdir,'intervention_profiles')

        causal=pd.read_csv(outdir/'numerical_causality.csv');fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
        for ax,quantity,label in zip(axes[0],['cumulative_surface_to_interior_Cu_mol','interior_Chalcopyrite(alpha)_mol','interior_Bornite(alpha)_mol'],
                ['Net Cu entering interior difference (mol)','Internal chalcopyrite difference (mol)','Internal bornite difference (mol)']):
            q=causal[causal.quantity==quantity].set_index('resolution_axis').loc[['time_legacy','time','space_legacy','space']]
            ax.bar(np.arange(len(q)),q.fine_effect,yerr=q.observed_resolution_difference_envelope,capsize=5,color=colors[:len(q)])
            ax.axhline(0,color='gray',lw=.7);ax.set(xticks=np.arange(len(q)),xticklabels=['earlier time\n12 cells','fine time\n12 cells','grid\n34/54','grid\n87/131'])
            ax.tick_params(axis='x',labelsize=8);style(ax,'Matched refinement axis',label)
        reverse=pd.read_csv(outdir/'numerical_feedback_causality.csv').rename(columns={'observed_time_difference_envelope':'observed_resolution_difference_envelope'})
        if 'resolution_axis' not in reverse:reverse['resolution_axis']='time'
        for ax,quantity,label in zip(axes[1],['surface_pH','surface_Cu_aq_mol','surface_Au(element)_mol'],
                ['Surface chemical-pass pH difference','Accepted surface aqueous Cu difference (mol)','Surface native Au difference (% of full)']):
            q=reverse[reverse.quantity==quantity].set_index('resolution_axis');axes_present=[a for a in ('time_legacy','time','space','space_rim','space_error_marked') if a in q.index];q=q.loc[axes_present]
            factor=100/q.fine_full if quantity=='surface_Au(element)_mol' else np.ones(len(q))
            value=q.fine_effect*factor;error=q.observed_resolution_difference_envelope*factor
            ax.bar(np.arange(len(q)),value,yerr=error,capsize=5,color=[colors[(2+i)%len(colors)] for i in range(len(q))])
            labels=[('earlier time\n1%/0.5%' if a=='time_legacy' else 'fine time\n0.25%/0.125%') if a.startswith('time') else
                f'grid\n{int(nm.loc[q.loc[a,"coarse_full_case"],"n_shells"])}/{int(nm.loc[q.loc[a,"fine_full_case"],"n_shells"])}' for a in axes_present]
            ax.axhline(0,color='gray',lw=.7);ax.set(xticks=np.arange(len(q)),xticklabels=labels)
            ax.tick_params(axis='x',labelsize=8);style(ax,'Interior hematite off − full; refinement axis',label)
            ratios='; '.join(f'{a}: {q.loc[a,"signal_over_observed_envelope"]:.2g}' for a in axes_present)
            ax.set_title('|effect| / observed envelope\n'+ratios.replace('; space','\nspace'),fontsize=7)
            if quantity=='surface_Au(element)_mol':
                limit=max(1.,float(np.ceil(max(abs(value)+error))));ax.set_ylim(-limit,limit)
        phase_checks=[]
        current_comparisons=json.loads((outdir/'numerical_protocol.json').read_text())['current_acceptance_comparisons']
        for name in (n for n in current_comparisons if n.startswith('interior_hematite')):
            label='grid' if 'space' in name else 'time'
            rows=nr[(nr.comparison==name)&(nr.quantity=='Chalcopyrite(alpha)')&(nr.norm=='phase_union_L1')]
            if len(rows):
                row=rows.iloc[0];phase_checks.append(f'{label} {100*row.relative_difference:.2f}% ({"PASS" if row.passed else "FAIL"})')
        fig.suptitle('Two directions of coupling: surface Cu sulfides off → interior (top); interior hematite off → surface (bottom)\nWhiskers: sum of observed resolution changes; no confidence interval or continuum error bound.\nLower Au range is at least ±1%; endpoint evidence only, no joint/transient or geologic significance certificate.\nHematite-off chalcopyrite zoning: '+', '.join(phase_checks))
        save(fig,outdir,'causal_robustness')

        saved=json.loads((outdir/'numerical_restart.json').read_text());current_case=saved['experiment']
        cp=saved['checkpoint'];current=nm.loc[current_case]
        if cp['fixed_bulk'] or not cp['interior_feedback'] or cp['bulk_gold'] or cp['bulk_minerals']:
            raise ValueError('current full inventory reconstruction requires its closed, bulk-solid-free reference')
        tr=pd.read_csv(outdir/'numerical_trace.csv');tr=tr[tr.experiment==current_case].sort_values('time_s')
        p=npf[npf.experiment==current_case].sort_values('inner_radius_m')
        ledger=pd.read_csv(outdir/'numerical_sources.csv');ledger=ledger[ledger.experiment==current_case]
        joint_name=next(n for n in reversed(current_comparisons) if n.startswith('full_targeted_joint'))
        joint=nr[nr.comparison==joint_name]
        checks=[]
        for quantity,norm in [('Cu','unaveraged_union_L1'),('Pyrite','phase_union_L1')]:
            row=joint[(joint.quantity==quantity)&(joint.norm==norm)].iloc[0]
            checks.append(f'{quantity} {100*row.relative_difference:.2f}% ({"PASS" if row.passed else "FAIL"})')
        case_note=(f'{current_case},240°C,40atm conditional; model time, not experimental calibration\n'
            +'Joint final-profile check: '+', '.join(checks)+'; scientific quantitative release NOT PASSED.')
        fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
        for ax,domain in zip(axes[0,:2],('surface','interior')):
            for phase in ('Hematite','Pyrite','Chalcopyrite(alpha)','Bornite(alpha)','Magnetite'):
                ax.plot(tr.time_s,tr[f'{domain}_{phase}_mol'],label=phase.replace('(alpha)',''))
            ax.set_yscale('symlog',linthresh=1e-18);style(ax,'Model time (s)',domain.capitalize()+' mineral inventory (mol)');ax.legend()
        for e in ('Cu','Fe','S','Au'):axes[0,2].plot(tr.time_s,tr[f'surface_accepted_aqueous_{e}_mol'],label=e)
        axes[0,2].set_yscale('symlog',linthresh=1e-18);style(axes[0,2],'Model time (s)','Accepted surface aqueous inventory (mol)');axes[0,2].legend()
        for ax,key in zip(axes[1,:2],('pH','pe')):
            ax.plot(tr.time_s,tr[f'surface_post_equilibrium_{key}']);style(ax,'Model time (s)','Surface chemical-pass '+key)
        for domain in ('surface','interior'):axes[1,2].plot(tr.time_s,tr[f'{domain}_Au(element)_mol'],label=domain)
        axes[1,2].set_yscale('symlog',linthresh=1e-18);style(axes[1,2],'Model time (s)','Native Au inventory (mol)');axes[1,2].legend()
        fig.suptitle('Current full reaction path: surface filtering, internal mineral competition and Au capture\n'+case_note+'\nAll accepted points retained; chemical-pass pH/pe precede the final interior exchange.')
        save(fig,outdir,'mineral_evolution')

        fig,axes=plt.subplots(2,4,figsize=(15,7.8),layout='constrained')
        for col,e in enumerate(('Cu','Fe','S','Au')):
            inner_ledger=ledger[ledger.element==e]
            initial_inner=(inner_ledger.initial_aqueous_mol+inner_ledger.initial_solid_mol).sum()
            inner=initial_inner+tr[f'cumulative_surface_to_interior_{e}_mol']
            outer_exchange=tr[f'cumulative_bulk_to_surface_{e}_mol']
            bulk=current[f'bulk_{e}_aq_mol']+outer_exchange.iloc[-1]-outer_exchange
            surface=tr[f'surface_accepted_aqueous_{e}_mol'].copy()
            for phase,composition in STOICH.items():surface+=tr[f'surface_{phase}_mol'].fillna(0)*composition.get(e,0)
            if np.max(abs(bulk+surface+inner-current[f'initial_{e}_mol']))>1e-7*abs(current[f'initial_{e}_mol']):
                raise ValueError('time inventory reconstruction disagrees with the conserved accepted trace')
            np.testing.assert_allclose(inner.iloc[-1],p[f'total_{e}_mol'].sum(),rtol=1e-7,atol=1e-25)
            for value,label in [(bulk,'bulk'),(surface,'surface'),(inner,'interior')]:axes[0,col].plot(tr.time_s,value,label=label)
            axes[0,col].set_yscale('symlog',linthresh=1e-18);style(axes[0,col],'Model time (s)',e+' domain inventory (mol)');axes[0,col].legend()
            axes[1,col].plot(tr.time_s,outer_exchange,label='bulk → surface')
            axes[1,col].plot(tr.time_s,tr[f'cumulative_surface_to_interior_{e}_mol'],label='surface → interior')
            axes[1,col].axhline(0,color='gray',lw=.7);axes[1,col].set_yscale('symlog',linthresh=1e-18)
            style(axes[1,col],'Model time (s)',e+' signed cumulative exchange (mol)');axes[1,col].legend()
        fig.suptitle('Current finite-reservoir inventories and conservative interface exchanges\n'+case_note+'\nDomain totals include fluid and solids; histories reconstructed from conserved exchange and saved surface states, with endpoint closure checks.')
        save(fig,outdir,'inventory_flux')

        radius=p.outer_radius_m.max();edges=(radius-np.r_[p.inner_radius_m.to_numpy(),p.outer_radius_m.iloc[-1]])*1e6
        fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
        for ax,e in zip(axes.flat[:4],('Cu','Fe','S','Au')):
            ax.stairs((p[f'total_{e}_mol']/p.capacity_kg).to_numpy()[::-1],edges[::-1],baseline=None)
            style(ax,'Depth from rim (µm)',e+' total (mol/kg initial pore water)')
        total_solid=p[[f'phase_{phase}_mol' for phase in STOICH]].sum(axis=1)
        for phase in ('Hematite','Pyrite','Chalcopyrite(alpha)','Bornite(alpha)','Magnetite','Chalcocite(alpha)'):
            fraction=p[f'phase_{phase}_mol']/total_solid.replace(0,np.nan)
            axes[1,1].stairs(fraction.to_numpy()[::-1],edges[::-1],label=phase.replace('(alpha)',''),baseline=None)
        style(axes[1,1],'Depth from rim (µm)','Solid formula-unit mole fraction');axes[1,1].legend()
        gold=ledger[ledger.element=='Au'].sort_values('cell');np.testing.assert_array_equal(gold.cell,p.cell)
        face_depth=(radius-np.r_[0,p.outer_radius_m.to_numpy()])*1e6
        axes[1,2].plot(face_depth[::-1],np.r_[0,gold.outer_face_net_inward_mol.to_numpy()][::-1],'.-',ms=2)
        axes[1,2].axhline(0,color='gray',lw=.7);style(axes[1,2],'Depth of native face from rim (µm)','Cumulative inward Au across face (mol)')
        fig.suptitle('Current radial inventories, mineral fractions and actual Au face exchange,20 model seconds\n'+case_note+'\nNative FV steps and flux faces; fractions use all configured solids as denominator, not mineral volume fractions. No source percentages inferred.')
        save(fig,outdir,'radial_profiles')

    region_case=json.loads((outdir/'numerical_restart.json').read_text())['experiment'] if include_numerical else 'm_full'
    regions=pd.read_csv(outdir/('numerical_source_partition.csv' if include_numerical else 'mechanism_source_partition.csv'))
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,e in zip(axes,('Cu','S','Au')):
        q=regions[(regions.experiment==region_case)&(regions.element==e)].set_index('region').loc[['core_half_radius','outer_10_um','whole_interior']]
        initial=q.initial_aqueous_mol+q.initial_solid_mol;final=q.final_aqueous_mol+q.final_solid_mol
        x=np.arange(3);ax.bar(x-.2,initial,width=.25,label='initial total');ax.bar(x+.05,final,width=.25,label='final total');ax.plot(x,q.net_cell_transport_volume_integrated_mol,'ko',label='signed net transport')
        ax.set(xticks=x,xticklabels=['r≤100 µm','outer10 µm','whole interior']);ax.axhline(0,color='gray',lw=.7);ax.set_yscale('symlog',linthresh=1e-17);style(ax,'Fixed physical region',e+' inventory (mol)');ax.legend()
    fig.suptitle(f'Fixed-region source budgets: {region_case},20 s; inventory agreement does not certify fine zoning\nLocal initial Cu can move outward while S enters. No tracer percentage is inferred from nonlinear zero-pore-Cu differences.')
    save(fig,outdir,'source_regions')

    ex=outdir/'exploration';st=pd.read_csv(ex/'stages.csv');rg=pd.read_csv(ex/'regions.csv');initial_regions=pd.read_csv(ex/'initial_regions.csv');days=st.end_time_s/86400
    time_probe=json.loads((ex/'verification.json').read_text()).get('embedded_step_diagnostic',{})
    probe_note=(f'Step diagnostic: {time_probe["steps_exceeding_local_independence_scales"]}/{time_probe["probes"]} intervals exceed local scales; no global convergence.'
        if time_probe.get('probes',0) else 'Time-step independence has not been established.')
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,p in zip(axes[0],('Chalcopyrite(alpha)','Bornite(alpha)','Au(element)')):
        for domain,color in [('surface',colors[0]),('interior',colors[1])]:ax.plot(days,st[f'{domain}_{p}_mol'],'o-',label=domain,color=color)
        ax.set_yscale('symlog',linthresh=1e-18);style(ax,'Source TRANSPORT time (days)',p+' (mol)');ax.legend()
    for ax,e in zip(axes[1],('Cu','S','Au')):
        for region,color in [('core_half_radius',colors[0]),('outer_10_um',colors[1])]:
            q=rg[(rg.element==e)&(rg.region==region)]
            initial=initial_regions[(initial_regions.element==e)&(initial_regions.region==region)].iloc[0]
            ax.plot(np.r_[0,q.time_s/86400],np.r_[initial.total_mol,q.total_mol],'o-',
                label='core (r≤100 µm)' if region=='core_half_radius' else 'rim (outer10 µm)',color=color)
        ax.set_ylim(bottom=0);style(ax,'Source TRANSPORT time (days)',e+' total inventory (mol)');ax.legend()
    for ax in axes.flat:
        for stage,x in zip(st.stage,days):ax.axvline(x,color='gray',lw=.5,alpha=.3)
    fig.suptitle('EXPLORATORY eight-stage path: original recipes/shifts,890000 s; synthetic25% finite-bulk feed per shift\nContinuous state inheritance; uncalibrated geometry/flow and unvalidated mixture EOS: no quantitative release.\n'+probe_note)
    save(fig,ex,'pathway')
    gold=pd.read_csv(ex/'au_regions.csv');gold=gold[gold.region=='core_half_radius'].sort_values('stage')
    core_initial=initial_regions[initial_regions.region=='core_half_radius'].set_index('element')
    if core_initial.loc['S','solid_mol']!=0:raise ValueError('Initial sulfide inventories must be saved explicitly for a nonzero-solid-S case')
    core_phases=[]
    for stage,q in pd.read_csv(ex/'profiles.csv').groupby('stage'):
        radius=q.outer_radius_m.max()
        fraction=np.maximum(0,np.minimum(q.outer_radius_m,radius/2)**3-q.inner_radius_m**3)/(q.outer_radius_m**3-q.inner_radius_m**3)
        row={'stage':stage,'time_s':q.time_s.iloc[0],**{p:float(sum(q['phase_'+p+'_mol']*fraction)) for p in STOICH}}
        expected=rg[(rg.stage==stage)&(rg.region=='core_half_radius')&(rg.element=='Fe')].solid_mol.iloc[0]
        np.testing.assert_allclose(sum(row[p]*STOICH[p].get('Fe',0) for p in STOICH),expected,rtol=1e-12,atol=1e-25)
        core_phases.append(row)
    core_phases=pd.DataFrame(core_phases).sort_values('stage')
    fig,axes=plt.subplots(1,4,figsize=(16,4.8),layout='constrained');days=gold.time_s/86400
    for phase,label,color in [('Pyrite','pyrite',colors[0]),('Chalcopyrite(alpha)','chalcopyrite',colors[1])]:
        axes[0].plot(np.r_[0,core_phases.time_s/86400],np.r_[0,core_phases[phase]],'o-',label=label,color=color)
    axes[0].set_ylim(bottom=0);style(axes[0],'Source TRANSPORT time (days)','Fixed-core mineral inventory (mol)');axes[0].legend()
    for column,label,color in [('aqueous_Au_mol','aqueous Au',colors[0]),('solid_Au_mol','native Au',colors[1])]:
        initial=core_initial.loc['Au','aqueous_mol' if column=='aqueous_Au_mol' else 'solid_mol']
        axes[1].plot(np.r_[0,days],np.r_[initial,gold[column]],'o-',label=label,color=color)
    axes[1].set_ylim(bottom=0);style(axes[1],'Source TRANSPORT time (days)','Fixed-core Au inventory (mol)');axes[1].legend()
    for column,label,color in [('mean_Au_HS_mol_kgw','Au–HS family',colors[0]),('mean_Au_Cl_mol_kgw','Au–Cl family',colors[1])]:
        axes[2].plot(days,gold[column],'o-',label=label,color=color)
    axes[2].set_yscale('log');style(axes[2],'Source TRANSPORT time (days)','Water-weighted species mean (mol/kgw)');axes[2].legend()
    axes[3].fill_between(days,gold.HS_activity_min,gold.HS_activity_max,alpha=.25,color=colors[2],label='Range over fixed-core cells')
    axes[3].plot(days,gold.HS_activity_min,'o-',color=colors[2]);axes[3].plot(days,gold.HS_activity_max,'--',color=colors[2])
    axes[3].set_ylim(bottom=0);style(axes[3],'Source TRANSPORT time (days)','HS⁻ activity (dimensionless)');axes[3].legend()
    fig.suptitle('EXPLORATORY core mineral evolution and Au–HS redistribution:240°C,40 atm; r≤100 µm; bulk gold nucleation disabled\nNative-Au SI≈0 in gold-bearing cells. Coarse schedule and uncalibrated physics: no quantitative release.\nCoincident mineral changes do not establish unique causality; sulfide-lattice gold is not modelled.\n'+probe_note)
    save(fig,ex,'au_evolution')
    if include_numerical:reaction_band_diagnostics(outdir)


def make_pressure_figure(outdir: Path):
    """Pure-water nominal vessel reference; not CFAS mixture pressure data."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .cfas_research import water_saturation_densities_kg_m3,water_saturation_pressure_atm
    vessel=json.loads((outdir/'validation_vessel_reference.json').read_text(encoding='utf-8'))
    eos=json.loads((outdir/'validation_water_eos.json').read_text(encoding='utf-8'))
    cfg=vessel['input'];t0=cfg['initial_temperature_c_assumed']
    volume=cfg['vessel_volume_ml_nominal']*1e-6
    initial_head=(cfg['vessel_volume_ml_nominal']-cfg['initial_liquid_volume_ml_nominal'])*1e-6
    rows=[]
    for t in np.linspace(t0,cfg['temperature_c'],100):
        liquid,vapor=water_saturation_densities_kg_m3(t)
        head=(volume-vessel['total_water_mass_kg']/liquid)/(1-vapor/liquid)
        inert=(t+273.15)/(t0+273.15)*initial_head/head
        rows.append({'temperature_c':t,'pure_water_pressure_atm':water_saturation_pressure_atm(t),
            'liquid_volume_ml':(volume-head)*1e6,'vapor_volume_ml':head*1e6,
            'illustrative_initial_1atm_inert_hot_pressure_atm':inert})
    frame=pd.DataFrame(rows);frame.to_csv(outdir/'validation_vessel_curve.csv',index=False)
    plt.rcParams.update({'font.size':9,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    axes[0].plot(frame.temperature_c,frame.pure_water_pressure_atm,label='IAPWS pure water')
    axes[0].plot(frame.temperature_c,frame.pure_water_pressure_atm+frame.illustrative_initial_1atm_inert_hot_pressure_atm,
        '--',label='Illustrative + initial 1 atm inert gas')
    axes[0].axhline(27,color='gray',ls=':',label='Historical 27 atm input')
    axes[0].set(xlabel='Temperature (°C)',ylabel='Reference pressure (atm)');axes[0].legend()
    axes[1].plot(frame.temperature_c,frame.liquid_volume_ml,label='Saturated liquid')
    axes[1].plot(frame.temperature_c,frame.vapor_volume_ml,label='Vapor space')
    axes[1].set(xlabel='Temperature (°C)',ylabel='Pure-water phase volume (mL)');axes[1].legend()
    values=[r['result']['gas_pressure_atm'] for r in eos['cases']]+[vessel['pure_water_saturation_pressure_atm']]
    axes[2].bar(['Original\nideal gas','Water-only\nPR overlay','IAPWS\nreference'],values,color=['#999999','#0072B2','#009E73'])
    for i,value in enumerate(values):axes[2].text(i,value+.5,f'{value:.2f}',ha='center')
    axes[2].set(ylabel='Pure-water pressure at 240°C (atm)',ylim=(0,40))
    for ax in axes:ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Unconfirmed nominal vessel: 15 mL total, 8 mL liquid at assumed 25°C\nPure-water reference; solids displacement and CFAS mixture EOS are excluded.')
    for ext in ('png','svg','pdf'):
        target=outdir/f'phase_pressure.{ext}';fig.savefig(target,dpi=300)
        if ext=='svg':target.write_text('\n'.join(x.rstrip() for x in target.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    plt.close(fig)


def make_validation_figures(outdir: Path):
    """Conditional 40-atm results, with unresolved distributions labelled."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42})
    m=pd.read_csv(outdir/'validation_metrics.csv').set_index('experiment')
    profiles=pd.read_csv(outdir/'validation_profiles.csv')
    trace=pd.read_csv(outdir/'validation_trace.csv')
    reliability=pd.read_csv(outdir/'validation_reliability.csv')
    feedback=pd.read_csv(outdir/'validation_feedback.csv')
    protocol=json.loads((outdir/'validation_protocol.json').read_text(encoding='utf-8'))
    full=protocol.get('display_case') or m[m.index.str.startswith('full_')].sort_values(['dt_s','n_shells'],ascending=[True,False]).index[0]
    ref=trace[trace.experiment==full].sort_values('time_s')
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']
    def save(fig,name):
        for ext in ('png','svg','pdf'):
            target=outdir/f'{name}.{ext}';fig.savefig(target,dpi=300)
            if ext=='svg':target.write_text('\n'.join(x.rstrip() for x in target.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
        plt.close(fig)
    def style(ax,ylabel,xlabel='Numerical diffusion time (s)'):
        ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    title=f"Conditional {m.loc[full,'pressure_atm']:g} atm; {int(m.loc[full,'n_shells'])} rim-refined shells; max dt={m.loc[full,'dt_s']:g} s"
    sources=pd.read_csv(outdir/'validation_sources.csv')
    partition=pd.read_csv(outdir/'validation_source_partition.csv')
    fig,axes=plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
    for ax,e in zip(axes.flat,('Cu','Fe','S','Au')):
        initial=sources[(sources.experiment==full)&(sources.element==e)]
        nonbulk=partition[(partition.experiment==full)&(partition.element==e)&(partition.region=='whole_interior')].iloc[0]
        bulk_initial=m.loc[full,f'initial_{e}_mol']-nonbulk.initial_entire_surface_and_interior_stock_mol
        bulk=bulk_initial-ref[f'cumulative_bulk_to_surface_{e}_mol']
        interior=initial.initial_aqueous_mol.sum()+ref[f'cumulative_surface_to_interior_{e}_mol']+ref[f'interior_aqueous_reaction_{e}_mol'].cumsum()
        if not (np.isclose(bulk.iloc[-1],m.loc[full,f'bulk_{e}_aq_mol'],rtol=1e-7,atol=1e-25)
                and np.isclose(interior.iloc[-1],m.loc[full,f'interior_{e}_aq_mol'],rtol=1e-7,atol=1e-25)):
            raise ValueError('aqueous inventory reconstruction does not match accepted final state')
        for values,label,color in [(bulk,'bulk',colors[0]),(ref[f'surface_accepted_aqueous_{e}_mol'],'surface',colors[1]),(interior,'interior total',colors[2])]:
            ax.plot(ref.time_s,values,label=label,color=color)
        ax.set_yscale('symlog',linthresh=1e-18);style(ax,f'Aqueous {e} inventory (mol)');ax.legend()
    for ax,key in zip(axes.flat[4:],('pH','pe')):
        ax.plot(ref.time_s,ref['surface_post_equilibrium_'+key],color=colors[1])
        style(ax,'Surface '+key+' after local equilibrium')
    fig.suptitle(title+'\nAqueous stocks from conserved transfer/reaction ledgers; pH/pe at the surface reaction stage.')
    save(fig,'time_evolution')

    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for ax,e in zip(axes.flat,('Cu','Fe','S','Au')):
        for interface,linestyle in [('bulk_to_surface','-'),('surface_to_interior','--')]:
            ax.plot(ref.time_s,ref[f'cumulative_{interface}_{e}_mol'],linestyle,label=interface.replace('_',' '))
        ax.axhline(0,color='gray',lw=.7);ax.set_yscale('symlog',linthresh=1e-17)
        style(ax,f'Cumulative net {e} transfer (mol)');ax.legend()
    fig.suptitle(title+'\nPositive means inward; negative means outward. No one-way molecular flux interpretation.')
    save(fig,'inventory_flux')

    phases=['Hematite','Pyrite','Chalcopyrite(alpha)','Bornite(alpha)','Magnetite','Au(element)']
    fig,axes=plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
    for ax,phase in zip(axes.flat,phases):
        for domain,color in [('surface',colors[1]),('interior',colors[2])]:
            col=f'{domain}_{phase}_mol'
            if col in ref and ref[col].notna().any():ax.plot(ref.time_s,ref[col],label=domain,color=color)
        ax.set_yscale('symlog',linthresh=1e-18);style(ax,phase+' inventory (mol)');ax.legend()
    fig.suptitle(title+'\nAccessible equilibrium phase inventories; numerical evolution, not kinetic rates.')
    save(fig,'mineral_evolution')

    fig,axes=plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
    chosen=protocol.get('profile_cases')
    if chosen:chosen=[name for name in chosen if name in m.index]
    candidates=m.loc[chosen] if chosen else m[m.index.str.startswith('full_')].sort_values(['dt_s','n_shells'],ascending=[True,False]).head(4)
    for ax,e in zip(axes.flat,('Cu','Fe','S','Au')):
        for name in candidates.index:
            p=profiles[profiles.experiment==name].sort_values('inner_radius_m')
            edges=np.r_[p.inner_radius_m.to_numpy(),p.outer_radius_m.iloc[-1]]
            depth=(m.loc[name,'radius_m']-edges)*1e6
            ax.stairs((p[f'total_{e}_mol']/p.capacity_kg).to_numpy()[::-1],depth[::-1],
                label=f"full n={int(m.loc[name,'n_shells'])}, max dt={m.loc[name,'dt_s']:g}")
        if e in ('Cu','Au'):
            for name in ('inert_surface_r24_t64','inert_surface_r24_t128','inert_surface_r24_t256'):
                p=profiles[profiles.experiment==name].sort_values('inner_radius_m')
                if not len(p):continue
                edges=np.r_[p.inner_radius_m.to_numpy(),p.outer_radius_m.iloc[-1]]
                depth=(m.loc[name,'radius_m']-edges)*1e6
                ax.stairs((p[f'total_{e}_mol']/p.capacity_kg).to_numpy()[::-1],depth[::-1],linestyle='--',
                    label=f"surface off; dt={m.loc[name,'dt_s']:g}; unresolved")
        ax.set_yscale('symlog',linthresh=1e-12)
        style(ax,f'Total {e} (mol/kg initial pore water)','Depth from rim (µm)');ax.legend()
    p=profiles[profiles.experiment==full].sort_values('inner_radius_m')
    depth=(m.loc[full,'radius_m']-np.r_[p.inner_radius_m.to_numpy(),p.outer_radius_m.iloc[-1]])*1e6
    for phase,color in zip(phases,colors+['#666666']):
        axes[1,1].stairs((p[f'phase_{phase}_mol']/p.capacity_kg).to_numpy()[::-1],depth[::-1],label=phase,color=color)
        denom=sum(p[f'phase_{s}_mol'] for s in STOICH)
        axes[1,2].stairs((p[f'phase_{phase}_mol']/denom.where(denom>0)).to_numpy()[::-1],depth[::-1],label=phase,color=color)
    axes[1,1].set_yscale('symlog',linthresh=1e-10)
    style(axes[1,1],'Phase inventory (mol/kg initial pore water)','Depth from rim (µm)')
    style(axes[1,2],'Configured-solid mole fraction (mol/mol)','Depth from rim (µm)')
    axes[1,1].legend();axes[1,2].legend();axes[1,2].set_ylim(0,1)
    fig.suptitle('20 s conditional radial inventories; full refinement and surface-off overlays\nPyrite and surface-off zoning remain unresolved; solid mole fractions are not volume fractions.')
    save(fig,'radial_profiles')

    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    specs=pd.read_csv(outdir/'validation_speciation.csv');specs=specs[specs.experiment==full]
    for ax,species in zip(axes[0],(('Au(HS)2-','AuHS'),('AuCl','AuCl2-','AuCl3-2','AuCl4-'))):
        for s in species:
            axes_values=specs['m_'+s];ax.plot(specs.domain,axes_values,marker='o',label=s)
        ax.set_yscale('symlog',linthresh=1e-20);style(ax,'Aqueous Au species (mol/kgw)','Domain at 20 s');ax.legend()
    for variant,color in zip(('full','bulk_gold','bulk_minerals','inert_surface','inert_interior'),colors):
        name=variant+'_r24_t64'
        if name not in m.index:continue
        t=trace[trace.experiment==name].sort_values('time_s')
        label={'inert_surface':'surface solids off (incl. Au)',
               'inert_interior':'interior solids off (incl. Au)'}.get(variant,variant)
        axes[1,0].plot(t.time_s,t['surface_Au(element)_mol'],label=label,color=color)
        r=m.loc[name];bulk=r['bulk_Au_aq_mol']+r['bulk_Au(element)_mol']
        surface=r['surface_Au_aq_mol']+r['surface_Au(element)_mol']
        interior=r['interior_Au_aq_mol']+r['interior_Au_solid_mol']
        axes[1,1].plot(['bulk','surface','interior'],[bulk,surface,interior],marker='o',label=label,color=color)
    for ax in axes[1]:ax.set_yscale('symlog',linthresh=1e-18);ax.legend()
    style(axes[1,0],'Surface native Au (mol)');style(axes[1,1],'Total aqueous + solid Au (mol)','Domain at 20 s')
    fig.suptitle(title+'\nLocation depends on accessible bulk solids; lower panels use matched n=24, dt=1/64 s.')
    save(fig,'au_speciation')

    fig,axes=plt.subplots(2,3,figsize=(14,7.5),layout='constrained')
    quantities=[(e,f'interior_{e}_distribution_union_L1',2) for e in ('Cu','Fe','S','Au')]
    quantities += [('Pyrite','phase_Pyrite_distribution_union_L1',5),('Chalcopyrite','phase_Chalcopyrite(alpha)_distribution_union_L1',5)]
    for ax,(e,key,tolerance) in zip(axes.flat,quantities):
        q=reliability[reliability.quantity==key]
        ax.barh(np.arange(len(q)),q.relative_error*100,color=[('#999999' if scale<1e-18 else '#009E73' if passed else '#D55E00') for passed,scale in zip(q.passed,q.reference_scale)])
        ax.axvline(tolerance,color='black',ls='--',label=f'predeclared {tolerance}%')
        ax.set(yticks=np.arange(len(q)),yticklabels=q.comparison,xlabel=f'{e} union-grid L1 difference (%)');ax.tick_params(axis='y',labelsize=6)
        ax.legend()
    fig.suptitle('Numerical reliability: FV distributions, including mineral zoning\nZero-stock phase tests are only absolute-inventory checks; historic 27-atm failures remain in reliability.csv.')
    save(fig,'numerical_reliability')

    fig,axes=plt.subplots(2,3,figsize=(13.5,7.3),layout='constrained')
    for variant,color in zip(('full','inert_surface','inert_interior','fixed_bulk'),colors):
        t=trace[trace.experiment==variant+'_r24_t64'].sort_values('time_s')
        if len(t):axes[0,0].plot(t.time_s,t.cumulative_surface_to_interior_Cu_mol,label=variant,color=color)
    axes[0,0].axhline(0,color='gray',lw=.7);style(axes[0,0],'Cumulative net Cu surface → interior (mol)');axes[0,0].legend()
    chain=pd.read_csv(outdir/'validation_feedback_chain.csv')
    for name,color in [('interior_reaction',colors[0]),('cut_feedback_null',colors[1])]:
        d=chain[(chain.comparison==name)&(chain.element=='Cu')]
        axes[0,1].plot(d.next_surface_equilibrium_time_s,d.delta_next_surface_equilibrium_input_mol,label=name,color=color)
    style(axes[0,1],'Δ Cu entering next surface equilibrium (mol)');axes[0,1].legend()
    axis_labels={'time':'time\n1/64→1/128 s\nn=24',
                 'time_extra':'time\n1/128→1/256 s\nn=24',
                 'space':'space\n24→36 shells\ndt=1/64 s'}
    for ax,key in zip(axes[1,:2],('surface_Au(element)_mol','surface_pH')):
        d=feedback[(feedback.intervention=='inert_interior')&(feedback.quantity==key)]
        x=np.arange(len(d));ax.errorbar(x,d.effect,yerr=d.conservative_resolution_envelope,fmt='o',capsize=5)
        ax.axhline(0,color='gray',lw=.7)
        labels=[axis_labels[axis] for axis in d.resolution_axis]
        ax.set(xticks=x,xticklabels=labels)
        if key.endswith('_mol') and len(d):
            values=d.relative_effect*100
            ax.text(.03,.97,f'Effect = {values.min():.3f}–{values.max():.3f}% of full surface Au',
                transform=ax.transAxes,va='top',fontsize=7)
        style(ax,'Δ surface Au (mol)' if key.endswith('_mol') else 'Δ surface pH (dimensionless)','Refinement axis')
    d=feedback[(feedback.intervention=='inert_surface')&(feedback.quantity=='interior_Chalcopyrite(alpha)_mol')]
    axes[0,2].errorbar(np.arange(len(d)),d.effect,yerr=d.conservative_resolution_envelope,fmt='o',capsize=5,color=colors[1])
    axes[0,2].axhline(0,color='gray',lw=.7)
    axes[0,2].set(xticks=np.arange(len(d)),xticklabels=[axis_labels[x] for x in d.resolution_axis])
    style(axes[0,2],'Δ interior chalcopyrite (mol)','Refinement axis')
    axes[0,2].set_title('Surface solids off',fontsize=9)
    spatial_effects=pd.read_csv(outdir/'validation_profile_feedback.csv')
    elements=['Cu','Fe','S','Au']
    for (intervention,axis),group in spatial_effects.groupby(['intervention','resolution_axis'],sort=False):
        group=group.set_index('element').reindex(elements)
        label=intervention.replace('inert_','')+' off: '+axis
        axes[1,2].plot(elements,group.signal_over_envelope,
            marker={'time':'o','time_extra':'^','space':'s'}[axis],
            color=colors[1] if intervention=='inert_surface' else colors[0],
            linestyle={'time':'-','time_extra':':','space':'--'}[axis],label=label)
    axes[1,2].axhline(1,color='gray',lw=.8);axes[1,2].set_yscale('log');axes[1,2].legend(fontsize=6)
    style(axes[1,2],'Profile L1 effect / refinement envelope\n(dimensionless)','Element')
    fig.suptitle('Causal interventions versus observed resolution-difference envelopes\nΔ = control − full; envelopes sum both runs’ refinement changes, not confidence intervals or proven continuum-error bounds.')
    save(fig,'feedback_causality')
    make_pressure_figure(outdir)


def make_figures(outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"axes.titlesize":10,
        "axes.linewidth":.7,"lines.linewidth":1.4,"legend.fontsize":7,
        "pdf.fonttype":42,"svg.fonttype":"none","savefig.facecolor":"white"})
    colors={"bulk":"#0072B2","surface":"#D55E00","rim":"#009E73","core":"#CC79A7","interior":"#009E73"}
    frame=pd.read_csv(outdir/"full/states.csv")
    flux=pd.read_csv(outdir/"full/fluxes.csv")
    metrics=pd.read_csv(outdir/"research_metrics.csv")
    def save(fig,name):
        for ext in ("png","svg","pdf"):
            fig.savefig(outdir/f"{name}.{ext}",dpi=300)
        plt.close(fig)
    def style(ax,xlabel="Numerical diffusion time (s)",ylabel=""):
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15,linewidth=.5)
    def series(domain,col):
        if domain in ("rim","core"):
            cell=frame.loc[frame.domain=="interior","cell"].max() if domain=="rim" else 0
            return frame[(frame.domain=="interior")&(frame.cell==cell)].set_index("time_s")[col]
        return frame[frame.domain==domain].set_index("time_s")[col]

    fig,ax=plt.subplots(figsize=(10,3.4),layout="constrained")
    ax.set(xlim=(0,10),ylim=(0,3.4));ax.axis("off")
    for x,title,body in [(0.2,"Bulk","Finite fluid + accessible precipitates\nAqueous equilibrium; evolving stock"),
                         (3.6,"Surface","Independent fluid + accessible solids\nOne local mineral equilibrium per step"),
                         (7.0,"Interior shells","Separate pore fluid + solids in each shell\nNative spherical diffusion + local equilibrium")]:
        ax.add_patch(FancyBboxPatch((x,.9),2.8,1.5,boxstyle="round,pad=.12",facecolor="#F2F5F7",edgecolor="#526878"))
        ax.text(x+1.4,2.1,title,ha="center",weight="bold",fontsize=12)
        ax.text(x+1.4,1.45,body,ha="center",va="center",fontsize=8)
    for a,b in ((3.1,3.4),(6.5,6.8)):
        ax.annotate("",xy=(b,1.65),xytext=(a,1.65),arrowprops={"arrowstyle":"<->","color":"#0072B2","lw":2})
    ax.text(5,2.9,"Bulk exchange → surface equilibrium → internal transport → shell equilibrium → accepted state",ha="center",fontsize=10)
    ax.text(5,.35,"Shared element + H/O + charge ledger • complete state rollback • diffusion only; no Darcy flow",ha="center",fontsize=9)
    save(fig,"model_structure")

    fig,axes=plt.subplots(2,3,figsize=(11,6.6),layout="constrained")
    for ax,e in zip(axes.flat,("Cu","Fe","S","Au")):
        for domain in ("bulk","surface","rim","core"):
            s=series(domain,f"aq_{e}_mol_per_kgw")
            ax.plot(s.index,s,label=domain,color=colors[domain])
        ax.set_yscale("symlog",linthresh=1e-12)
        style(ax,ylabel=f"Dissolved {e} (mol/kgw)");ax.legend(ncol=2)
    for ax,col in zip(list(axes.flat)[4:],("pH","pe")):
        for domain in ("bulk","surface","rim","core"):
            s=series(domain,col);ax.plot(s.index,s,label=domain,color=colors[domain])
        style(ax,ylabel=col);ax.legend(ncol=2)
    n=int(frame.loc[frame.domain=="interior","cell"].nunique())
    pressure=float(frame.pressure_atm.iloc[0]);dt=float(flux.dt_s.iloc[0])
    fig.suptitle(f"Full model: {n} shells, dt={dt:g} s, {pressure:g} atm, 240 °C; single-liquid assumption",fontsize=11)
    save(fig,"time_evolution")

    phase_names=("Hematite","Pyrite","Chalcopyrite(alpha)","Bornite(alpha)","Magnetite","Au(element)")
    changes=[]
    for (domain,cell),g in frame.groupby(["domain","cell"]):
        for phase in STOICH:
            s=g.sort_values("time_s")
            n=s[f"solid_{phase}_mol"]
            delta=n.diff().fillna(0)
            for t,value,d in zip(s.time_s,n,delta):
                changes.append({"domain":domain,"cell":cell,"phase":phase,"time_s":t,"stock_mol":value,
                    "net_change_mol":d,"positive_step_change_mol":max(d,0),"negative_step_change_mol":min(d,0)})
    pd.DataFrame(changes).to_csv(outdir/"mineral_balance.csv",index=False)
    fig,axes=plt.subplots(2,3,figsize=(11,6.6),layout="constrained")
    for ax,p in zip(axes.flat,phase_names):
        for domain in ("surface","interior"):
            s=frame[frame.domain==domain].groupby("time_s")[f"solid_{p}_mol"].sum()
            ax.plot(s.index,s,label=domain,color=colors[domain])
        ax.set_title(p);ax.set_yscale("symlog",linthresh=1e-18)
        style(ax,ylabel="Mineral inventory (mol)");ax.legend()
    fig.suptitle("Separate local solid inventories; positive/negative step changes retained in mineral_balance.csv",fontsize=10)
    save(fig,"mineral_evolution")

    profiles=pd.read_csv(outdir/"research_profiles.csv")
    finest=profiles[profiles.experiment=="grid_24_dt_finest"].copy()
    radius=float(finest.outer_radius_m.max())
    finest["depth_um"]=(radius-finest.radius_m)*1e6
    finest=finest.sort_values("depth_um")
    fig,axes=plt.subplots(2,3,figsize=(11,6.6),layout="constrained")
    for ax,e in zip(axes.flat,("Cu","Fe","S","Au")):
        for kind,ls in (("aq","-"),("solid","--")):
            ax.plot(finest.depth_um,finest[f"{kind}_{e}_mol"]/finest.capacity_kg,label=kind,ls=ls)
        ax.set_yscale("symlog",linthresh=1e-12)
        style(ax,"Depth from rim toward core (µm)",f"{e} (mol/kg initial water)");ax.legend()
    total=finest[[f"phase_{p}_mol" for p in STOICH]].sum(axis=1)
    for p in ("Pyrite","Chalcopyrite(alpha)","Bornite(alpha)","Magnetite"):
        axes[1,1].plot(finest.depth_um,finest[f"phase_{p}_mol"]/total.replace(0,np.nan),label=p)
    style(axes[1,1],"Depth from rim toward core (µm)","Selected solid mole fraction");axes[1,1].legend()
    axes[1,2].plot(finest.depth_um,finest["phase_Au(element)_mol"],marker="o",color=colors["core"])
    style(axes[1,2],"Depth from rim toward core (µm)","Native Au per shell (mol)")
    info=metrics[metrics.experiment=="grid_24_dt_finest"].iloc[0]
    fig.suptitle(f"{int(info.n_shells)} shells, dt={info.dt_s:g} s, t={info.end_time_s:g} s; numerical reliability assessed separately",fontsize=11)
    save(fig,"radial_profiles")

    fig,axes=plt.subplots(2,2,figsize=(9,6.4),layout="constrained")
    for j,e in enumerate(("Cu","Au")):
        ax=axes[0,j]
        for domain in ("bulk","surface","interior"):
            g=frame[frame.domain==domain].copy()
            g["total"]=g[f"aqueous_{e}_mol"]
            for p,c in STOICH.items():g["total"]+=c.get(e,0)*g[f"solid_{p}_mol"]
            s=g.groupby("time_s").total.sum();ax.plot(s.index,s,label=domain,color=colors[domain])
        ax.set_yscale("symlog",linthresh=1e-18)
        style(ax,ylabel=f"Fluid + solid {e} (mol)");ax.legend()
        ax=axes[1,j]
        for name,label in [(f"bulk_to_surface_{e}_mol_s","bulk → surface"),
                           (f"surface_to_interior_{e}_mol_s","surface → interior"),
                           (f"face_1_inward_net_{e}_mol_s","into innermost shell")]:
            ax.plot(flux.time_s,(flux[name]*flux.dt_s).cumsum(),label=label)
        ax.set_yscale("symlog",linthresh=1e-18)
        ax.axhline(0,lw=.6,color="black");style(ax,ylabel=f"Cumulative signed net {e} (mol)");ax.legend()
    fig.suptitle("Signed exchange is not a one-way molecular migration total",fontsize=11)
    save(fig,"inventory_flux")

    gold_control=pd.read_csv(outdir/"bulk_gold/states.csv")
    mineral_control=pd.read_csv(outdir/"bulk_minerals/states.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),layout="constrained")
    for ax,species in zip(axes[0],(("Au(HS)2-","AuHS"),("AuCl","AuCl2-","AuCl3-2","AuCl4-"))):
        for i,specie in enumerate(species):
            for domain,ls in (("surface","-"),("core","--")):
                s=series(domain,"m_"+specie)
                ax.plot(s.index,s,label=f"{domain}: {specie}",ls=ls,color=plt.get_cmap('tab10')(i))
        ax.set_yscale("symlog",linthresh=1e-20)
        style(ax,ylabel="Au species (mol/kgw)");ax.legend(fontsize=6)
    for case,data,ls in (("no bulk nucleation",frame,"-"),("bulk Au allowed",gold_control,"--"),
                         ("bulk minerals allowed",mineral_control,":")):
        for domain in ("bulk","surface"):
            d=data[data.domain==domain]
            si=d["SI_Au(element)"].where(d.aq_Au_mol_per_kgw>0)
            axes[1,0].plot(d.time_s,si,label=f"{case}: {domain}",ls=ls,color=colors[domain])
            axes[1,1].plot(d.time_s,d["solid_Au(element)_mol"],label=f"{case}: {domain}",ls=ls,color=colors[domain])
    axes[1,0].axhline(0,lw=.6,color="black")
    style(axes[1,0],ylabel="Native Au saturation index");axes[1,0].legend(fontsize=6)
    style(axes[1,1],ylabel="Native Au inventory (mol)");axes[1,1].legend(fontsize=6)
    axes[1,1].set_yscale("symlog",linthresh=1e-18)
    fig.suptitle("Au speciation and accessible-phase intervention; SI undefined when aqueous Au is absent",fontsize=10)
    save(fig,"au_speciation")

    grids=metrics[metrics.experiment.str.startswith("grid_")]
    reliability=pd.read_csv(outdir/"reliability.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
    for ax,p in zip(axes[0],("Pyrite","Au(element)")):
        for dt,g in grids.groupby("dt_s"):
            g=g.sort_values("n_shells")
            ax.plot(g.n_shells,g[f"interior_{p}_mol"],marker="o",label=f"dt={dt:g} s")
        style(ax,"Number of radial shells",f"Interior {p} (mol)");ax.legend()
    for ax,comparison in zip(axes[1],reliability.comparison.unique()):
        d=reliability[(reliability.comparison==comparison)&reliability.quantity.str.contains("distribution")]
        ax.bar([v.split('_')[1] for v in d.quantity],100*d.relative_error,color="#0072B2")
        ax.axhline(2,color="#D55E00",ls="--",label="2% predeclared criterion")
        style(ax,"Conservatively remapped element field","Relative L1 difference (%)")
        ax.set_title(comparison.replace('_',' '));ax.legend()
    save(fig,"numerical_reliability")
