"""Sensitivity only. Native transport without concurrent mineral source terms."""
from pathlib import Path
import json, sys, math
from types import SimpleNamespace
import numpy as np
import pandas as pd
from observe import verify, sha, G, dump
from export import payload, CAP
from liquid import Projector, CHANNELS
from phreeqpyne.particle.model.moving_boundary import MovingBoundaryVessel, ACTIVE
from phreeqpyne.particle.coupled_vessel import CoupledVessel
from phreeqpyne.icdr.native import SphericalDiffusion

def solve(before,dt,bulk_v,geometry):
    # Read only the previous accepted shell coordinates. No mineral source
    # is supplied to this separate instance of the native transport kernel.
    bulk=before[0]
    shells=before[1:]
    edges=geometry["faces_m"]
    phi=geometry["kernel_porosity"]
    diff=geometry["diffusion_m2_s"]
    cap=[s["ref"] for s in shells]
    kernel=SphericalDiffusion(face_radii_m=edges,porosity=phi,water_mass_kg=cap,n_elements=len(CHANNELS))
    item=dict(states=[SimpleNamespace(amounts=s["aq"]) for s in shells],count=shells[0]["number"],
              capacities=cap,kernel=kernel,kernel_diffusion=diff)
    obj=SimpleNamespace(bulk=SimpleNamespace(amounts=bulk["aq"]),bulk_water_kg=bulk["ref"],
               bulk_volume_m3=bulk_v,classes=[item],interfacial_transfer_m_per_s=None,
               config=dict(physical_assumptions=dict(effective_diffusivity_m2_s=dict(value=diff))))
    obj._configure_kernel=lambda k,d:MovingBoundaryVessel._configure_kernel(obj,k,d)
    try:
        b,profiles=CoupledVessel._transport_nonactive(obj,dt)
    finally:
        kernel.close()
    out=[b,*profiles[0]]
    delta=[math.fsum((arr[j]-row["aq"][j])*row["ref"]*row["number"]
            for row,arr in zip(before,out)) for j in range(len(CHANNELS))]
    frac=[abs(d)/(1e-6*abs(math.fsum(row["aq"][j]*row["ref"]*row["number"] for row in before))+1e-16)
          for j,d in enumerate(delta)]
    verify(max(frac)<1,(delta,frac))
    return out,frac

def main():
    setup=json.loads((CAP/"observer_setup.json").read_bytes())
    verify(setup["channels"]==list(CHANNELS),"channels")
    proj=Projector(setup["engine_knobs"])
    values=[]
    try:
        for group in "AB":
            start=json.loads(payload(group+"_ckpt_day000.json.gz"))
            cfg=start["stage9"]["classes"][0]
            geometry=dict(faces_m=cfg["geometry"]["faces_m"],kernel_porosity=cfg["kernel_porosity"],
                         diffusion_m2_s=cfg["kernel_diffusion"])
            states=json.loads(payload(group+"_states.json.gz"))
            for step,r in enumerate(states,1):
                verify(len(r["before"])==5,"one class")
                resp,frac=solve(r["before"],r["dt_s"],r["morph"]["bulk_volume_m3_before"],geometry)
                for i,(row,a,pre) in enumerate(zip(r["before"],resp,r["pre"],strict=True)):
                    verify(all(a[j]==pre["raw_profile"][j] for j in range(len(a)) if j not in ACTIVE),
                           (group,step,i,"nonactive mismatch"))
                    result=proj.evaluate(row["raw"],a,row["ref"])
                    values.append(dict(series=group,step=step,time_s=r["t1"],dt_s=r["dt_s"],
                        shell=i-1,scope="bulk_per_vessel" if i==0 else "shell_per_particle",
                        max_transport_gate_fraction=max(frac),nonactive_bitwise=True,
                        predictor_Fe_mol=a[5]*row["ref"],predictor_Au_mol=a[7]*row["ref"],
                        **result))
                geometry=r["morph"]["classes"][0]
    finally:
        proj.close()
    out=pd.DataFrame(values)
    out.to_csv(G/"transport_only_prediction.csv",index=False)
    stats=dict(n=len(out),statuses=out.status.value_counts().to_dict(),
       max_gate_fraction=float(out.max_transport_gate_fraction.max()),
       nonactive_bitwise=int(out.nonactive_bitwise.sum()),source=sha(Path(__file__)),
       argv=sys.argv,tool=sys.executable,cwd=str(Path.cwd()),runtime=proj.files)
    dump(G/"transport_only_summary.json",stats)
    print(stats)
    verify(len(out)==30 and all(out.status=="ok"),"conditional prediction")
if __name__=="__main__":main()
