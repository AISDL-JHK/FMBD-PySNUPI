"""Independent 6HR octamer relaxation branches from a trusted assembly checkpoint.

Run --mode prepare once, then --mode linear and --mode nonlinear sequentially.
The completed assembly checkpoint is never modified. This experiment freezes
the occupied-port topology and electrostatic pair domain; it does not run MC,
reassign bonds, or search for new electrostatic pairs during either branch.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, pickle, subprocess, time
from pathlib import Path
from dataclasses import replace
import numpy as np

LEFT=np.array([0,147,294,441,588,730])
RIGHT=np.array([146,293,440,587,729,871])
PORTS={'L':LEFT,'R':RIGHT}
MEMBERS=[2,4,12,19,27,30,33,42]
KBT=.013806504*300.

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,data):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    os.replace(temporary,path)

def inputs(args):
    import torch
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    with Path(checkpoint['config']['model']).open('rb') as stream:model=pickle.load(stream)
    bonds=[tuple(x) for x in checkpoint['bonds']]
    internal=[x for x in bonds if x[0] in MEMBERS and x[2] in MEMBERS]
    if len(internal)!=7:raise ValueError('Expected the specified connected eight-body chain with seven bonds')
    return checkpoint,model,internal

def prepare(args):
    from scipy.spatial import cKDTree
    import torch
    from FMBD.interaction import DebyeHuckelInteraction
    from FMBD.protocol import SimulationContext
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():raise FileExistsError('Prepared experiment already exists')
    checkpoint,model,bonds=inputs(args)
    n=len(model['X']);q=np.asarray(checkpoint['q'])[MEMBERS].copy()
    R=np.asarray(checkpoint['R'])[MEMBERS].copy();raw_c=np.asarray(checkpoint['c'])[MEMBERS].copy()
    local=model['X'][None]+(q@model['phi'].T).reshape(8,n,6)[:,:,:3]
    raw_xyz=np.einsum('bij,bnj->bni',R,local)+raw_c[:,None]
    box=float(checkpoint['config']['box_nm']);offsets={MEMBERS[0]:np.zeros(3)}
    while len(offsets)<len(MEMBERS):
        before=len(offsets)
        for i,a,j,b in bonds:
            if i not in offsets and j in offsets:i,a,j,b=j,b,i,a
            if i in offsets and j not in offsets:
                delta=(raw_xyz[MEMBERS.index(j),PORTS[b]]-raw_xyz[MEMBERS.index(i),PORTS[a]]).mean(0)
                offsets[j]=offsets[i]-box*np.rint(delta/box)
        if len(offsets)==before:raise ValueError('Octamer bond graph is disconnected')
    shifts=np.stack([offsets[i] for i in MEMBERS]);c=raw_c+shifts
    common_origin=c.mean(0);c-=common_origin
    xyz=np.einsum('bij,bnj->bni',R,local)+c[:,None]
    allq=np.asarray(checkpoint['q']);allR=np.asarray(checkpoint['R']);allc=np.asarray(checkpoint['c'])
    outside=[i for i in range(len(allq)) if i not in MEMBERS]
    extlocal=model['X'][None]+(allq[outside]@model['phi'].T).reshape(len(outside),n,6)[:,:,:3]
    extxyz=np.einsum('bij,bnj->bni',allR[outside],extlocal)+allc[outside,None]
    tree=cKDTree((extxyz.reshape(-1,3)%box),boxsize=box)
    external_distance=float(tree.query(raw_xyz.reshape(-1,3)%box,k=1)[0].min())
    occupied={tuple(x) for x in checkpoint['occupied']};registered=set(tuple(x) for x in checkpoint['bonds'])
    capture=[];excluded=[];canonical=np.vstack((np.column_stack((RIGHT,LEFT)),np.column_stack((LEFT,RIGHT))))
    for ka,i in enumerate(MEMBERS):
        for kb in range(ka+1,len(MEMBERS)):
            j=MEMBERS[kb]
            for port,(a,b) in enumerate((('R','L'),('L','R'))):
                if (i,a,j,b) in registered or ((i,a) not in occupied and (j,b) not in occupied):
                    for h,(na,nb) in enumerate(canonical[port*6:(port+1)*6]):
                        capture.append((i,int(na),j,int(nb),h))
                        excluded.append((ka*n+int(na),kb*n+int(nb)))
    ctx=SimulationContext(step=0,time=float(checkpoint['time_ps']),dt=5.,temperature=300.,kBT=KBT,environment={'Mg_mM':20.})
    dh=DebyeHuckelInteraction('a','b');eps,ld,kappa,charge=dh._parameters(ctx)
    cutoff=dh.cutoff_multiplier*ld;list_radius=cutoff+dh.skin
    pair=cKDTree(xyz.reshape(-1,3)).query_pairs(list_radius,output_type='ndarray')
    pair=pair[pair[:,0]//n!=pair[:,1]//n]
    keys={a*(8*n)+b for a,b in excluded}
    pair=np.asarray([p for p in pair if int(p[0])*(8*n)+int(p[1]) not in keys],dtype=np.int64).reshape(-1,2)
    pair=pair[np.lexsort((pair[:,1],pair[:,0]))]
    bond_distances=[np.linalg.norm(xyz[MEMBERS.index(i),PORTS[a]]-xyz[MEMBERS.index(j),PORTS[b]],axis=1).tolist() for i,a,j,b in bonds]
    if external_distance<list_radius:raise ValueError('External units are too close to omit safely from the isolated-octamer experiment')
    np.savez_compressed(root/'initial_state.npz',members=np.array(MEMBERS),q=q,R=R,c=c,raw_c=raw_c,
        periodic_shifts=shifts,common_origin=common_origin,xyz=xyz,interbody_pairs=pair,capture=np.asarray(capture,dtype=np.int64))
    manifest=dict(schema='fmbd.octamer.constitutive_comparison',source_checkpoint=str(Path(args.checkpoint).resolve()),
        source_checkpoint_sha256=digest(args.checkpoint),source_time_us=float(checkpoint['time_ps'])/1.e6,
        model_path=checkpoint['config']['model'],model_sha256=digest(checkpoint['config']['model']),
        static_result=str(Path(args.static_result).resolve()),members=MEMBERS,bonds=bonds,
        runtime_interactions=str(Path(args.runtime_interactions).resolve()),runtime_interactions_sha256=digest(args.runtime_interactions),
        criteria=str(Path(args.criteria).resolve()),criteria_sha256=digest(args.criteria),
        source_q_R_preserved_exactly=True,centers_transformed_only_by_periodic_images_and_one_common_translation=True,
        periodic_shifts_nm=shifts.tolist(),removed_common_origin_nm=common_origin.tolist(),
        nearest_external_unit_node_nm=external_distance,initial_bond_pair_distances_nm=bond_distances,
        interbody_fixed_pair_count=len(pair),interbody_pair_list_radius_nm=list_radius,
        interbody_force_cutoff_nm=cutoff,interbody_min_distance_nm=dh.min_distance,
        interbody_prefactor=charge**2/(4*math.pi*eps*dh.relative_permittivity),interbody_kappa=kappa,
        seed=args.seed,dt_ps=5.,temperature_K=300.,OU=False,modal_mean_force=False,
        duration_ns=args.steps*5./1000.,steps=args.steps,topology_policy='fixed initial occupied ports; monitor geometry, no reassignments',
        pair_policy='fixed initial intrabody FE pairs and interbody cutoff+skin list; radial force cutoff remains active',
        production_modified=False,initial_state_sha256=digest(root/'initial_state.npz'))
    write_json(root/'manifest.json',manifest);print(json.dumps(manifest),flush=True)

def branch(args):
    # Resolve optional CuPy/NVRTC before Torch's CUDA DLLs on Windows.
    if args.mode=='nonlinear':
        import cupy as cp
        cp.cuda.nvrtc.getVersion()
    import torch
    from FMBD import Body,BodyModel,BodyState,FMBDSystem,Simulation,IntegratorOptions,OverdampedFMBDIntegrator
    from FMBD.core.forces import NodalWrench
    from FMBD.interaction.base import InteractionResult
    from FMBD.protocol import SimulationContext
    from FMBD.observer.trajectory import DCDTrajectoryWriter,PDBTopologyWriter,InterBodyBond
    from FMBD.assembly.backends.cupy_legacy.custom_potential import CalibratedCaptureInteraction,DockingMorseParameters
    root=Path(args.out);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest['source_checkpoint_sha256']!=digest(args.checkpoint):raise ValueError('Source checkpoint changed')
    if manifest['initial_state_sha256']!=digest(root/'initial_state.npz'):raise ValueError('Initial branch data changed')
    for path,key in ((args.runtime_interactions,'runtime_interactions_sha256'),(args.criteria,'criteria_sha256'),
                     (manifest['model_path'],'model_sha256')):
        if digest(path)!=manifest[key]:raise ValueError(f'Experiment input changed: {path}')
    label=args.label or args.mode;out=root/label
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Refusing to duplicate/overwrite branch {out}')
    out.mkdir(parents=True,exist_ok=True)
    initial=np.load(root/'initial_state.npz');parameters=json.loads(Path(args.runtime_interactions).read_text())
    criteria=json.loads(Path(args.criteria).read_text());model=replace(BodyModel.from_fmbd_data(manifest['model_path'],device='cuda:0',dtype=torch.float64),
        respod_psi=None,respod_ou_rho=None,respod_ou_sigma=None,closure_dt_ps=None)
    n=model.n_node;system=FMBDSystem()
    for k,i in enumerate(MEMBERS):system.add_body(f'u{i}',Body(model,BodyState(torch.as_tensor(initial['q'][k],device='cuda'),
        torch.as_tensor(initial['R'][k],device='cuda'),torch.as_tensor(initial['c'][k],device='cuda'))))
    rows=[];rest=[];dockrest=[];depth=[];alpha=[]
    for i,na,j,nb,h in initial['capture']:
        rows.append((f'u{i}',int(na),f'u{j}',int(nb)))
        rest.append(parameters['binding']['rest_distance_nm'][h]);d=parameters['binding']['docking']
        dockrest.append(d['rest_distance_nm'][h]);depth.append(d['depth_kbt'][h]);alpha.append(d['inverse_range_nm'][h])
    capture=CalibratedCaptureInteraction(rows,rest_distance_nm=rest,depth_kbt=8.,width_nm=1.,temperature=300.,
        switch_on_nm=4.,cutoff_nm=6.,docking=DockingMorseParameters(dockrest,depth,alpha,1.,2.))

    class FrozenInterBodyDH:
        name='frozen_initial_interbody_DH'
        def initialize(self,system,context):
            self.pair=torch.as_tensor(initial['interbody_pairs'],device='cuda',dtype=torch.long)
        def compute(self,system,context,diagnostics=False):
            xyz=torch.cat([system.bodies[f'u{i}'].reconstruction.x for i in MEMBERS])
            a,b=self.pair[:,0],self.pair[:,1];vector=xyz[a]-xyz[b]
            raw=torch.linalg.vector_norm(vector,dim=1);r=raw.clamp_min(manifest['interbody_min_distance_nm'])
            exponential=torch.exp(-manifest['interbody_kappa']*r)
            mag=manifest['interbody_prefactor']*exponential*(manifest['interbody_kappa']/r+1/r.square())
            mag=mag*(raw<=manifest['interbody_force_cutoff_nm'])
            value=mag[:,None]*vector/raw.clamp_min(1.e-12)[:,None]
            force=torch.zeros_like(xyz).index_add_(0,a,value).index_add_(0,b,-value)
            return InteractionResult(nodal_wrenches={f'u{i}':NodalWrench(force[k*n:(k+1)*n],torch.zeros_like(force[k*n:(k+1)*n])) for k,i in enumerate(MEMBERS)})

    system.add_interaction(FrozenInterBodyDH());system.add_interaction(capture)
    t0=manifest['source_time_us']*1.e6
    class Clock:
        def context(self,step):return SimulationContext(step=step,time=t0+step*5.,dt=5.,temperature=300.,kBT=KBT,environment={'Mg_mM':20.})
    generator=torch.Generator(device='cuda:0').manual_seed(manifest['seed'])
    integrator=OverdampedFMBDIntegrator(5.,IntegratorOptions(scheme='euler_brownian',internal_scheme='nma'),generator=generator)
    provider=None
    if args.mode=='nonlinear':
        from FMBD import PySNUPIFixedPairInternalForce
        provider=PySNUPIFixedPairInternalForce(manifest['model_path'],args.static_result,device=0)
    links=[]
    for i,a,j,b in manifest['bonds']:
        links.extend(InterBodyBond(f'u{i}',int(na),f'u{j}',int(nb)) for na,nb in zip(PORTS[a],PORTS[b]))
    body_ids={f'u{i}':i for i in MEMBERS}
    observers=[PDBTopologyWriter(out/'initial.pdb',inter_body_bonds=links,body_ids=body_ids),DCDTrajectoryWriter(out/'trajectory.dcd',every=200,publish_every=20)]
    sim=Simulation(system,Clock(),integrator,observers=observers,
        internal_force_model=None if provider is None else {name:provider for name in system.bodies})
    sim.initialize();q_initial=torch.stack([b.state.q for b in system.bodies.values()]).clone()
    # Independent parity check against the original per-body DH implementation.
    from FMBD.interaction import DebyeHuckelInteraction
    original=torch.zeros((8,n,3),device='cuda',dtype=torch.float64)
    for ka,i in enumerate(MEMBERS):
        for kb in range(ka+1,len(MEMBERS)):
            j=MEMBERS[kb]
            relevant=(initial['interbody_pairs'][:,0]//n==ka)&(initial['interbody_pairs'][:,1]//n==kb)
            if not np.any(relevant):continue
            excluded=[(int(na),int(nb)) for ia,na,ib,nb,h in initial['capture'] if ia==i and ib==j]
            old=DebyeHuckelInteraction(f'u{i}',f'u{j}',excluded_pairs=excluded,
                freeze_neighbor_list=True,initial_pair_cutoff=manifest['interbody_pair_list_radius_nm'])
            old.initialize(system,Clock().context(0));value=old.compute(system,Clock().context(0))
            original[ka]+=value.nodal_wrenches[f'u{i}'].force;original[kb]+=value.nodal_wrenches[f'u{j}'].force
    new=system.interactions[0].compute(system,Clock().context(0))
    combined=torch.stack([new.nodal_wrenches[f'u{i}'].force for i in MEMBERS])
    external_error=float(torch.linalg.vector_norm(original-combined)/torch.linalg.vector_norm(original).clamp_min(1.e-30))
    if external_error>1.e-10:raise AssertionError(f'Frozen DH force parity failed: {external_error}')
    xyz_initial=torch.cat([b.reconstruction.x for b in system.bodies.values()]).detach().cpu().numpy()
    samples=[];start=time.perf_counter();steps=args.steps
    def sample(step):
        q=torch.stack([b.state.q for b in system.bodies.values()]);energy=.5*(q*(q@model.K.T)).sum()/KBT
        distances=[];per_bond=[];passed=True
        for i,a,j,b in manifest['bonds']:
            delta=system.bodies[f'u{i}'].reconstruction.x[PORTS[a]]-system.bodies[f'u{j}'].reconstruction.x[PORTS[b]]
            d=torch.linalg.vector_norm(delta,dim=1);distances.extend(d.detach().cpu().tolist())
            per_bond.append(d.detach().cpu().tolist())
            passed=passed and bool(torch.all(d<=d.new_tensor(criteria['per_pair_upper_nm'])))
        xyz=torch.cat([b.reconstruction.x for b in system.bodies.values()]).detach().cpu().numpy()
        if not np.isfinite(xyz).all():raise FloatingPointError('Non-finite branch geometry')
        centers=torch.stack([system.bodies[f'u{i}'].state.c for i in (12,19)])
        x=xyz-xyz.mean(0);y=xyz_initial-xyz_initial.mean(0);u,_,vt=np.linalg.svd(x.T@y)
        rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
        row=dict(additional_ns=step*5./1000.,physical_time_us=manifest['source_time_us']+step*5./1.e6,
            quadratic_reference_energy_kBT=float(energy),max_bound_node_pair_nm=max(distances),all_distance_bounds_pass=passed,
            bound_distances_nm_json=json.dumps(per_bond),largest_interface_min_distance_nm=max(min(d) for d in per_bond),
            end_to_end_nm=float(torch.linalg.vector_norm(centers[-1]-centers[0])),Rg_nm=float(np.sqrt(np.mean(np.sum(x*x,axis=1)))),
            aligned_nodal_RMSD_nm=float(np.sqrt(np.mean(np.sum((x@rotation-y)**2,axis=1)))),wall_elapsed_s=time.perf_counter()-start)
        samples.append(row);return row
    state=dict(mode=args.mode,status='running',steps=steps,provider=None if provider is None else provider.restart_signature(),
        seed=manifest['seed'],source_time_us=manifest['source_time_us'],source_checkpoint_sha256=manifest['source_checkpoint_sha256'],
        initial_state_sha256=manifest['initial_state_sha256'],external_DH_initial_relative_parity_error=external_error,
        runner_sha256=digest(__file__),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],text=True).strip())
    write_json(out/'provenance.json',state)
    try:
        with (out/'trace.csv').open('w',newline='',encoding='utf-8',buffering=1) as stream:
            first=sample(0);writer=csv.DictWriter(stream,fieldnames=list(first));writer.writeheader();writer.writerow(first)
            torch.cuda.synchronize();start=time.perf_counter()
            for step in range(steps):
                sim.step(step,diagnostics=False)
                if (step+1)%200==0:
                    row=sample(step+1);writer.writerow(row)
                    if (step+1)%2000==0:
                        write_json(out/'progress.json',dict(status='running',mode=args.mode,**row));sim.save_restart(out/'restart.pt')
                        print(json.dumps(dict(stage='progress',mode=args.mode,**row)),flush=True)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        sim.finish();PDBTopologyWriter(out/'final.pdb',inter_body_bonds=links,body_ids=body_ids).on_start(sim,Clock().context(steps))
        sim.save_restart(out/'restart.pt')
        np.savez_compressed(out/'final_state.npz',members=np.array(MEMBERS),q=torch.stack([b.state.q for b in system.bodies.values()]).cpu().numpy(),
            R=torch.stack([b.state.R for b in system.bodies.values()]).cpu().numpy(),c=torch.stack([b.state.c for b in system.bodies.values()]).cpu().numpy(),
            xyz=torch.cat([b.reconstruction.x for b in system.bodies.values()]).cpu().numpy())
        state.update(status='completed',reason='requested_200ns' if steps==40000 else 'requested_steps',elapsed_wall_s=elapsed,
            initial=samples[0],final=samples[-1],maximum_sampled_bond_pair_distance_nm=max(r['max_bound_node_pair_nm'] for r in samples),
            linear_quadratic_energy_is_only_a_reference_metric_for_nonlinear=True,
            fixed_topology_no_MC_or_reassignments=True,initial_q_R_c_equal_between_branches=True,
            mean_quadratic_reference_kBT=float(np.mean([r['quadratic_reference_energy_kBT'] for r in samples[1:]])))
        write_json(out/'summary.json',state);write_json(out/'progress.json',dict(status='completed',mode=args.mode,**samples[-1]))
        print(json.dumps(dict(stage='completed',**state)),flush=True)
    except BaseException as error:
        write_json(out/'error.json',dict(mode=args.mode,error=repr(error),last_completed_step=sim.last_completed_step,wall_elapsed_s=time.perf_counter()-start))
        try:sim.finish()
        finally:raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--runtime-interactions',required=True)
    p.add_argument('--criteria',required=True);p.add_argument('--static-result',required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',choices=('prepare','linear','nonlinear'),required=True);p.add_argument('--label')
    p.add_argument('--steps',type=int,default=40000);p.add_argument('--seed',type=int,default=202611151612)
    args=p.parse_args()
    if args.steps<1:raise ValueError('steps must be positive')
    if args.mode=='prepare':prepare(args)
    else:branch(args)

if __name__=='__main__':main()
