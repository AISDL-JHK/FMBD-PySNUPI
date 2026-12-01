"""Numerical checks for generalized resident MC/FPT (optional CUDA runtime)."""
from copy import deepcopy
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from FMBD.assembly.campaign import campaign_preset,_validate_ports


def topology(h=24):
    left=list(range(h));right=list(range(h,2*h))
    p,_=campaign_preset()
    native=list(map(list,zip(right,left)))
    p['binding']['pairs']=[['unit_A',r,'unit_B',l] for r,l in native]
    p['binding']['pairs'] += [['unit_B',r,'unit_A',l] for r,l in native]
    p['DH']['excluded_pairs']=sorted(native+[a[::-1] for a in native])
    values=(.3+.001*np.arange(h)).tolist()*2
    p['binding']['rest_distance_nm']=values
    for key,value in [('rest_distance_nm',values),('depth_kbt',[8.]*(2*h)),('inverse_range_nm',[3.]*(2*h))]:
        p['binding']['docking'][key]=value
    c=dict(per_pair_upper_nm=[.6]*h,binding_energy_upper_kBT=0.,main_dwell_ns=10.,native_pair_order=native,full_pairs_required=h)
    return dict(left=left,right=right),p,c


def test_explicit_topology_rejects_wrong_nodes_pairs_and_legacy_basin():
    ports,p,c=topology();_validate_ports(ports,p,c)
    geometric=deepcopy(c);geometric['binding_energy_upper_kBT']=None
    _validate_ports(ports,p,geometric)
    bad=deepcopy(ports);bad['right'][-1]=bad['right'][0]
    with pytest.raises(ValueError):_validate_ports(bad,p,c)
    bad=deepcopy(p);bad['binding']['rest_distance_nm'][30]=.5
    with pytest.raises(ValueError):_validate_ports(ports,bad,c)
    _,legacy=campaign_preset()
    with pytest.raises(ValueError):_validate_ports(ports,p,legacy)


@pytest.fixture
def cuda():
    cp=pytest.importorskip('cupy')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    try:cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:pytest.skip('CuPy CUDA unavailable')
    return cp


def make_world(cp):
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly,PairEnergy
    ports,p,c=topology()
    xy=np.array([(i%6,i//6) for i in range(24)],float)*2.5
    X=np.vstack((np.c_[xy,np.zeros(24)],np.c_[xy,np.full(24,10.)]))
    class World(SimpleNamespace):
        make_cluster=Assembly.make_cluster
        cluster_of=Assembly.cluster_of
        eligible_ports=Assembly.eligible_ports
        mc_diffusion_bound=Assembly.mc_diffusion_bound
    w=World(n=2,box=2500.,device=0,port_size=24,parameters=p,criteria=c,
        all_pairs=np.vstack((np.c_[ports['right'],ports['left']],np.c_[ports['left'],ports['right']])),
        occupied=set(),bonds=set(),active=set(),cfg=dict(ports=ports,handoff_nm=3.),t_ps=0.)
    w.model=SimpleNamespace(n_node=len(X),X=torch.tensor(X,device='cuda',dtype=torch.float64),
        Z_rigid=torch.eye(6,dtype=torch.float64,device='cuda')*1.e6)
    w.R=cp.repeat(cp.eye(3)[None],2,axis=0);w.c=cp.array([[0.,0.,0.],[0.,0.,10.34]])
    w.y=cp.repeat(cp.asarray(X)[None],2,axis=0);w.xyz=w.y+w.c[:,None]
    w.body_radii=cp.linalg.norm(w.y,axis=2).max(axis=1)
    w.energy=PairEnergy(w)
    w.clusters={i:w.make_cluster((i,)) for i in range(2)}
    return w


def test_24_pair_gpu_energy_matches_independent_cpu_tree_and_occupied_policy(cuda):
    cp=cuda;w=make_world(cp)
    from FMBD.assembly.backends.cupy_legacy.energy_kernel import EnergyKernel
    for occupied in [False,True]:
        if occupied:w.occupied={(0,'L')}
        allowed=w.energy.allowed(0,1)
        p=deepcopy(w.parameters);bp=p['binding'];dp=p['DH']
        bp['pairs']=[bp['pairs'][i] for i in allowed]
        for obj,keys in [(bp,['rest_distance_nm']),(bp['docking'],['rest_distance_nm','depth_kbt','inverse_range_nm'])]:
            for k in keys:obj[k]=[obj[k][i] for i in allowed]
        dp['excluded_pairs']=w.all_pairs[allowed].tolist()
        ref=EnergyKernel(w.model.X.cpu().numpy(),bp,dp,w.box)
        expected=ref.pair_energy(w.c[0].get(),w.R[0].get(),w.c[1].get(),w.R[1].get())
        assert w.energy.value(0,1)==pytest.approx(expected,rel=2.e-12,abs=2.e-10)
    assert len(w.energy.allowed(0,1))==24


def test_resident_packet_growth_rolls_back_without_noise_or_pose_change(cuda):
    cp=cuda
    from FMBD.assembly.backends.cupy_legacy.resident_cluster_mc import ResidentClusterMC
    from FMBD.assembly.backends.cupy_legacy.assembly import POSE_CUDA
    worlds=[make_world(cp),make_world(cp)]
    rng=cp.random.RandomState(9274)
    noise=rng.standard_normal((3,2,6));keys=rng.random_sample((3,2));uniform=rng.random_sample((3,2))
    results=[]
    for small,w in enumerate(worlds):
        engine=ResidentClusterMC(w,POSE_CUDA);engine.layout()
        if small:
            engine.list_stride=1;engine.allocate(engine.capacity,preserve=False)
        out=engine.run_tape(noise,keys,uniform,fixed_h=1.e-5,events=False)
        assert out['steps']==3 and out['time_ps']==30.
        assert out['attempts']==6
        assert engine.neighbor_builder.fallback_rebuilds==0
        results.append((w.c.get(),w.R.get(),out['accepted']))
    np.testing.assert_array_equal(results[0][0],results[1][0])
    np.testing.assert_array_equal(results[0][1],results[1][1])
    assert results[0][2]==results[1][2]


def test_fpt_inverse_and_killed_survivor_moments(cuda):
    cp=cuda
    from FMBD.assembly.backends.cupy_legacy.resident_fpt import ResidentFPT
    from FMBD.assembly.backends.cupy_legacy.fpt_kernel import centered_survival_probability
    f=ResidentFPT()
    q=np.r_[np.geomspace(1.e-12,.01,20),np.linspace(.02,.98,40),1.-np.geomspace(1.e-12,.01,20)]
    u=f.inverse_cdf(q).get()
    np.testing.assert_allclose([centered_survival_probability(t) for t in u],q,atol=4.e-13,rtol=1.e-9)
    rng=cp.random.RandomState(412)
    n=12000;radius=137.
    x=np.linspace(0.,1.,10001)
    for t in [.02,.1,.3]:
        moves,_=f.conditional_positions(cp.full((1,n),radius),cp.full((1,n),t),cp.array([-1],dtype=cp.int32),rng)
        r=cp.linalg.norm(moves,axis=-1).get()[0]/radius
        assert (r<1.).all()
        density=sum(2*np.pi*x*k*np.sin(k*np.pi*x)*np.exp(-k*k*np.pi*np.pi*t) for k in range(1,100))
        expected=np.sum(((x*x*density)[:-1]+(x*x*density)[1:])*np.diff(x)*.5)/centered_survival_probability(t)
        assert abs(np.mean(r*r)-expected)<.015
        assert np.max(np.abs(moves.mean(axis=1).get()))<radius*.02
    # A winner is on its boundary; all other domains share this elapsed time
    # but are conditioned on survival, including an interrupted event (-1).
    moves,_=f.conditional_positions(cp.array([[110.,200.,300.]]),cp.array([[.1,.03,.01]]),cp.array([0],dtype=cp.int32),rng)
    r=cp.linalg.norm(moves,axis=-1).get()[0]
    assert r[0]==pytest.approx(110.,abs=1.e-12)
    assert r[1]<200. and r[2]<300.


def test_cluster_diffusion_uses_all_members_resistance(cuda):
    cp=cuda;w=make_world(cp)
    monomer=w.clusters[0].D.get();dimer=w.make_cluster((0,1)).D.get()
    np.testing.assert_allclose(dimer[:3,:3],monomer[:3,:3]*.5,rtol=1.e-12,atol=1.e-14)
    assert np.linalg.eigvalsh(dimer[3:,3:]).min()<np.linalg.eigvalsh(monomer[3:,3:]).min()*.5
    assert np.linalg.eigvalsh(dimer).min()>0.


def test_all_24_pairs_dock_and_preserve_relaxation_deadline(cuda):
    cp=cuda;w=make_world(cp)
    from FMBD.assembly.backends.cupy_legacy.assembly import Assembly
    w.criteria['binding_energy_upper_kBT']=None
    w.active={0,1};w.full_since={};w.release_since={};w.post_dock_relaxation={}
    w.cfg['post_dock_relax_ns']=200.;w.membership=None
    events=[];w.event=lambda kind,**details:events.append((kind,details))
    w.merge_bond_clusters=lambda:Assembly.merge_bond_clusters(w)
    # One bad pair beyond the original six must prevent docking.
    w.xyz[1,23,2]+=1.
    Assembly.detect_docking(w);w.t_ps=10000.;Assembly.detect_docking(w)
    assert not w.bonds
    w.xyz[1,23,2]-=1.
    Assembly.detect_docking(w);w.t_ps=20000.;Assembly.detect_docking(w)
    assert w.bonds=={(0,'R',1,'L')}
    assert len(w.clusters)==1 and w.clusters[0].members==(0,1)
    row=next(iter(w.post_dock_relaxation.values()))
    assert row['until_ps']==220000. and row['started_ps']==20000.
    assert Assembly.relaxation_pending(w,(0,1))
    w.t_ps=220000.
    assert not Assembly.relaxation_pending(w,(0,1))
    assert sum(kind=='docked' for kind,_ in events)==1


def test_explicit_restart_rejects_changed_dynamics_before_cuda(monkeypatch,tmp_path):
    from FMBD.assembly import campaign
    model=tmp_path/'model.pkl';model.write_bytes(b'identity only')
    ports,p,c=topology()
    saved=dict(config=dict(model=str(model),ports=ports,dynamics_signature='original'))
    monkeypatch.setattr(campaign,'_load_checkpoint',lambda path:saved)
    monkeypatch.setattr(campaign,'initialize_campaign_cuda',lambda **kw:pytest.fail('Unexpected CUDA setup'))
    with pytest.raises(ValueError,match='physical/policy'):
        campaign.AcceleratedAssemblySimulation(model,tmp_path/'out',ports=ports,
            dynamics_signature='changed',checkpoint=tmp_path/'restart.pt',
            interaction_parameters=p,docking_criteria=c)
