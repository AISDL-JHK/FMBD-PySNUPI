"""Default coarse mmCIF, scalable topology and native-coordinate preservation."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from FMBD import (Body,BodyModel,BodyState,FMBDSystem,Simulation,PiecewiseProtocol,
    OverdampedFMBDIntegrator,MMCIFTopologyWriter,PSFTopologyWriter,PDBTopologyWriter,
    InterBodyBond,write_vmd_loader)
from FMBD.observer.structure import write_mmcif,write_psf


def body(n=2,offset=0.,topology=None):
    return SimpleNamespace(model=SimpleNamespace(n_node=n,metadata={} if topology is None else {'snupy_topology':topology},
        connectivity=np.array([[0,n-1]],dtype=np.int64) if n>1 else np.empty((0,2),int)),
        reconstruction=SimpleNamespace(x=torch.full((n,3),float(offset),dtype=torch.float64)))


def atoms(path):
    return [line.split() for line in path.read_text().splitlines() if line.startswith('ATOM ')]


def test_coarse_mmcif_units_labels_box_bonds_and_loader(tmp_path):
    system=SimpleNamespace(bodies={'u42':body(offset=.34),'u2':body(offset=1.)})
    link=InterBodyBond('u42',1,'u2',0)
    destination=tmp_path/'system.cif'
    MMCIFTopologyWriter(destination,[link],body_ids={'u42':42,'u2':2}).on_start(
        SimpleNamespace(system=system),SimpleNamespace(environment={'box_nm':[100.,200.,300.]}))
    rows=atoms(destination)
    assert [row[1] for row in rows]==['1','2','3','4']
    assert [row[6] for row in rows]==['42','42','2','2']
    np.testing.assert_allclose(np.array(rows[0][10:13],float),3.4)
    text=destination.read_text()
    assert '_cell.length_b 2000.00000000' in text
    assert '_fmbd_bond.node_id_1' in text and '\n2 3\n' in text
    assert (tmp_path/'system.psf').is_file() and (tmp_path/'load_vmd.tcl').is_file()
    np.testing.assert_allclose(system.bodies['u42'].reconstruction.x.numpy(),.34)


def test_large_coarse_ids_and_psf_connectivity(tmp_path):
    n=50001
    system=SimpleNamespace(bodies={'a':body(n),'b':body(n,1.)})
    link=InterBodyBond('a',n-1,'b',n-1)
    write_mmcif(system,tmp_path/'large.cif',inter_body_bonds=[link])
    rows=atoms(tmp_path/'large.cif')
    assert len(rows)==100002 and rows[-1][1]=='100002'
    assert rows[-1][6]=='1'
    write_psf(system,tmp_path/'large.psf',inter_body_bonds=[link])
    mda=pytest.importorskip('MDAnalysis')
    universe=mda.Universe(str(tmp_path/'large.psf'),to_guess=())
    assert len(universe.atoms)==100002 and len(universe.bonds)==3
    assert list(universe.segments.segids)==['0','1']
    assert np.any(np.all(universe.bonds.indices==np.array([n-1,2*n-1]),axis=1))


@pytest.mark.parametrize('mapping',[{}, {'a':0}, {'a':0,'b':0}, {'a':-1,'b':2}, {'a':True,'b':2}])
def test_bad_identity_does_not_overwrite_existing_output(tmp_path,mapping):
    destination=tmp_path/'system.cif';destination.write_text('retain existing structure')
    sim=SimpleNamespace(system=SimpleNamespace(bodies={'a':body(),'b':body()}))
    with pytest.raises(ValueError,match='body_ids'):
        MMCIFTopologyWriter(destination,body_ids=mapping).on_start(sim,None)
    assert destination.read_text()=='retain existing structure'


def test_large_mmcif_body_ids_can_omit_psf(tmp_path):
    sim=SimpleNamespace(system=SimpleNamespace(bodies={'a':body()}))
    MMCIFTopologyWriter(tmp_path/'large_id.cif',body_ids={'a':10**8},psf_companion=False).on_start(sim,None)
    assert atoms(tmp_path/'large_id.cif')[0][6]=='100000000'
    with pytest.raises(ValueError,match='seven'):
        PSFTopologyWriter(tmp_path/'no.psf',body_ids={'a':10**8}).on_start(sim,None)
    assert not (tmp_path/'no.psf').exists()


def test_snupy_sequence_residue_and_helix_annotations_are_retained(tmp_path):
    topology=dict(seq_node=np.array(['A','T','G']),helix_id=np.array([7,7,1001]),
        resid=np.array([101,102,103]),etbr_flag=np.array([False,True,False]),
        dox_flag=np.array([False,False,True]),chain_id='A',atom_name='P',element='P')
    system=SimpleNamespace(bodies={'arc':body(3,topology=topology)})
    write_mmcif(system,tmp_path/'mapped.cif')
    rows=atoms(tmp_path/'mapped.cif')
    assert [r[5] for r in rows]==['A','ET','DO']
    assert [r[16] for r in rows]==['101','102','103']
    assert '_fmbd_node.helix_id\n1 7\n2 7\n3 1001\n' in (tmp_path/'mapped.cif').read_text()


def test_legacy_pdb_limit_is_rejected_before_writing(tmp_path):
    destination=tmp_path/'legacy.pdb';destination.write_text('retain')
    sim=SimpleNamespace(system=SimpleNamespace(bodies={'large':body(100000)}))
    with pytest.raises(ValueError,match='MMCIFTopologyWriter'):
        PDBTopologyWriter(destination).on_start(sim,None)
    assert destination.read_text()=='retain'


def point_model():
    dtype=torch.float64
    empty=torch.empty((0,0),dtype=dtype);z=torch.eye(6,dtype=dtype)*1.e6
    return BodyModel(name='point',X=torch.zeros((1,3),dtype=dtype),Q0=torch.eye(3,dtype=dtype)[None],
        phi=torch.empty((6,0),dtype=dtype),phi_pos=torch.empty((1,3,0),dtype=dtype),
        phi_rot=torch.empty((1,3,0),dtype=dtype),K=empty,Gamma=empty,mu=empty,S=empty,Bq=empty,
        Z_rigid=z,mu_rigid=torch.linalg.inv(z),S_rigid=torch.linalg.cholesky(2*.013806504*300*z),
        rigid_reference_center=torch.zeros(3,dtype=dtype),connectivity=np.empty((0,2),int))


def simulation(output=None,observers=()):
    model=point_model();system=FMBDSystem()
    system.add_body('node',Body(model,BodyState.at_reference(model)))
    return Simulation(system,PiecewiseProtocol('Mg_mM',[(20.,2)],dt=5.),
        OverdampedFMBDIntegrator(5.,generator=torch.Generator().manual_seed(17)),
        observers=list(observers),output_dir=output)


def test_default_simulation_outputs_mmcif_and_preserves_dynamics(tmp_path):
    default=simulation(tmp_path/'out');reference=simulation()
    default.run(2);reference.run(2)
    assert (tmp_path/'out/system.cif').is_file() and (tmp_path/'out/system.psf').is_file()
    assert (tmp_path/'out/load_vmd.tcl').is_file() and not (tmp_path/'out/system.pdb').exists()
    for key in ['q','R','c']:
        assert torch.equal(getattr(default.system.bodies['node'].state,key),getattr(reference.system.bodies['node'].state,key))
    assert torch.equal(default.integrator.generator.get_state(),reference.integrator.generator.get_state())


def test_explicit_pdb_observer_remains_an_opt_in(tmp_path):
    sim=simulation(tmp_path,observers=[PDBTopologyWriter(tmp_path/'chosen.pdb')])
    sim.initialize();sim.finish()
    assert (tmp_path/'chosen.pdb').is_file() and not (tmp_path/'system.cif').exists()


def test_custom_vmd_loader_is_preserved(tmp_path):
    script=tmp_path/'load_vmd.tcl';script.write_text('# custom loader')
    with pytest.warns(RuntimeWarning,match='retained'):write_vmd_loader(script)
    assert script.read_text()=='# custom loader'
