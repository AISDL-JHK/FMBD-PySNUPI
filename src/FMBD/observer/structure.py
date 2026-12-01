"""Scalable coarse structure output: standard-unit mmCIF and VMD PSF.

One coordinate record represents one reconstructed FE node. This module never
reconstructs chemical atoms or changes the simulation's native nm coordinates.
"""
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .trajectory import InterBodyBond, _combined_bonds, _snupy_topology


def _body_ids(system, supplied=None):
    names=tuple(system.bodies)
    supplied={n:i for i,n in enumerate(names)} if supplied is None else supplied
    if set(supplied)!=set(names):
        raise ValueError('body_ids must contain exactly the registered body names')
    if any(isinstance(v,bool) or not isinstance(v,Integral) or v<0 for v in supplied.values()):
        raise ValueError('body_ids must be nonnegative integers')
    result={n:int(supplied[n]) for n in names}
    if len(set(result.values()))!=len(result):
        raise ValueError('body_ids must be unique')
    return result


def _validate(system, body_ids, links, *, psf=False):
    ids=_body_ids(system,body_ids)
    if psf and any(len(str(v))>7 for v in ids.values()):
        raise ValueError('VMD NAMD PSF segment labels support at most seven characters; disable the PSF companion for larger IDs')
    for body in system.bodies.values():
        if body.reconstruction is None:
            raise RuntimeError('system must be reconstructed before structure output')
        xyz=body.reconstruction.x.detach().cpu().numpy()
        if xyz.shape!=(body.model.n_node,3) or not np.isfinite(xyz).all():
            raise ValueError('structure coordinates must be finite (nodes,3) arrays')
        _snupy_topology(body)
    return ids,_combined_bonds(system,links)


def _token(value):
    value=str(value)
    if '\n' in value or '\r' in value:
        raise ValueError('VMD-compatible mmCIF metadata must not contain newlines')
    if not value or any(c.isspace() for c in value) or value[0] in '#_;\'"' or value.lower().startswith(('data_','save_','loop_','stop_','global_')):
        if "'" not in value:return "'"+value+"'"
        if '"' not in value:return '"'+value+'"'
        raise ValueError('Cannot quote metadata containing both quote characters for the VMD reader')
    return value


def _records(system, ids):
    for name,body in system.bodies.items():
        topology=_snupy_topology(body)
        for i,xyz in enumerate(body.reconstruction.x.detach().cpu().numpy()):
            if topology is None:
                resid,comp,atom,element=i+1,name[:3].upper().ljust(3,'X'),'N','N'
            else:
                comp='ET' if topology['etbr_flag'][i] else ('DO' if topology['dox_flag'][i] else str(topology['seq_node'][i]))
                resid,atom,element=int(topology['resid'][i]),topology['atom_name'],topology['element']
            yield ids[name],i+1,resid,comp,atom,element,xyz


def write_psf(system, destination, *, inter_body_bonds=(), body_ids=None):
    """Write NAMD PSF connectivity; charge=0/mass=1 are visualization placeholders.

    Body IDs are numeric segment names. Node order and 1-based bond references
    match the concatenated reconstructed body order used by DCD output.
    """
    ids,bonds=_validate(system,body_ids,inter_body_bonds,psf=True)
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    count=sum(b.model.n_node for b in system.bodies.values())
    with destination.open('w',encoding='utf-8',newline='\n') as stream:
        stream.write('PSF NAMD\n\n       1 !NTITLE\n REMARKS FMBD coarse FE topology; visualization charge=0 mass=1\n\n')
        stream.write(f'{count:10d} !NATOM\n')
        for serial,row in enumerate(_records(system,ids),1):
            body_id,local,resid,comp,atom,element,xyz=row
            # VMD checks a 50-character minimum even for NAMD's tokenized format.
            stream.write(f'{serial:10d} {body_id:<7d} {resid:<10d} {comp[:3]:<7s} {atom:<7s} '
                         f'{"N":<7s} {0.:14.6f} {1.:14.6f} {0:8d}\n')
        stream.write(f'\n{len(bonds):10d} !NBOND: bonds\n')
        for start in range(0,len(bonds),4):
            stream.write(' '.join(str(int(v)+1) for v in bonds[start:start+4].ravel())+'\n')
        for section in ['NTHETA: angles','NPHI: dihedrals','NIMPHI: impropers','NDON: donors','NACC: acceptors']:
            stream.write(f'\n         0 !{section}\n')
    return destination


def write_mmcif(system, destination, *, inter_body_bonds=(), body_ids=None, box_nm=None):
    """Write one FE node per atom_site record, with Cartn coordinates in Angstrom.

    Native FE links are retained in a custom ``_fmbd_bond`` category. A PSF
    companion supplies explicit bonds to VMD, whose pdbx plugin reads coordinates.
    This is a coarse visualization archive, not an atomistic chemical model.
    """
    ids,bonds=_validate(system,body_ids,inter_body_bonds)
    for name in system.bodies:_token(name)
    box=None
    if box_nm is not None:
        if hasattr(box_nm,'detach'):box_nm=box_nm.detach().cpu().numpy()
        box=np.asarray(box_nm,dtype=float)
        if box.ndim==0:box=np.repeat(box,3)
        if box.shape!=(3,) or not np.isfinite(box).all() or np.any(box<=0):
            raise ValueError('box_nm must be a positive scalar or three lengths')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',encoding='utf-8',newline='\n') as stream:
        stream.write("data_fmbd_coarse\n#\n_struct.title 'FMBD coarse finite-element nodes; not atomistic DNA'\n")
        stream.write('_fmbd_metadata.representation coarse_FE_nodes\n_fmbd_metadata.internal_coordinate_unit nm\n')
        stream.write('_fmbd_metadata.atom_site_coordinate_unit angstrom\n_fmbd_metadata.nm_to_atom_site_scale 10\n')
        if box is not None:
            for key,length in zip('abc',box):stream.write(f'_cell.length_{key} {10*length:.8f}\n')
            for key in ['alpha','beta','gamma']:stream.write(f'_cell.angle_{key} 90\n')
        columns=['group_PDB','id','type_symbol','label_atom_id','label_alt_id','label_comp_id',
            'label_asym_id','label_entity_id','label_seq_id','pdbx_PDB_ins_code','Cartn_x','Cartn_y','Cartn_z',
            'occupancy','B_iso_or_equiv','pdbx_formal_charge','auth_seq_id','auth_comp_id','auth_asym_id',
            'auth_atom_id','pdbx_PDB_model_num']
        stream.write('#\nloop_\n'+''.join('_atom_site.'+c+'\n' for c in columns))
        for serial,row in enumerate(_records(system,ids),1):
            body_id,local,resid,comp,atom,element,xyz=row
            x,y,z=10*xyz
            comp,atom,element=map(_token,(comp,atom,element))
            stream.write(f'ATOM {serial} {element} {atom} . {comp} {body_id} 1 {local} ? '
                         f'{x:.8f} {y:.8f} {z:.8f} 1.0 0.0 ? {resid} {comp} {body_id} {atom} 1\n')
        stream.write('#\nloop_\n_fmbd_body.id\n_fmbd_body.name\n_fmbd_body.first_node_1based\n_fmbd_body.last_node_1based\n')
        first=1
        for name,body in system.bodies.items():
            stream.write(f'{ids[name]} {_token(name)} {first} {first+body.model.n_node-1}\n')
            first+=body.model.n_node
        topologies={name:_snupy_topology(body) for name,body in system.bodies.items()}
        if any(value is not None for value in topologies.values()):
            stream.write('#\nloop_\n_fmbd_node.node_id\n_fmbd_node.helix_id\n')
            first=1
            for name,body in system.bodies.items():
                topology=topologies[name]
                if topology is not None:
                    for index,helix in enumerate(topology['helix_id']):
                        stream.write(f'{first+index} {int(helix)}\n')
                first+=body.model.n_node
        if len(bonds):
            stream.write('#\nloop_\n_fmbd_bond.node_id_1\n_fmbd_bond.node_id_2\n')
            for a,b in bonds:stream.write(f'{int(a)+1} {int(b)+1}\n')
        stream.write('#\n')
    return destination


@dataclass
class PSFTopologyWriter:
    """Explicit coarse PSF observer; positions/energies are never modified."""
    path: str | Path
    inter_body_bonds: Sequence[InterBodyBond] = field(default_factory=tuple)
    body_ids: Mapping[str,int] | None = field(default=None,kw_only=True)

    def on_start(self,simulation:Any,context:Any):
        write_psf(simulation.system,self.path,inter_body_bonds=self.inter_body_bonds,body_ids=self.body_ids)
    def on_step(self,simulation,result):pass
    def on_finish(self,simulation):pass


@dataclass
class MMCIFTopologyWriter:
    """Default scalable coarse structure observer: mmCIF + PSF + VMD loader.

    mmCIF coordinates use Angstrom (10 times native nm). DCD remains native nm;
    ``load_vmd.tcl`` reconciles both coordinates and PBC cell lengths. Numeric
    body labels stay stable across docking and subset exports. Disable the PSF
    companion for IDs beyond VMD's seven-character segment-label capacity.
    """
    path: str | Path
    inter_body_bonds: Sequence[InterBodyBond] = field(default_factory=tuple)
    body_ids: Mapping[str,int] | None = field(default=None,kw_only=True)
    psf_companion: bool = field(default=True,kw_only=True)
    vmd_loader: bool = field(default=True,kw_only=True)

    def on_start(self,simulation:Any,context:Any):
        destination=Path(self.path)
        if destination.suffix.lower() not in ('.cif','.mmcif'):
            raise ValueError('MMCIFTopologyWriter path must end with .cif or .mmcif')
        _validate(simulation.system,self.body_ids,self.inter_body_bonds,psf=self.psf_companion)
        box=getattr(context,'environment',{}).get('box_nm')
        write_mmcif(simulation.system,destination,inter_body_bonds=self.inter_body_bonds,
                    body_ids=self.body_ids,box_nm=box)
        if self.psf_companion:
            write_psf(simulation.system,destination.with_suffix('.psf'),
                      inter_body_bonds=self.inter_body_bonds,body_ids=self.body_ids)
        if self.vmd_loader:
            from .vmd import write_vmd_loader
            write_vmd_loader(destination.parent/'load_vmd.tcl')
    def on_step(self,simulation,result):pass
    def on_finish(self,simulation):pass
