"""Optional CUDA PySNUPI finite-element internal forces in an FMBD modal chart.

This is actual nonlinear FE assembly with a fixed intrabody Soft-DH pair
domain, not a fitted surrogate or a change to the exported affine basis.
PySNUPI and CuPy are imported only when the adapter is explicitly constructed.
There is no CPU or linear fallback. All bodies in a force batch are independent
copies of the validated FE model; interbody interactions remain FMBD's concern.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from ._pysnupi_kernels import CUDA_SOURCE, KERNEL_NAMES


def _file_hash(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(value) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _json_value(value):
    if isinstance(value,dict):
        return {str(key):_json_value(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    return str(value)


def _incidence(dofs, count):
    flat=np.asarray(dofs,dtype=np.int64).ravel()
    order=np.argsort(flat,kind='stable').astype(np.int64,copy=False)
    pointers=np.concatenate((np.zeros(1,dtype=np.int64),
                             np.cumsum(np.bincount(flat,minlength=count),dtype=np.int64)))
    return pointers,order


class PySNUPIFixedPairInternalForce:
    """Batched nonlinear FE restoring force for one explicitly matched BodyModel.

    Parameters are source artifacts, not the live assembly's interbody force
    parameters. ``fixed_pairs=None`` uses the static artifact's saved active
    Soft-DH pairs. ``pair_cutoff_nm`` instead selects that domain once at the
    reference geometry; explicit ``fixed_pairs`` overrides either selection.
    Pair orientation and duplicate entries are canonicalized once. The original
    dynamic radial cutoff, soft core and force switch are retained thereafter.

    The benchmark's residual convention is preserved: the raw reference nodal
    internal force f0 is subtracted *before* J_left(theta).T and Phi.T. A general
    spatial moment residual does not define a conservative chart correction;
    this adapter consequently provides no ``energy_batch`` and never reports
    ``0.5*q.dot(force)`` as nonlinear strain energy.

    CUDA float64 is required. A force call checks geometry once by default.
    With ``check_geometry=False``, flags remain sticky and the caller MUST call
    ``check_errors()`` before accepting a step or batch. ``reset_errors()`` is
    for beginning a new checked attempt after inspecting/recovering an error;
    calling it before checking would discard the evidence of that error.
    """

    def __init__(self, fmbd_path, static_path, *, device=0, fixed_pairs=None,
                 pair_cutoff_nm=None, check_geometry=True):
        self.fmbd_path=Path(fmbd_path).expanduser().resolve()
        self.static_path=Path(static_path).expanduser().resolve()
        # Match PySNUPI load_static_result's supported directory/result-file
        # aliases, while hashing the executable archive rather than a directory.
        if self.static_path.is_dir():
            self.static_path=self.static_path/'static_state.pysnupi.h5'
        elif self.static_path.name=='static_results.h5':
            self.static_path=self.static_path.with_name('static_state.pysnupi.h5')
        if isinstance(device,int):
            self.device=int(device)
        else:
            selected=torch.device(device)
            if selected.type!='cuda':
                raise ValueError('PySNUPIFixedPairInternalForce requires a CUDA device')
            self.device=torch.cuda.current_device() if selected.index is None else int(selected.index)
        if self.device<0:
            raise ValueError('CUDA device index must be nonnegative')
        self.check_geometry=bool(check_geometry)
        self._lock=threading.RLock()
        self._workspaces={}
        self._validated_models={}
        self._torch_basis=None
        try:
            import cupy as cp
            from pysnupi import load_static_result
            from pysnupi.gpu.mechanics import GPUMechanics
            from pysnupi.gpu._mechanics_kernels import source_for_dtype
            from pysnupi.mechanics.axial_spring import axial_mask
        except ImportError as exc:
            raise ImportError('The nonlinear FE adapter requires the optional PySNUPI and CuPy CUDA dependencies') from exc
        self.cp=cp
        with self.fmbd_path.open('rb') as stream:
            self.export=pickle.load(stream)
        if self.export.get('schema')!='snupy.mor_fmbd_input':
            raise ValueError('Expected a snupy.mor_fmbd_input FMBD_data artifact')
        self.model,self.equilibrium=load_static_result(self.static_path)
        self.ref=self.equilibrium.state
        self.soft=self.equilibrium.soft_debye_huckel
        self.n_nodes=int(self.model.node_count)
        self.n_elements=int(self.model.element_count)
        self._basis_host=np.ascontiguousarray(self.export['phi'],dtype=np.float64)
        if self._basis_host.ndim!=2 or self._basis_host.shape[0]!=6*self.n_nodes:
            raise ValueError('FE reference and exported basis have different node counts')
        self.n_modes=int(self._basis_host.shape[1])
        if self.n_nodes<1 or self.n_elements<1 or self.n_modes<1:
            raise ValueError('The FE model and exported basis must be nonempty')
        if not np.isfinite(self._basis_host).all():
            raise ValueError('The exported modal basis must be finite')
        if self.export.get('source_model_id')!=self.model.model_id:
            raise ValueError('FE/static and FMBD export source_model_id differ')
        self._connectivity_host=np.ascontiguousarray(self.model.connectivity,dtype=np.int64)
        if not np.array_equal(self.export['e_conn'],self._connectivity_host):
            raise ValueError('FE/static and FMBD export node/element mappings differ')
        initial=np.asarray(self.export['init_node'],dtype=np.float64)
        if initial.shape[0]!=self.n_nodes or initial.ndim!=2 or initial.shape[1]<6:
            raise ValueError('Invalid FMBD reference node array')
        if not np.allclose(initial[:,:3],self.ref.positions,rtol=1e-12,atol=1e-11):
            raise ValueError('FE/static and FMBD export reference positions differ')
        if not np.allclose(self.export['init_tr'],self.ref.element_endpoint_triads,rtol=1e-12,atol=1e-11):
            raise ValueError('FE/static and FMBD export reference endpoint frames differ')
        if float(self.ref.stacking_scale)!=0.:
            raise ValueError('This force-only adapter requires stacking_scale=0')
        amplitude=float(self.model.electrostatics.amplitude)
        scale=float(self.ref.electrostatic_scale)
        if self.soft is None and amplitude!=0. and scale!=0.:
            raise ValueError('Nonzero intrabody electrostatics require a Soft-DH static source')
        self.fixed_pairs_host,pair_source=self._select_pairs(fixed_pairs,pair_cutoff_nm)
        self.fixed_pairs_host.setflags(write=False)
        self._element_types_host=np.asarray(self.model.element_types,dtype=np.int64).copy()
        self._element_types_host[np.asarray(axial_mask(self.model),dtype=bool)]=22
        self._properties_host=np.ascontiguousarray(self.ref.effective_element_properties,dtype=np.float64)
        ss=self.model.single_strand
        self._ss_indices_host=np.ascontiguousarray(ss.element_indices,dtype=np.int64)
        self._ss_parameters_host=np.column_stack((ss.contour_lengths,ss.axial_rigidity_low,
                                                  ss.axial_rigidity_high,ss.axial_transition_slopes)).astype(np.float64)
        if self.soft is None:
            self._soft_parameters=(np.float64(0),np.float64(1),np.float64(0),np.float64(1),np.float64(0))
            self._zero_interaction=np.int32(1)
        else:
            values=(amplitude,float(self.model.electrostatics.debye_length),scale,
                    float(self.soft.switch_on),float(self.soft.cutoff),float(self.soft.soft_core_radius))
            if not all(math.isfinite(value) for value in values):
                raise ValueError('Soft-DH parameters must be finite')
            amp,debye,sc,switch,cutoff,core=values
            if debye<=0 or not 0<=switch<cutoff or core<0:
                raise ValueError('Invalid Soft-DH radial parameters')
            self._soft_parameters=tuple(np.float64(value) for value in (amp*sc,debye,switch,cutoff,core))
            self._zero_interaction=np.int32(amp==0. or sc==0.)
        with cp.cuda.Device(self.device):
            self.basis=cp.asarray(self._basis_host)
            self._basis_transpose=self.basis.T
            self._positions0=cp.asarray(np.ascontiguousarray(self.ref.positions,dtype=np.float64))
            self._triads0=cp.asarray(np.ascontiguousarray(self.ref.element_endpoint_triads,dtype=np.float64))
            self._ss_indices=cp.asarray(self._ss_indices_host)
            self._ss_parameters=cp.asarray(np.ascontiguousarray(self._ss_parameters_host))
            # Reuse the exact installed PySNUPI force-only kernels, not a
            # rewritten beam law or a block-diagonal tangent assembly.
            self._mechanics=GPUMechanics(self.model,device=self.device,dtype=np.float64)
            self._beam_force=self._mechanics._beam_force
            self._beam_gather=self._mechanics._gather
            self._skip=cp.zeros(1,dtype=cp.int32)
            self._module=cp.RawModule(code=CUDA_SOURCE,options=('--std=c++11','--fmad=false'),
                                      name_expressions=KERNEL_NAMES)
            self._kernels={name:self._module.get_function(name) for name in KERNEL_NAMES}
            stream=int(cp.cuda.get_current_stream().ptr)
            workspace=self._workspace(1,stream)
            q0=cp.zeros((1,self.n_modes),dtype=cp.float64)
            self._f0=self._evaluate_cuda(q0,workspace,subtract=False,project=False).reshape(self.n_nodes,6).copy()
            self._raise_geometry_error(int(workspace.error.item()))
            # Static uploads and f0 are subsequently read from arbitrary Torch
            # streams. Initialization is synchronized once, never per body.
            cp.cuda.get_current_stream().synchronize()
        signature=dict(
            adapter='PySNUPIFixedPairInternalForce',version=1,dtype='float64',
            fmbd_sha256=_file_hash(self.fmbd_path),static_sha256=_file_hash(self.static_path),
            source_model_id=str(self.model.model_id),basis_sha256=_array_hash(self._basis_host),
            fixed_pair_sha256=_array_hash(self.fixed_pairs_host),fixed_pair_count=len(self.fixed_pairs_host),
            node_count=self.n_nodes,element_count=self.n_elements,mode_count=self.n_modes,
            electrostatic_settings=None if self.soft is None else _json_value(asdict(self.soft)),
            electrostatic_amplitude=amplitude,electrostatic_scale=scale,
            electrostatic_debye_length=float(self.model.electrostatics.debye_length),
            reference_residual_policy='subtract_spatial_nodal_f0_before_SO3_pullback',
            projection_algorithm='CuPy_GEMV_B1_Torch_shared_basis_bmm_Bgt1',
            reconstruction_algorithm='cached_U_or_CuPy_GEMV_B1_Torch_shared_basis_bmm_Bgt1',
            mechanics_kernel_sha256=hashlib.sha256(source_for_dtype(np.dtype(np.float64)).encode()).hexdigest(),
            adapter_kernel_sha256=hashlib.sha256(CUDA_SOURCE.encode()).hexdigest(),
        )
        self._signature=_json_value(signature)
        # Descriptive metadata may be annotated by a caller; keep nested
        # dictionaries independent of the physical restart identity.
        self.metadata=dict(json.loads(json.dumps(self._signature)),fmbd_path=str(self.fmbd_path),static_path=str(self.static_path),
                           fixed_pair_source=pair_source,pair_selection_online=False,
                           batch_strategy='replicated body-offset FE topology; one beam launch; shared-basis batched GEMV',
                           workspace_cache='body count and current Torch CUDA stream',
                           geometry_checks=self.check_geometry,energy_available=False,
                           units='nm, pN, ps, pN nm, rad',
                           sign='force_batch returns negative modal internal gradient',
                           basis='unchanged affine exported phi',
                           check_geometry_disabled_requires_explicit_check_errors=True)

    def _select_pairs(self, fixed_pairs, pair_cutoff_nm):
        if fixed_pairs is not None:
            pairs=np.asarray(fixed_pairs)
            source='caller-supplied fixed pair list'
        elif self.soft is None:
            pairs=np.empty((0,2),dtype=np.int64)
            source='no Soft-DH'
        elif pair_cutoff_nm is None:
            pairs=np.asarray(self.equilibrium.active_soft_debye_huckel_pairs)
            source='saved static reference active Soft-DH pairs'
        else:
            radius=float(pair_cutoff_nm)
            if not math.isfinite(radius) or radius<=0:
                raise ValueError('pair_cutoff_nm must be finite and positive')
            from pysnupi.soft_debye_huckel import build_pair_definition,selector_model
            from pysnupi.mechanics.electrostatics import select_pairs
            domain=build_pair_definition(self.model,self.ref,self.soft.pair_strategy,native_cutoff=self.soft.native_cutoff)
            pairs=select_pairs(selector_model(self.model,domain,cutoff=radius),self.ref.positions)
            source='CPU reference selection, once before integration'
        if pairs.size==0:
            pairs=np.empty((0,2),dtype=np.int64)
        if pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype.kind not in 'iu':
            raise ValueError('fixed_pairs must have integer shape (P,2)')
        if np.any(pairs<0) or np.any(pairs>=self.n_nodes) or np.any(pairs[:,0]==pairs[:,1]):
            raise ValueError('fixed_pairs contain invalid node indices')
        if self.soft is None and len(pairs):
            raise ValueError('fixed_pairs require a Soft-DH static source')
        return np.ascontiguousarray(np.unique(np.sort(pairs,axis=1),axis=0),dtype=np.int64),source

    def validate_model(self, model) -> None:
        """Reject a changed basis, reference, precision, device or residual POD."""
        with self._lock:
            signature=self._model_signature(model)
            cached=self._validated_models.get(id(model))
            if signature is not None and cached is not None and cached[0] is model and cached[1]==signature:
                return
            if model.n_node!=self.n_nodes or model.n_mode!=self.n_modes:
                raise ValueError('BodyModel node/mode counts do not match the FE export')
            if model.n_respod_mode:
                raise ValueError('The nonlinear FE adapter does not support residual POD coordinates')
            for name in ('phi','X','Q0'):
                value=getattr(model,name)
                self._validate_tensor(value,name)
            phi=model.phi.detach().cpu().numpy()
            if phi.shape!=self._basis_host.shape or not np.array_equal(phi,self._basis_host):
                raise ValueError('BodyModel phi is not the unchanged FE export basis')
            if not np.allclose(model.X.detach().cpu().numpy(),self.ref.positions,rtol=1e-12,atol=1e-11):
                raise ValueError('BodyModel reference positions differ from the FE source')
            from scipy.spatial.transform import Rotation
            expected=Rotation.from_rotvec(np.asarray(self.export['init_node'])[:,3:6]).as_matrix()
            if not np.allclose(model.Q0.detach().cpu().numpy(),expected,rtol=1e-12,atol=1e-12):
                raise ValueError('BodyModel reference node frames differ from the FE export')
            if signature is not None:
                self._validated_models[id(model)]=(model,signature)

    @staticmethod
    def _model_signature(model):
        values=[]
        for name in ('phi','X','Q0'):
            tensor=getattr(model,name)
            if not isinstance(tensor,torch.Tensor):
                return None
            try:
                version=tensor._version
            except RuntimeError:
                # Inference tensors have no mutation counter: validate their
                # actual values instead of indefinitely trusting object id.
                return None
            values.append((id(tensor),version,tuple(tensor.shape),str(tensor.device),
                           str(tensor.dtype),tensor.requires_grad))
        return (model.n_node,model.n_mode,model.n_respod_mode,tuple(values))

    def restart_signature(self) -> dict[str,Any]:
        """Return a deterministic JSON-compatible identity without mutable caches."""
        return json.loads(json.dumps(self._signature,sort_keys=True,allow_nan=False))

    def _validate_tensor(self, value, name):
        if not isinstance(value,torch.Tensor):
            raise TypeError(f'{name} must be a Torch tensor')
        if value.device.type!='cuda' or value.device.index!=self.device or value.dtype!=torch.float64:
            raise ValueError(f'{name} must be float64 on cuda:{self.device}; no fallback is provided')
        if value.requires_grad:
            raise ValueError('The PySNUPI force callback does not support autograd tensors')

    def _workspace(self, bodies, stream):
        key=(int(bodies),int(stream))
        cached=self._workspaces.get(key)
        if cached is not None:
            return cached
        cp=self.cp;n=self.n_nodes;e=self.n_elements;b=int(bodies);ndof=6*n
        if b<1 or max(b*n,b*e,b*len(self.fixed_pairs_host))>=2**31:
            raise ValueError('Invalid or excessively large FE batch')
        connectivity=(self._connectivity_host[None,:,:]+np.arange(b,dtype=np.int64)[:,None,None]*n).reshape(-1,2)
        dofs=(6*connectivity[:,:,None]+np.arange(6,dtype=np.int64)).reshape(-1,12)
        beam_ptr,beam_order=_incidence(dofs,b*ndof)
        pairs=(self.fixed_pairs_host[None,:,:]+np.arange(b,dtype=np.int64)[:,None,None]*n).reshape(-1,2)
        pair_ptr,pair_order=_incidence(pairs,b*n)
        workspace=SimpleNamespace(
            bodies=b,stream=int(stream),connectivity=cp.asarray(np.ascontiguousarray(connectivity)),
            element_types=cp.asarray(np.tile(self._element_types_host,b)),
            properties=cp.asarray(np.tile(self._properties_host,(b,1))),
            beam_ptr=cp.asarray(beam_ptr),beam_order=cp.asarray(beam_order),
            pairs=cp.asarray(np.ascontiguousarray(pairs)),pair_ptr=cp.asarray(pair_ptr),pair_order=cp.asarray(pair_order),
            pair_count=len(pairs),pair_gradient=cp.empty((len(pairs),3),dtype=cp.float64),
            displacement=cp.empty((b,n,6),dtype=cp.float64),positions=cp.empty((b*n,3),dtype=cp.float64),
            endpoint_triads=cp.empty((b*e,2,3,3),dtype=cp.float64),
            element_force=cp.empty((b*e,12),dtype=cp.float64),
            mechanical=cp.empty((b*n,6),dtype=cp.float64),pull=cp.empty((b,ndof),dtype=cp.float64),
            modal=cp.empty((b,self.n_modes),dtype=cp.float64),error=cp.zeros(1,dtype=cp.int32),
            modal_torch=None,torch_views_ready=False,
        )
        workspace.displacement_flat=workspace.displacement.reshape(b,ndof)
        self._workspaces[key]=workspace
        return workspace

    @staticmethod
    def _launch(kernel,count,args):
        if count:
            kernel(((int(count)+127)//128,),(128,),args)

    def _torch_workspace_views(self,workspace):
        """Cache zero-copy views; called only on the active Torch CUDA stream."""
        if workspace.torch_views_ready:
            return
        if self._torch_basis is None:
            self._torch_basis=torch.utils.dlpack.from_dlpack(self.basis)
        b=workspace.bodies
        workspace.projection_basis_torch=self._torch_basis.T.expand(b,-1,-1)
        workspace.reconstruction_basis_torch=self._torch_basis.expand(b,-1,-1)
        workspace.pull_column_torch=torch.utils.dlpack.from_dlpack(workspace.pull).unsqueeze(-1)
        workspace.displacement_column_torch=torch.utils.dlpack.from_dlpack(workspace.displacement_flat).unsqueeze(-1)
        if workspace.modal_torch is None:
            workspace.modal_torch=torch.utils.dlpack.from_dlpack(workspace.modal)
        workspace.modal_column_torch=workspace.modal_torch.unsqueeze(-1)
        workspace.torch_views_ready=True

    def _evaluate_cuda(self,q,workspace,*,displacement=None,positions=None,subtract=True,project=True,
                       torch_backend=False,q_torch=None):
        cp=self.cp;w=workspace;b=w.bodies;n=self.n_nodes;e=self.n_elements
        if torch_backend:
            self._torch_workspace_views(w)
        if displacement is None:
            if torch_backend:
                torch.bmm(w.reconstruction_basis_torch,q_torch.unsqueeze(-1),
                          out=w.displacement_column_torch)
            else:
                cp.matmul(q,self._basis_transpose,out=w.displacement_flat)
            displacement=w.displacement
        if positions is None:
            self._launch(self._kernels['fmbd_positions'],3*b*n,
                         (self._positions0,displacement,np.int32(n),np.int32(b*n),w.positions))
            positions=w.positions
        self._launch(self._kernels['fmbd_endpoint_triads'],2*b*e,
                     (displacement,w.connectivity,self._triads0,np.int32(e),np.int32(b*e),w.endpoint_triads))
        ss_count=len(self._ss_indices_host)
        self._launch(self._kernels['fmbd_ss_rigidity'],b*ss_count,
                     (positions,w.connectivity,self._ss_indices,self._ss_parameters,np.int32(e),np.int32(ss_count),
                      np.int32(b*ss_count),w.properties,w.error))
        self._launch(self._beam_force,b*e,(positions,w.endpoint_triads,w.properties,w.connectivity,w.element_types,
                                          np.int32(b*e),w.error,w.element_force,self._skip))
        self._launch(self._beam_gather,b*6*n,(w.beam_ptr,w.beam_order,w.element_force,np.int32(b*6*n),np.int32(0),
                                            w.mechanical,w.error,self._skip))
        self._launch(self._kernels['fmbd_soft_dh_pairs'],w.pair_count,
                     (positions,w.pairs,np.int32(w.pair_count),*self._soft_parameters,self._zero_interaction,
                      w.error,w.pair_gradient))
        reference=self._f0 if subtract else w.mechanical
        self._launch(self._kernels['fmbd_gather_pullback'],b*n,
                     (displacement,w.mechanical,w.pair_ptr,w.pair_order,w.pair_gradient,reference,
                      np.int32(n),np.int32(b*n),np.int32(subtract),np.int32(project),w.error,w.pull))
        if not project:
            return w.pull
        if torch_backend:
            # A zero-stride shared basis avoids the unfavorable skinny-GEMM
            # layout of (B,6N) @ (6N,m) for these small body batches.
            torch.bmm(w.projection_basis_torch,w.pull_column_torch,out=w.modal_column_torch)
        else:
            cp.matmul(w.pull,self.basis,out=w.modal)
        return w.modal

    def _torch_batch(self,q,*,displacement=None,positions=None,negative):
        self._validate_tensor(q,'q')
        if q.ndim!=2 or q.shape[1]!=self.n_modes:
            raise ValueError(f'q must have shape (B,{self.n_modes})')
        b=int(q.shape[0])
        for name,value,shape in (('displacement',displacement,(b,self.n_nodes,6)),
                                 ('positions',positions,(b,self.n_nodes,3))):
            if value is not None:
                self._validate_tensor(value,name)
                if value.shape!=shape:
                    raise ValueError(f'{name} must have shape {shape}')
        if b==0:
            return torch.empty_like(q)
        with self._lock,torch.no_grad(),self.cp.cuda.Device(self.device):
            stream=int(torch.cuda.current_stream(self.device).cuda_stream)
            with self.cp.cuda.ExternalStream(stream):
                def view(value):
                    return self.cp.ascontiguousarray(self.cp.from_dlpack(value.detach()))
                workspace=self._workspace(b,stream)
                result=self._evaluate_cuda(None if b>1 else view(q),workspace,
                                          displacement=None if displacement is None else view(displacement),
                                          positions=None if positions is None else view(positions),
                                          torch_backend=b>1,q_torch=q)
                if self.check_geometry:
                    self._raise_geometry_error(int(workspace.error.item()))
                if workspace.modal_torch is None:
                    workspace.modal_torch=torch.utils.dlpack.from_dlpack(result)
                shared=workspace.modal_torch
                # A returned force must remain valid when this workspace is
                # reused by another force call (e.g. a midpoint integrator).
                return -shared if negative else shared.clone()

    def force_batch(self,q,*,displacement=None,positions=None):
        """Return fresh Torch (B,m) NEGATIVE internal restoring forces."""
        return self._torch_batch(q,displacement=displacement,positions=positions,negative=True)

    def internal_force_batch(self,q,*,displacement=None,positions=None):
        """Return fresh Torch (B,m) positive internal gradients for validation."""
        return self._torch_batch(q,displacement=displacement,positions=positions,negative=False)

    @staticmethod
    def _raise_geometry_error(error):
        for flag,message in ((1,'finite elements must have finite nonzero current length'),
                             (2,'element triads cannot be parallel to the element axis'),
                             (8,'stacking-connected nodes must be distinct in space'),
                             (16,'fixed Soft-DH pairs require finite nonzero separation'),
                             (32,'nonfinite FE displacement or nodal internal force')):
            if error&flag:
                raise ValueError(message)

    def check_errors(self) -> None:
        """Inspect sticky flags on every stream before accepting deferred work."""
        with self._lock,self.cp.cuda.Device(self.device):
            for workspace in self._workspaces.values():
                with self.cp.cuda.ExternalStream(workspace.stream):
                    self._raise_geometry_error(int(workspace.error.item()))

    def reset_errors(self) -> None:
        """Explicitly begin a fresh attempt, after checking any prior errors."""
        with self._lock,self.cp.cuda.Device(self.device):
            for workspace in self._workspaces.values():
                with self.cp.cuda.ExternalStream(workspace.stream):
                    workspace.error.fill(0)


__all__ = ['PySNUPIFixedPairInternalForce']
