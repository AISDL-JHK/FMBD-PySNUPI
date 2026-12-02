"""Opt-in CUDA graph execution of a fixed-topology linear-NMA simulation.

The graph owns no model approximation: it reuses the ordinary force and
Brownian integrator code. Topology/options/model/state changes invalidate the
plan, while all numerical state and RNG live in fixed GPU buffers. CPU work
is limited to replay, protocol/observer scheduling and boundary error checks.
"""
from __future__ import annotations

from dataclasses import asdict
import torch

from FMBD.simulation import StepResult


class CUDAGraphRunner:
    """Graph-safe many-body NMA Euler/midpoint Brownian execution.

    Currently accepts GPUCellPairInteraction or no interactions, CUDA FP64,
    at least two bodies, and an explicit CUDA generator. Unsupported physics
    fails explicitly rather than silently dropping forces/OU/nonlinearity.
    step() checks device errors each step; advance() amortizes the readback at
    a caller-chosen block boundary. Never checkpoint/publish before it returns.
    Do not call concurrently or mutate a system during advance().
    """
    def __init__(self,simulation,*,shared_basis=True,geometry_outputs=None):
        self.simulation=simulation
        self.graph=None
        self._key=None
        self.captures=0
        self.replays=0
        self.shared_basis=shared_basis
        # Optional caller-owned device buffers. State buffers remain the
        # BodyState tensors; these outputs bind the final position geometry.
        self.geometry_outputs=({} if geometry_outputs is None else
            {name:dict(row) for name,row in geometry_outputs.items()})

    def _validate_geometry_outputs(self):
        if not self.geometry_outputs:return
        bodies=self.simulation.system.bodies
        if set(self.geometry_outputs)!=set(bodies):
            raise ValueError('Geometry outputs must cover every graph body')
        occupied=[]
        for body in bodies.values():
            for value in [getattr(body.state,k) for k in ('q','R','c')]+[
                    getattr(body.model,k) for k in ('X','Q0','phi','K','mu','Bq','mu_rigid','S_rigid')]:
                if value.numel():
                    # Conservatively cover strided inputs as well; accepting
                    # overlapping output storage could corrupt force inputs.
                    span=1+sum((size-1)*stride for size,stride in zip(value.shape,value.stride()))
                    occupied.append((value.data_ptr(),value.data_ptr()+span*value.element_size()))
        for name,row in self.geometry_outputs.items():
            if set(row)!={'y','x'}:raise ValueError('Geometry outputs require exactly y and x buffers')
            model=bodies[name].model
            for value in row.values():
                if (not isinstance(value,torch.Tensor) or value.shape!=(model.n_node,3) or
                        value.device!=model.X.device or value.dtype!=model.X.dtype or
                        value.requires_grad or not value.is_contiguous()):
                    raise ValueError('Geometry outputs require contiguous, matching-device/dtype no-autograd (n_node,3) tensors')
                interval=(value.data_ptr(),value.data_ptr()+value.numel()*value.element_size())
                if any(interval[0]<end and begin<interval[1] for begin,end in occupied):
                    raise ValueError('Geometry output buffers must not overlap states, models or other outputs')
                occupied.append(interval)

    def _bind_geometry_outputs(self):
        for name,row in self.geometry_outputs.items():
            reconstruction=self.simulation.system.bodies[name].reconstruction
            for field,buffer in row.items():
                buffer.copy_(getattr(reconstruction,field))
                setattr(reconstruction,field,buffer)
        self._geometry={name:body.reconstruction for name,body in self.simulation.system.bodies.items()}

    def _save_geometry_outputs(self):
        return {name:{field:value.clone() for field,value in row.items()}
                for name,row in self.geometry_outputs.items()}

    def _restore_graph_state(self,saved,outputs):
        for name,body in self.simulation.system.bodies.items():
            for field,value in saved[name].items():
                if self.geometry_outputs:
                    # Preserve caller-owned BodyState aliases on rollback.
                    target=self._inputs[name][field];target.copy_(value)
                    setattr(body.state,field,target)
                else:setattr(body.state,field,value)
        for name,row in outputs.items():
            for field,value in row.items():self.geometry_outputs[name][field].copy_(value)

    def invalidate(self):
        self.graph=None
        self._key=None

    def _signature(self):
        sim=self.simulation
        fields=('X','Q0','phi','K','mu','Bq','mu_rigid','S_rigid')
        def tensor(t):
            return (id(t),t._version,t.device,t.dtype,tuple(t.shape),tuple(t.stride()))
        models={}
        for body in sim.system.bodies.values():
            if id(body.model) not in models:
                models[id(body.model)]=tuple(tensor(getattr(body.model,k)) for k in fields)
        bodies=tuple((name,id(body),id(body.model),body.dynamic,tuple(asdict(body.dynamics).items()),
            tuple(tensor(getattr(body.state,k)) for k in ('q','R','c')))
            for name,body in sim.system.bodies.items())
        return (bodies,tuple(models.items()),sim.integrator.dt,tuple(asdict(sim.integrator.options).items()),
                id(sim.integrator.generator),tuple((id(i),i.graph_signature()) for i in sim.system.interactions),
                sim.system.batch_bodies,sim.system.position_only_geometry,self.shared_basis,
                tuple((name,tuple((field,tensor(value)) for field,value in row.items()))
                      for name,row in self.geometry_outputs.items()))

    def _validate(self):
        from FMBD.interaction.gpu_pair import GPUCellPairInteraction
        sim=self.simulation
        if len(sim.system.bodies)<2:
            raise ValueError('CUDA graph runner currently requires at least two bodies')
        if sim.internal_force_model or sim.integrator.options.internal_scheme!='nma':
            raise ValueError('CUDA graph runner requires linear NMA without OU/FE providers')
        if not sim.system.batch_bodies or not sim.integrator.options.batch_bodies:
            raise ValueError('CUDA graph runner requires body batching')
        if any(type(i) is not GPUCellPairInteraction for i in sim.system.interactions):
            raise ValueError('CUDA graph runner requires explicitly graph-safe GPU cell interactions')
        first=next(iter(sim.system.bodies.values())).model.X
        if first.device.type!='cuda' or first.dtype!=torch.float64:
            raise ValueError('CUDA graph runner requires CUDA FP64')
        for b in sim.system.bodies.values():
            if b.model.n_respod_mode or b.state.a is not None:
                raise ValueError('resPOD/OU is not supported by this graph runner')
            tensors=(b.state.q,b.state.R,b.state.c,*(getattr(b.model,k) for k in ('X','Q0','phi','K','mu','Bq','mu_rigid','S_rigid')))
            if any(t.device!=first.device or t.dtype!=first.dtype or t.requires_grad for t in tensors):
                raise ValueError('Uniform CUDA FP64 no-autograd geometry required')
        if sim.integrator.generator is None or sim.integrator.generator.device!=first.device:
            raise ValueError('An explicit generator on the geometry CUDA device is required')
        self.device=first.device
        self._validate_geometry_outputs()

    def _clear_lazy(self):
        for name,body in self.simulation.system.bodies.items():
            rec=self._geometry[name]
            rec._U=rec._Qlocal=rec._Qglobal=None
            rec._rotation=body.state.R
            rec._reference_frames=body.model.Q0
            # Capture the body, not a pre-capture stacked q tensor.
            from FMBD.core.reconstruction import _displacement
            rec._displacement_factory=lambda b=body:_displacement(b.model,b.state.q,b.state.a)

    def _iteration(self,context):
        sim=self.simulation
        forces,_,_=sim.evaluate_forces(context,False)
        sim.integrator.step(sim.system,forces,context,
            force_evaluator=lambda ctx:sim.evaluate_forces(ctx)[0],diagnostics=False)
        sim.system.reconstruct_all()
        for name,body in sim.system.bodies.items():
            for field,buffer in self._inputs[name].items():
                buffer.copy_(getattr(body.state,field))
                setattr(body.state,field,buffer)
            current=body.reconstruction
            target=self._geometry[name]
            for field in ('y','xrel','x'):
                getattr(target,field).copy_(getattr(current,field))
            body.reconstruction=target
        # Also validate the LAST updated state of a block, not only the
        # positions seen by the next force evaluation. This stays on-device.
        values=torch.cat([getattr(b.state,k).reshape(-1) for b in sim.system.bodies.values() for k in ('q','R','c')])
        bad=(~torch.isfinite(values).all()).to(torch.int32).reshape(1)
        torch.maximum(self._invalid_state,bad,out=self._invalid_state)
        self._clear_lazy()
        return forces

    @torch.no_grad()
    def prepare(self):
        sim=self.simulation
        self._validate()
        if not sim._initialized:
            sim.initialize()
        else:
            for interaction in sim.system.interactions:
                interaction.check_errors()
                interaction.initialize(sim.system,sim.protocol.context(sim.last_completed_step or 0))
        sim.system.position_only_geometry=True
        from FMBD.core.batching import grouped_bodies
        for dynamic_only,rigid in ((False,False),(True,False),(True,True)):
            for group in grouped_bodies(sim.system,dynamic_only=dynamic_only,rigid=rigid):
                group._cuda_shared_basis=self.shared_basis
        sim.system.reconstruct_all()
        saved={name:{k:getattr(b.state,k).clone() for k in ('q','R','c')}
               for name,b in sim.system.bodies.items()}
        rng=sim.integrator.generator.get_state()
        saved_outputs=self._save_geometry_outputs()
        self._inputs={name:{k:getattr(b.state,k) for k in ('q','R','c')}
                      for name,b in sim.system.bodies.items()}
        self._geometry={name:b.reconstruction for name,b in sim.system.bodies.items()}
        self._invalid_state=torch.zeros(1,device=self.device,dtype=torch.int32)
        context=sim.protocol.context(sim.last_completed_step or 0)
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            self._bind_geometry_outputs()
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):self._iteration(context)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            self.check_errors()
            for name,body in sim.system.bodies.items():
                for k,v in saved[name].items():getattr(body.state,k).copy_(v)
            sim.integrator.generator.set_state(rng)
            sim.system.reconstruct_all()
            self._bind_geometry_outputs()
            self._clear_lazy()
            stream.wait_stream(torch.cuda.current_stream(self.device))
            self.graph=torch.cuda.CUDAGraph()
            self.graph.register_generator_state(sim.integrator.generator)
            with torch.cuda.graph(self.graph,stream=stream):
                self._forces=self._iteration(context)
            self._key=self._signature()
            self.captures+=1
        except Exception:
            self.invalidate()
            self._restore_graph_state(saved,saved_outputs)
            sim.integrator.generator.set_state(rng)
            sim.system.reconstruct_all()
            for i in sim.system.interactions:i.initialize(sim.system,sim.protocol.context(sim.last_completed_step or 0))
            raise

    def _ensure(self):
        self._validate()
        if self.graph is None or self._key!=self._signature():
            self.prepare()

    def check_errors(self):
        interactions=self.simulation.system.interactions
        flags=torch.cat([self._invalid_state,*[i._evaluator.invalid for i in interactions]]).cpu().tolist()
        if flags[0]:raise FloatingPointError('Nonfinite final CUDA graph state')
        for flag,interaction in zip(flags[1:],interactions):
            if flag:interaction.check_errors()

    def advance(self,n_steps):
        """Advance a constant-topology block, with no per-step CPU/GPU sync."""
        if not isinstance(n_steps,int) or n_steps<0:
            raise ValueError('Nonnegative integer step count required')
        if not n_steps:return
        if self.simulation.observers:
            for _ in range(n_steps):self.step(self.simulation.last_completed_step or 0)
            return
        self._ensure()
        self._replay_block(n_steps)

    def _replay_block(self,n_steps):
        sim=self.simulation
        saved={name:{k:getattr(b.state,k).clone() for k in ('q','R','c')} for name,b in sim.system.bodies.items()}
        saved_outputs=self._save_geometry_outputs()
        rng=sim.integrator.generator.get_state()
        previous=sim.last_completed_step
        try:
            for _ in range(n_steps):self.graph.replay()
            self.check_errors()
        except Exception:
            self.invalidate()
            self._restore_graph_state(saved,saved_outputs)
            sim.integrator.generator.set_state(rng)
            sim.last_completed_step=previous
            sim.system.reconstruct_all()
            # Discard failed neighbor caches too; callers can increase
            # neighbor_capacity and retry from the exact saved RNG/state.
            for i in sim.system.interactions:i.initialize(sim.system,sim.protocol.context(previous or 0))
            raise
        self.replays+=n_steps
        sim.last_completed_step=(previous or 0)+n_steps
        self._clear_lazy()

    def step(self,step,diagnostics=False):
        sim=self.simulation
        from FMBD.observer.log import SimulationLogWriter
        diagnostics=diagnostics or any(isinstance(o,SimulationLogWriter) and (step+1)%o.every==0 for o in sim.observers)
        if diagnostics:
            self.invalidate()
            return sim.step(step,diagnostics=True)
        self._ensure()
        self._replay_block(1)
        sim.last_completed_step=step+1
        result=StepResult(sim.protocol.context(step),self._forces,{}, {}, {})
        for o in sim.observers:o.on_step(sim,result)
        return result
