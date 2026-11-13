"""Device-resident, batched first-compatible-contact MC engine.

Canonical poses, phase selection, BUFFER clocks, and sequential dynamic
Metropolis decisions stay on the selected CUDA device. Python schedules
bounded packets, reads small status arrays, and writes checkpoints. It does
not evaluate energies or transfer poses per attempted move. No FMBD is run.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import tempfile
from functools import wraps

import numpy as np

HERE = Path(__file__).resolve().parent
from .energy_kernel import EnergyKernel
from .resident_buffer import ResidentBuffer
from .resident_far import ResidentFar
from .resident_dmc import ResidentDMC
from .runtime import initialize_cuda_runtime

PHASES = {0: "FPT", 1: "BUFFER", 2: "DMC", 3: "CONTACT", 4: "LIMIT",
          6: "WIDE_BUFFER", 7: "FPT_ROTATION"}


def on_device(method):
    @wraps(method)
    def selected(self,*args,**kwargs):
        with self.device:
            return method(self,*args,**kwargs)
    return selected


def prepare_cuda():
    return initialize_cuda_runtime()


class ReplayableGPUGenerator:
    """Caller-owned CuPy stream with portable *call-history* restart.

    CuPy RandomState exposes no public state serialization. Checkpoints save
    seed and kind/shape/dtype of each generation call. Restart replays those
    calls and discards their output. This costs time proportional to prior
    draws, but avoids private CUDA handles and never resets a live stream.
    Exact replay requires the same CuPy/CUDA version and device RNG backend.
    This is a new GPU stream, not NumPy PCG64 trajectory reproduction.
    """
    def __init__(self, seed, history=None):
        prepare_cuda()
        import cupy as cp
        self.cp, self.seed = cp, int(seed)
        self.rng = cp.random.RandomState(self.seed)
        self.history = []
        if history:
            for record in history:
                for _ in range(int(record.get("count",1))):
                    self._draw(record["kind"], tuple(record["shape"]),
                               np.dtype(record["dtype"]), record=True)

    def _draw(self, kind, size, dtype, record=True):
        shape = (int(size),) if np.isscalar(size) else tuple(int(i) for i in size)
        dt = np.dtype(dtype)
        if kind == "normal":
            value = self.rng.standard_normal(size=shape, dtype=dt)
        elif kind == "uniform":
            value = self.rng.random_sample(size=shape, dtype=dt)
        else:
            raise ValueError(kind)
        if record:
            entry=dict(kind=kind,shape=list(shape),dtype=dt.str)
            if self.history and all(self.history[-1][key]==entry[key] for key in entry):
                self.history[-1]["count"]+=1
            else:
                self.history.append(dict(**entry,count=1))
        return value

    def standard_normal(self, size, dtype=np.float64):
        return self._draw("normal", size, dtype)

    def random_sample(self, size, dtype=np.float64):
        return self._draw("uniform", size, dtype)

    random = random_sample


def load_problem(config, directory):
    """Read existing inputs without copying or modifying the source cohort."""
    base = Path(directory)
    paths = {name: (base / config[name]).resolve() for name in
             ("initial_state", "model", "interaction_parameters")}
    with np.load(paths["initial_state"], allow_pickle=False) as state:
        arrays = {key: state[key].copy() for key in state.files}
    if np.any(arrays["q"] != 0.):
        raise ValueError("This rigid MC search retains the original frozen q=0 assumption")
    with paths["model"].open("rb") as stream:
        model = pickle.load(stream)
    B = np.asarray(model["mu_rigid"]) @ np.asarray(model["S_rigid"]) * 1000.
    params = json.loads(paths["interaction_parameters"].read_text())
    box = float(arrays["box_length_nm"])
    energy = EnergyKernel(arrays["local_nodes_nm"], params["binding"], params["DH"], box)
    provenance = {name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                  for name, path in paths.items()}
    return arrays, energy, B, provenance


class ResidentSearch:
    """Independent replicas in parallel; interacting bodies keep serial MH order."""
    def __init__(self, c, R, energy, B, *, seed, clocks=None, phases=None,
                 device=0, buffer_packets=64, dmc_sweeps=500,
                 node_neighbors=512, max_edges=16, end_time_us=np.inf):
        prepare_cuda()
        import cupy as cp
        self.cp, self.device = cp, cp.cuda.Device(device)
        self.device.use()
        c, R = np.asarray(c, np.float64), np.asarray(R, np.float64)
        if c.ndim == 2:
            c, R = c[None], R[None]
        reps, n, xyz = c.shape
        if xyz != 3 or R.shape != (reps, n, 3, 3):
            raise ValueError("Expected c[rep,body,3], R[rep,body,3,3]")
        if not np.isfinite(c).all() or not np.isfinite(R).all():
            raise ValueError("Non-finite initial pose")
        if (np.max(np.abs(R @ R.swapaxes(-1,-2)-np.eye(3))) > 1e-8 or
                np.max(np.abs(np.linalg.det(R)-1.)) > 1e-8):
            raise ValueError("Initial rotations must lie in SO(3)")
        self.replicas, self.bodies = reps, n
        self.energy, self.B_host = energy, np.asarray(B, np.float64)
        self.buffer_packets, self.dmc_sweeps = int(buffer_packets), int(dmc_sweeps)
        if min(self.buffer_packets, self.dmc_sweeps) < 1:
            raise ValueError("Positive bounded packet lengths required")
        if self.dmc_sweeps != 500:
            raise ValueError("DMC phase-exit checks retain the original 500-sweep packet")
        self.end_time_us = float(end_time_us)
        D = .5*self.B_host @ self.B_host.T
        cross = D[:3,3:]
        drift = np.array([cross[2,1]-cross[1,2], cross[0,2]-cross[2,0], cross[1,0]-cross[0,1]])
        mobility = np.linalg.solve(np.trace(D[3:,3:])*np.eye(3)-D[3:,3:], drift)
        skew = np.array([[0.,-mobility[2],mobility[1]], [mobility[2],0.,-mobility[0]],
                         [-mobility[1],mobility[0],0.]])
        T = np.eye(6); T[:3,3:] = -skew
        diffusion = float(np.trace((T@D@T.T)[:3,:3])/3.)
        mixing = -math.log(.001)/float(np.linalg.eigvalsh(D[3:,3:])[:2].sum())
        horizon = 2.*np.linalg.norm(energy.local_nodes_nm-mobility,axis=1).max()+energy.cutoff_nm+1.
        if abs(energy.cutoff_nm-6.) > 1e-12 or abs(energy.binding_threshold_nm-5.) > 1e-12:
            raise ValueError("This validated custom runner requires the archived 6nm support/5nm gate")
        with self.device:
            self.c, self.R = cp.asarray(c), cp.asarray(R)
            self.B = cp.asarray(self.B_host)
            self.clocks = cp.asarray(np.zeros(reps) if clocks is None else clocks, dtype=cp.float64)
            self.phases = cp.asarray(np.zeros(reps) if phases is None else phases, dtype=cp.int32)
            if self.clocks.shape != (reps,) or self.phases.shape != (reps,):
                raise ValueError("One clock and phase required for each replica")
            self.buffer_steps = cp.zeros(reps, cp.int64)
            self.dmc_steps = cp.zeros(reps, cp.int64)
            self.attempts = cp.zeros(reps, cp.int64)
            self.accepted = cp.zeros(reps, cp.int64)
            self.buffer_time_us = cp.zeros(reps, cp.float64)
            self.dmc_time_us = cp.zeros(reps, cp.float64)
            self.buffer = ResidentBuffer(energy.local_nodes_nm, B, mobility,
                energy.binding_pairs, energy.box_nm, bodies=n, device=device, horizon=horizon)
            self.far = ResidentFar(energy.local_nodes_nm, B, mobility, diffusion,
                mixing, horizon, energy.box_nm, device=device)
            self.far._ensure(self.c,self.R,self.clocks,self.phases)
            self.dmc = ResidentDMC(energy,bodies=n,max_edges=max_edges,
                                   node_neighbors=node_neighbors,device=device)
            # Checkpoints belong to this implementation and physical input,
            # rather than only to a nominal seed or geometry filename.
            digest=hashlib.sha256()
            for value in (self.B_host,energy.local_nodes_nm,energy.binding_pairs,
                          cp.asnumpy(self.dmc.params),cp.asnumpy(self.dmc.bind),
                          cp.asnumpy(self.dmc.exclude)):
                array=np.ascontiguousarray(value)
                digest.update(str((array.dtype.str,array.shape)).encode())
                digest.update(array.tobytes())
            for name in ("resident_search.py","resident_buffer.py","resident_dmc.py",
                         "resident_far.py","resident_fpt.py","fpt_kernel.py"):
                digest.update((HERE/name).read_bytes())
            digest.update((HERE/"energy_kernel.py").read_bytes())
            digest.update(str((reps,n,self.buffer_packets,self.dmc_sweeps,max_edges,node_neighbors)).encode())
            self.fingerprint=digest.hexdigest()
            self.rng = ReplayableGPUGenerator(seed)
        self.cycles = 0

    def cycle(self):
        """Bounded GPU work. Returns only small per-replica status/counters.

        Pose arrays are not downloaded. DMC exit is tested only at the start
        of a new packet. Contacts are checked after each completed sweep.
        Capacity failure aborts explicitly, retaining committed sweeps; it
        must never be counted as an uncaptured stochastic realization.
        """
        cp = self.cp
        with self.device:
            # Small packet-level status read avoids unnecessary phase kernels
            # and random tapes. It is not a pose or per-proposal transfer.
            # BUFFER/DMC must check their last endpoint for a compatible
            # contact before declaring the time limit. FPT cannot encounter
            # inside its protected domains; pending rotations must finish.
            self.phases[(self.clocks>=self.end_time_us)&(self.phases==0)] = 4
            self.phases[(self.clocks>=self.end_time_us)&(self.phases==6)] = 1
            initial = cp.asnumpy(self.phases)
            if np.any(initial==0):
                self.far.advance(self.c,self.R,self.clocks,self.phases,self.rng,mode="gpu")
            if np.any((initial==0)|(initial==7)):
                self.far.advance_rotations(self.c,self.R,self.clocks,self.phases,self.rng,bursts=1)
            phases = cp.asnumpy(self.phases)
            if np.any((phases==1)|(phases==2)):
                before = self.clocks.copy()
                z = self.rng.standard_normal((self.buffer_packets,self.replicas,self.bodies,6))
                self.buffer_metadata = self.buffer.advance(self.c,self.R,self.clocks,
                    self.phases,self.buffer_steps,z,packet_limit=self.buffer_packets,
                    end_time_us=self.end_time_us,stop_at_wide=True,check_dmc=True)
                self.buffer_time_us += self.clocks-before
            phases = cp.asnumpy(self.phases)
            if np.any(phases==6):
                before = self.clocks.copy()
                z = self.rng.standard_normal((256,self.replicas,self.bodies,6))
                self.buffer.advance_wide(self.c,self.R,self.clocks,self.phases,
                    self.buffer_steps,z,end_time_us=self.end_time_us)
                self.buffer_time_us += self.clocks-before
                # Wide Gaussian moves can (rarely) jump directly into the
                # 5nm gate: check at the next cycle before further motion.
            if np.any(phases==2):
                K = self.dmc_sweeps
                eta = cp.ascontiguousarray(self.rng.standard_normal(
                    (K,self.replicas,self.bodies,6)) @ self.B.T * np.sqrt(1e-5))
                keys = self.rng.random_sample((K,self.replicas,self.bodies))
                order = cp.ascontiguousarray(cp.argsort(keys,axis=-1).astype(cp.int32))
                logu = cp.log(cp.maximum(self.rng.random_sample(keys.shape),np.finfo(float).tiny))
                result = self.dmc.run(self.c,self.R,eta,order,logu,phase=self.phases)
                self.dmc_metadata = result["meta"]
                completed = result["completed_sweeps"].astype(cp.int64)
                self.dmc_steps += completed
                self.clocks += completed*1e-5
                self.dmc_time_us += completed*1e-5
                self.attempts += result["stats"][:,0]
                self.accepted += result["stats"][:,1]
                status = cp.asnumpy(result["status"])
                if np.any(status):
                    raise RuntimeError("Incomplete DMC packet; do not discard/reseed this realization. "
                                       f"Capacity/tape status: {status.tolist()}")
            self.cycles += 1
            return self.status()

    @on_device
    def status(self):
        cp = self.cp
        return cp.asnumpy(cp.column_stack((self.phases,self.clocks,self.buffer_steps,
            self.dmc_steps,self.attempts,self.accepted,self.far.fpt_events)))

    @on_device
    def snapshot(self):
        cp = self.cp
        arrays = dict(centers_nm=self.c,rotations=self.R,simulated_time_us=self.clocks,
            phases=self.phases,buffer_steps=self.buffer_steps,dmc_sweeps=self.dmc_steps,
            attempts=self.attempts,accepted=self.accepted,buffer_time_us=self.buffer_time_us,
            dmc_time_us=self.dmc_time_us,**self.far.snapshot_arrays())
        output = {name:cp.asnumpy(value) for name,value in arrays.items()}
        output["rng_history_json"] = np.asarray(json.dumps(dict(seed=self.rng.seed,
                                                               history=self.rng.history)))
        output["cycles"] = np.asarray(self.cycles)
        output["implementation_and_input_sha256"] = np.asarray(self.fingerprint)
        output["cupy_version"] = np.asarray(cp.__version__)
        output["cuda_runtime_version"] = np.asarray(cp.cuda.runtime.runtimeGetVersion())
        output["gpu_name"] = np.asarray(cp.cuda.runtime.getDeviceProperties(self.device.id)["name"].decode())
        return output

    @on_device
    def restore(self, arrays):
        cp = self.cp
        if str(arrays["implementation_and_input_sha256"]) != self.fingerprint:
            raise ValueError("Checkpoint implementation, model, interactions or packet settings changed")
        if str(arrays["cupy_version"]) != cp.__version__ or int(arrays["cuda_runtime_version"]) != cp.cuda.runtime.runtimeGetVersion():
            raise ValueError("RNG replay restart requires the same CuPy/CUDA runtime")
        name=cp.cuda.runtime.getDeviceProperties(self.device.id)["name"].decode()
        if str(arrays["gpu_name"]) != name:
            raise ValueError("Exact GPU RNG replay restart requires the same device model")
        saved = json.loads(str(arrays["rng_history_json"]))
        if int(saved["seed"]) != self.rng.seed:
            raise ValueError("Checkpoint seed differs from the configured GPU stream")
        fields = dict(centers_nm=self.c,rotations=self.R,simulated_time_us=self.clocks,
            phases=self.phases,buffer_steps=self.buffer_steps,dmc_sweeps=self.dmc_steps,
            attempts=self.attempts,accepted=self.accepted,buffer_time_us=self.buffer_time_us,
            dmc_time_us=self.dmc_time_us)
        restored={}
        for name,target in dict(**fields,**self.far.snapshot_arrays()).items():
            source = cp.asarray(arrays[name],dtype=target.dtype)
            if source.shape != target.shape:
                raise ValueError(f"Checkpoint shape mismatch: {name}")
            restored[name]=source
        replacement_rng=ReplayableGPUGenerator(saved["seed"],saved["history"])
        for name,target in fields.items():
            target[:] = restored[name]
        self.far.restore_snapshot(arrays,self.c,self.R,self.clocks,self.phases)
        self.rng = replacement_rng
        self.cycles = int(arrays["cycles"])
