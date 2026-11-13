"""Physical-time output adapter for mixed MC/FMBD steps (no optional dependency)."""
import csv
import json
import os
from pathlib import Path
import time
import torch
from FMBD.observer.trajectory import PDBTopologyWriter, InterBodyBond
from FMBD.observer._live_dcd import LiveDCDFile


def atomic_json(path, data):
    path = Path(path); temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


class AssemblyOutput:
    def __init__(self, sim):
        self.path = sim.output_dir
        self.path.mkdir(parents=True, exist_ok=True)
        if any(self.path.iterdir()):
            raise FileExistsError('use a new assembly output directory for each run/resume')
        # Fail before creating files if interaction identity is not restartable.
        from .restart import signature
        signature(sim)
        self.events = (self.path/'events.jsonl').open('w',encoding='utf-8',buffering=1)
        self.log = (self.path/'process.log').open('w',encoding='utf-8',buffering=1)
        self.frames = (self.path/'frame_times.csv').open('w',newline='',encoding='utf-8')
        self.csv = csv.writer(self.frames); self.csv.writerow(['frame','time_ps','time_us','phase'])
        self.dcd = LiveDCDFile(self.path/'trajectory.dcd',sum(b.model.n_node for b in sim.system.bodies.values()),
                               sim.options.snapshot_interval_us*1.e6)
        self.next_snapshot = sim.time_ps
        self.last_checkpoint = time.perf_counter()
        self.last_snapshot_time = None
        self.write_pdb(sim, 'system.pdb')
        atomic_json(self.path/'config.json',__import__('dataclasses').asdict(sim.options))

    def event(self, row):
        self.events.write(json.dumps(row,allow_nan=False)+'\n')
        self.log.write(f"t={row['time_us']:.12g} us {row['event']} {json.dumps(row,allow_nan=False)}\n")

    def write_pdb(self, sim, name):
        edges = []
        for a,b in sim.bonds:
            sa,sb = sim._sites[a],sim._sites[b]
            edges.extend(InterBodyBond(sa.body,i,sb.body,j) for i,j in zip(sa.nodes,sb.nodes))
        PDBTopologyWriter(self.path/name, inter_body_bonds=edges).on_start(sim,sim._context())

    def snapshot(self, sim, phase):
        if self.last_snapshot_time != sim.time_ps:
            xyz = torch.cat([b.reconstruction.x for b in sim.system.bodies.values()]).detach().cpu().numpy()
            self.dcd.append(xyz)
            self.csv.writerow([self.dcd.frame_count,sim.time_ps,sim.time_us,phase]); self.frames.flush()
            self.last_snapshot_time = sim.time_ps
        self.dcd.publish()
        self.next_snapshot = sim.time_ps+sim.options.snapshot_interval_us*1.e6
        atomic_json(self.path/'progress.json',sim.progress())

    def maybe_write(self, sim, phase):
        if sim.time_ps >= self.next_snapshot-1.e-8:
            self.snapshot(sim,phase)
        now = time.perf_counter()
        if now-self.last_checkpoint >= sim.options.checkpoint_interval_s:
            from .restart import save_restart
            save_restart(sim,self.path/'restart.pt')
            atomic_json(self.path/'progress.json',sim.progress())
            self.last_checkpoint = now

    def finish(self, sim, reason):
        from .restart import save_restart
        errors = []
        try:
            if not sim._state_valid:
                # Keep the last valid on-disk checkpoint and trajectory intact;
                # the current in-memory geometry may be only partly advanced.
                atomic_json(self.path/'progress.json',sim.progress())
                atomic_json(self.path/'summary.json',dict(sim.progress(),reason='error',
                    frames=self.dcd.frame_count, checkpoint_preserved=True,
                    error='Incomplete macro step; resume only the previous valid restart.pt'))
                return
            for action in (lambda: self.snapshot(sim,'final'),
                           lambda: self.write_pdb(sim,'final_structure.pdb'),
                           lambda: save_restart(sim,self.path/'restart.pt')):
                try:
                    action()
                except Exception as error:
                    errors.append(error)
            if not self.dcd.publish():
                self.dcd.publish(self.path/'trajectory_complete.dcd')
            atomic_json(self.path/'summary.json',dict(sim.progress(),reason='error' if errors else reason,
                frames=self.dcd.frame_count, output_errors=[str(e) for e in errors]))
        finally:
            self.events.close();self.log.close();self.frames.close()
        if errors:
            raise errors[0]
