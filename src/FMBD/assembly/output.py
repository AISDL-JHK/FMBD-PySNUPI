"""Physical-time output adapter for mixed MC/FMBD steps (no optional dependency)."""
import csv
import json
import os
from pathlib import Path
import time
import torch
from FMBD.observer.trajectory import InterBodyBond
from FMBD.observer.structure import MMCIFTopologyWriter
from FMBD.observer._live_dcd import LiveDCDFile, LiveDCDPublisher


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
        self.publisher = LiveDCDPublisher(self.dcd,
            min_interval_s=sim.options.dcd_publish_min_interval_s,
            copy_budget_fraction=sim.options.dcd_copy_budget_fraction)
        self.next_snapshot = sim.time_ps
        self.last_checkpoint = time.perf_counter()
        self.last_snapshot_time = None
        self.write_structure(sim, 'system.cif')
        atomic_json(self.path/'config.json',__import__('dataclasses').asdict(sim.options))

    def event(self, row):
        self.events.write(json.dumps(row,allow_nan=False)+'\n')
        self.log.write(f"t={row['time_us']:.12g} us {row['event']} {json.dumps(row,allow_nan=False)}\n")

    def write_structure(self, sim, name):
        edges = []
        for a,b in sim.bonds:
            sa,sb = sim._sites[a],sim._sites[b]
            edges.extend(InterBodyBond(sa.body,i,sb.body,j) for i,j in zip(sa.nodes,sb.nodes))
        MMCIFTopologyWriter(self.path/name, inter_body_bonds=edges).on_start(sim,sim._context())

    def snapshot(self, sim, phase):
        if self.last_snapshot_time != sim.time_ps:
            xyz = torch.cat([b.reconstruction.x for b in sim.system.bodies.values()]).detach().cpu().numpy()
            self.dcd.append(xyz)
            self.csv.writerow([self.dcd.frame_count,sim.time_ps,sim.time_us,phase]); self.frames.flush()
            self.last_snapshot_time = sim.time_ps
        if phase == 'initial':
            self.dcd.publish()
        elif phase != 'final':
            self.publisher.request()
        self.next_snapshot = sim.time_ps+sim.options.snapshot_interval_us*1.e6
        atomic_json(self.path/'progress.json',self.progress(sim))

    def progress(self, sim):
        return dict(sim.progress(),dcd_publication=self.publisher.status)

    def maybe_write(self, sim, phase):
        if sim.time_ps >= self.next_snapshot-1.e-8:
            self.snapshot(sim,phase)
        now = time.perf_counter()
        if now-self.last_checkpoint >= sim.options.checkpoint_interval_s:
            from .restart import save_restart
            save_restart(sim,self.path/'restart.pt')
            atomic_json(self.path/'progress.json',self.progress(sim))
            self.last_checkpoint = now

    def finish(self, sim, reason):
        from .restart import save_restart
        errors = []
        try:
            if not sim._state_valid:
                # Only drain an already pinned committed snapshot. The current
                # geometry may be partly advanced and must not be exported.
                try:
                    self.publisher.wait()
                except Exception as error:
                    errors.append(error)
                atomic_json(self.path/'progress.json',self.progress(sim))
                atomic_json(self.path/'summary.json',dict(self.progress(sim),reason='error',
                    frames=self.dcd.frame_count, checkpoint_preserved=True,
                    output_errors=[str(e) for e in errors],
                    error='Incomplete macro step; resume only the previous valid restart.pt'))
            else:
                # Persist the committed physical state before waiting for a
                # potentially large final complete viewer snapshot.
                for action in (lambda: self.snapshot(sim,'final'),
                               lambda: self.write_structure(sim,'final_structure.cif'),
                               lambda: save_restart(sim,self.path/'restart.pt')):
                    try:
                        action()
                    except Exception as error:
                        errors.append(error)
                try:
                    if not self.publisher.finish():
                        self.publisher.finish(self.path/'trajectory_complete.dcd')
                except Exception as error:
                    errors.append(error)
                atomic_json(self.path/'summary.json',dict(self.progress(sim),reason='error' if errors else reason,
                    frames=self.dcd.frame_count, output_errors=[str(e) for e in errors]))
        finally:
            try:
                self.publisher.wait()
            finally:
                self.events.close();self.log.close();self.frames.close()
        if errors:
            raise errors[0]
