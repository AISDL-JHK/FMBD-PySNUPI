"""Complete-frame DCD journal and atomically published viewer snapshots."""
from pathlib import Path
import errno
import os
import struct
import tempfile
import threading
import time
import math

import numpy as np


def is_sharing_error(error):
    return isinstance(error, PermissionError) or getattr(error, 'winerror', None) in (5,32,33) or error.errno in (errno.EACCES,errno.EBUSY)


class LiveDCDFile:
    """Keep integration writes independent of a reader locking the public path.

    The journal is flushed and closed after every complete Cartesian frame.
    Publishing streams its bytes into a temporary file in the same directory
    and atomically replaces the public DCD. A locked public file retains the
    last readable snapshot until publication succeeds; no frames are lost from
    the journal. Memory use is independent of trajectory length.
    """
    def __init__(self, path, n_atoms, frame_dt_ps):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.journal=self.path.with_name('.'+self.path.name+'.stream')
        self.n_atoms=int(n_atoms)
        self.frame_count=0
        self._append_lock=threading.RLock()
        self._publish_lock=threading.Lock()
        self._published_counts={}
        if self.n_atoms<=0:
            raise ValueError('DCD atom count must be positive')
        controls=[0]*20
        controls[2]=1
        controls[19]=24  # CHARMM header, no periodic unit-cell records.
        header=struct.pack('<4s9if10i',b'CORD',*controls[:9],float(frame_dt_ps)/0.04888821,*controls[10:])
        title=b'FMBD complete-frame Brownian trajectory'.ljust(80,b' ')
        with self.journal.open('wb') as handle:
            self._record(handle,header)
            self._record(handle,struct.pack('<i',1)+title)
            self._record(handle,struct.pack('<i',self.n_atoms))

    @staticmethod
    def _record(handle, data):
        marker=struct.pack('<i',len(data))
        handle.write(marker)
        handle.write(data)
        handle.write(marker)

    def append(self, coordinates):
        with self._append_lock:
            self._append(coordinates)

    def _append(self, coordinates):
        xyz=np.asarray(coordinates,dtype='<f4')
        if xyz.shape!=(self.n_atoms,3) or not np.isfinite(xyz).all():
            raise ValueError('DCD coordinates must be finite with shape (n_atoms,3)')
        with self.journal.open('r+b') as handle:
            handle.seek(0,2)
            boundary=handle.tell()
            try:
                for axis in range(3):
                    self._record(handle,np.ascontiguousarray(xyz[:,axis]).tobytes())
                handle.flush()
                handle.seek(8)
                handle.write(struct.pack('<i',self.frame_count+1))
                handle.seek(20)
                handle.write(struct.pack('<i',self.frame_count+1))
                handle.flush()
            except OSError:
                handle.truncate(boundary)
                handle.seek(8)
                handle.write(struct.pack('<i',self.frame_count))
                handle.seek(20)
                handle.write(struct.pack('<i',self.frame_count))
                handle.flush()
                raise
        self.frame_count+=1

    def pin_snapshot(self):
        """Capture one committed prefix without locking during its file copy."""
        with self._append_lock:
            return self.frame_count, self.journal.stat().st_size

    def publish(self, destination=None, *, snapshot=None):
        """Atomically publish a bounded, complete prefix of the journal.

        Appending may continue while this method copies. The captured header
        counters are rewritten because the source header can advance meanwhile.
        Reading to EOF would race with growth and could copy a partial frame.
        """
        if snapshot is None:
            snapshot=self.pin_snapshot()
        with self._publish_lock:
            path=self.path if destination is None else Path(destination)
            key=os.path.normcase(os.path.abspath(path))
            if snapshot[0]<self._published_counts.get(key,-1):
                # A synchronous caller may have published a newer prefix while
                # an earlier background request was waiting to enter the lock.
                return True
            result=self._publish(path, snapshot)
            if result:
                self._published_counts[key]=snapshot[0]
            return result

    def _publish(self, destination, snapshot):
        destination=self.path if destination is None else Path(destination)
        count,length=snapshot
        header_length=196
        frame_length=12*self.n_atoms+24
        if count<0 or length!=header_length+count*frame_length:
            raise ValueError('DCD snapshot is not a complete frame boundary')
        fd,name=tempfile.mkstemp(prefix='.'+self.path.name+'.',suffix='.tmp',dir=self.path.parent)
        try:
            with os.fdopen(fd,'wb') as target,self.journal.open('rb') as source:
                remaining=length
                while remaining:
                    block=source.read(min(1024*1024,remaining))
                    if not block:
                        raise OSError('DCD journal became shorter than its committed snapshot')
                    target.write(block)
                    remaining-=len(block)
                target.seek(8)
                target.write(struct.pack('<i',count))
                target.seek(20)
                target.write(struct.pack('<i',count))
                target.flush()
            try:
                os.replace(name,destination)
            except OSError as error:
                if is_sharing_error(error):
                    return False
                raise
            return True
        finally:
            if os.path.exists(name):
                os.unlink(name)


class LiveDCDPublisher:
    """Publish complete snapshots without blocking trajectory integration.

    At most one bounded copy is in flight; requests during a copy are skipped,
    never queued. Every frame remains in the writer's append-only journal.
    The delay after a copy grows with its measured cost to limit copy duty to
    ``copy_budget_fraction``. Only file I/O runs in the daemon worker: it does
    not access a simulation, Torch, CuPy, RNG or mutable geometry.

    Call ``finish`` on a normal completion to wait and publish all final frames.
    Call ``wait`` without a new publication when preserving a failed run's last
    committed state. Unexpected worker errors surface on request/wait/finish.
    """
    def __init__(self, writer, *, min_interval_s=60., copy_budget_fraction=.05,
                 clock=time.perf_counter):
        if not math.isfinite(min_interval_s) or min_interval_s<0:
            raise ValueError('min_interval_s must be finite and nonnegative')
        if not math.isfinite(copy_budget_fraction) or not 0<copy_budget_fraction<1:
            raise ValueError('copy_budget_fraction must be between zero and one')
        self.writer=writer
        self.min_interval_s=float(min_interval_s)
        self.copy_budget_fraction=float(copy_budget_fraction)
        self.clock=clock
        self._lock=threading.RLock()
        self._thread=None
        self._error=None
        self._closed=False
        self._status=dict(running=False,scheduled=0,published=0,failed=0,
            next_due=-math.inf,last_copy_seconds=0.,bytes_copied=0,
            last_published_frame_count=-1,error=None)

    @property
    def status(self):
        with self._lock:
            result=dict(self._status)
            if not math.isfinite(result['next_due']):
                result['next_due']=None
            return result

    def _raise_error(self):
        if self._error is not None:
            raise RuntimeError('Background DCD publication failed') from self._error

    def request(self, force=False):
        """Schedule a copy and return immediately; false means no copy queued."""
        with self._lock:
            self._raise_error()
            if self._closed:
                raise RuntimeError('DCD publisher is finalized')
            if self._status['running'] or (not force and self.clock()<self._status['next_due']):
                return False
            snapshot=self.writer.pin_snapshot()
            if snapshot[0]<=self._status['last_published_frame_count']:
                return False
            self._status['running']=True
            self._status['scheduled']+=1
            self._thread=threading.Thread(target=self._copy,args=(snapshot,),
                name='FMBD-DCD-publication',daemon=True)
            try:
                self._thread.start()
            except BaseException:
                self._status['running']=False
                self._thread=None
                raise
            return True

    def _copy(self,snapshot):
        start=self.clock()
        published=False
        error=None
        try:
            published=self.writer.publish(snapshot=snapshot)
        except BaseException as exc:
            error=exc
        finally:
            end=self.clock()
            elapsed=max(0.,end-start)
            with self._lock:
                self._error=error
                self._status.update(running=False,last_copy_seconds=elapsed,
                    next_due=end+max(self.min_interval_s,
                        elapsed*(1-self.copy_budget_fraction)/self.copy_budget_fraction),
                    error=None if error is None else repr(error))
                if published:
                    self._status['published']+=1
                    self._status['last_published_frame_count']=snapshot[0]
                    self._status['bytes_copied']+=snapshot[1]
                else:
                    self._status['failed']+=1

    def wait(self):
        """Drain the current copy without publishing more frames."""
        with self._lock:
            thread=self._thread
        if thread is not None:
            thread.join()
        with self._lock:
            self._raise_error()

    def finish(self,destination=None):
        """Drain and synchronously publish the latest complete final snapshot."""
        with self._lock:
            self._closed=True
        self.wait()
        snapshot=self.writer.pin_snapshot()
        start=self.clock()
        published=self.writer.publish(destination,snapshot=snapshot)
        with self._lock:
            self._status['last_copy_seconds']=max(0.,self.clock()-start)
            if published:
                self._status['published']+=1
                self._status['last_published_frame_count']=snapshot[0]
                self._status['bytes_copied']+=snapshot[1]
            else:
                self._status['failed']+=1
        return published
