"""Same CuPy draws, compact operation tape instead of millions of Python dicts.

This changes checkpoint encoding only. CuPy's public RandomState has no
portable state export, so restores still replay the recorded calls. Existing
list-of-dicts checkpoints remain readable without a new seed or random stream.
"""
from array import array
import sys
import numpy as np
import cupy as cp


class CompactGPUGenerator:
    def __init__(self, seed, history=None, state=None):
        self.seed = int(seed)
        self.rng = cp.random.RandomState(self.seed)
        self.specs = []
        self.ids = {}
        self.codes = array('I')
        if self.codes.itemsize != 4:
            raise RuntimeError('Checkpoint tape requires 32-bit unsigned integers')
        if state is not None:
            if state['format'] != 'cupy_call_tape_v1' or int(state['seed']) != self.seed:
                raise ValueError('Incompatible MC RNG checkpoint')
            self.specs = state['specs']
            self.ids = {self.key(s['kind'], s['shape'], s['dtype']): k for k, s in enumerate(self.specs)}
            self.codes.frombytes(state['codes'])
            if state['byteorder'] != sys.byteorder:
                self.codes.byteswap()
            for code in self.codes:
                s = self.specs[code]
                self.draw(s['kind'], tuple(s['shape']), np.dtype(s['dtype']))
        elif history:
            for row in history:
                for _ in range(int(row.get('count', 1))):
                    self._draw(row['kind'], tuple(row['shape']), np.dtype(row['dtype']))

    @staticmethod
    def key(kind, shape, dtype):
        return kind, tuple(int(i) for i in shape), np.dtype(dtype).str

    def draw(self, kind, shape, dtype):
        if kind == 'normal':
            return self.rng.standard_normal(size=shape, dtype=dtype)
        if kind == 'uniform':
            return self.rng.random_sample(size=shape, dtype=dtype)
        raise ValueError(kind)

    def _draw(self, kind, size, dtype):
        shape = (int(size),) if np.isscalar(size) else tuple(int(i) for i in size)
        dtype = np.dtype(dtype)
        value = self.draw(kind, shape, dtype)
        key = self.key(kind, shape, dtype)
        code = self.ids.get(key)
        if code is None:
            code = len(self.specs)
            self.ids[key] = code
            self.specs.append(dict(kind=kind, shape=list(shape), dtype=dtype.str))
        self.codes.append(code)
        return value

    def standard_normal(self, size, dtype=np.float64):
        return self._draw('normal', size, dtype)

    def random_sample(self, size, dtype=np.float64):
        return self._draw('uniform', size, dtype)

    random = random_sample

    def state_dict(self):
        return dict(format='cupy_call_tape_v1', seed=self.seed, specs=self.specs,
                    byteorder=sys.byteorder, codes=self.codes.tobytes())

    @classmethod
    def encode_history(cls, seed, history):
        """Lossless format conversion, without constructing/advancing an RNG."""
        specs, ids, codes = [], {}, array('I')
        for row in history:
            key = cls.key(row['kind'], row['shape'], row['dtype'])
            code = ids.get(key)
            if code is None:
                code = len(specs)
                ids[key] = code
                specs.append({k: row[k] for k in ('kind', 'shape', 'dtype')})
            codes.extend(array('I', [code])*int(row.get('count', 1)))
        return dict(format='cupy_call_tape_v1', seed=int(seed), specs=specs,
                    byteorder=sys.byteorder, codes=codes.tobytes())

    @property
    def history(self):
        """Compatibility for old analysis helpers; production saves state_dict."""
        rows = []
        for code in self.codes:
            s = self.specs[code]
            if rows and all(rows[-1][key] == s[key] for key in ('kind', 'shape', 'dtype')):
                rows[-1]['count'] += 1
            else:
                rows.append(dict(**s, count=1))
        return rows
