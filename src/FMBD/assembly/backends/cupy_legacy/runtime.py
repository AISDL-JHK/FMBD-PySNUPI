"""Explicit process-local setup for the optional CUDA compatibility backend."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

_runtime_directory: Path | None = None
_dll_handles: list = []


def initialize_cuda_runtime(*, runtime_dir=None, cuda_path=None,
                            configure_windows_dlls=True):
    """Prepare writable compile/cache directories without initializing a GPU.

    This function is called explicitly when constructing a campaign simulation;
    normal FMBD/assembly imports never call it. The caller can provide the CUDA
    toolkit path when PyTorch and CuPy use different runtime distributions.
    DLL handles remain alive for this process. No installed package directory
    is used as a writable cache, and no global machine settings are changed.
    """
    global _runtime_directory
    if runtime_dir is None and _runtime_directory is not None and cuda_path is None:
        return _runtime_directory
    if runtime_dir is None:
        base = Path(os.environ.get('LOCALAPPDATA', tempfile.gettempdir()))
        runtime = base / 'FMBD' / 'assembly' / 'cuda_runtime'
    else:
        runtime = Path(runtime_dir).expanduser().resolve()
    temporary, cache = runtime / 'tmp', runtime / 'cupy_cache'
    temporary.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = os.environ['TMP'] = str(temporary)
    os.environ['CUPY_CACHE_DIR'] = str(cache)
    tempfile.tempdir = str(temporary)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(name, '4')
    if cuda_path is not None:
        toolkit = Path(cuda_path).expanduser().resolve()
        if not toolkit.is_dir():
            raise ValueError(f'CUDA toolkit directory does not exist: {toolkit}')
        os.environ['CUDA_PATH'] = str(toolkit)
    if os.name == 'nt' and configure_windows_dlls:
        nvidia = Path(sys.prefix) / 'Lib' / 'site-packages' / 'nvidia'
        wheel = nvidia / 'cu13'
        if cuda_path is None and 'CUDA_PATH' not in os.environ and wheel.is_dir():
            os.environ['CUDA_PATH'] = str(wheel)
        directories = list(nvidia.glob('**/bin/x86_64')) if nvidia.is_dir() else []
        if cuda_path is not None:
            directories.extend((Path(cuda_path) / 'bin', Path(cuda_path) / 'bin' / 'x64'))
        for directory in dict.fromkeys(directories):
            if directory.is_dir():
                _dll_handles.append(os.add_dll_directory(str(directory)))
    _runtime_directory = runtime
    return runtime
