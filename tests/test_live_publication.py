"""Lossless, nonblocking and bounded live DCD publication regressions.

The small binary reader avoids optional MDAnalysis/CUDA dependencies.
"""
from __future__ import annotations

import errno
import os
import struct
import threading
import time

import numpy as np
import pytest

from FMBD.observer._live_dcd import LiveDCDFile, LiveDCDPublisher


def _record(stream):
    marker = stream.read(4)
    if not marker:
        return None
    assert len(marker) == 4
    length, = struct.unpack("<i", marker)
    assert length >= 0
    payload = stream.read(length)
    assert len(payload) == length
    assert stream.read(4) == marker
    return payload


def _read_dcd(path):
    with path.open("rb") as stream:
        header = _record(stream)
        assert header[:4] == b"CORD"
        count, = struct.unpack_from("<i", header, 4)
        steps, = struct.unpack_from("<i", header, 16)
        assert count == steps
        assert _record(stream) is not None  # title
        n_atoms, = struct.unpack("<i", _record(stream))
        frames = []
        for _ in range(count):
            axes = []
            for axis in range(3):
                payload = _record(stream)
                assert payload is not None and len(payload) == n_atoms * 4
                axes.append(np.frombuffer(payload, dtype="<f4").copy())
            frames.append(np.stack(axes, axis=-1))
        # A publication must contain exactly the pinned complete-frame prefix.
        assert stream.read(1) == b""
    return np.stack(frames) if frames else np.empty((0, n_atoms, 3))


def _writer(tmp_path):
    writer = LiveDCDFile(tmp_path/"trajectory.dcd", 2, 5.0)
    xyz = np.arange(6, dtype=float).reshape(2, 3)
    writer.append(xyz)
    return writer, xyz


def _wait_idle(publisher, timeout=5.0):
    deadline = time.monotonic() + timeout
    while publisher.status["running"]:
        if time.monotonic() >= deadline:
            pytest.fail("background publication did not complete")
        time.sleep(0.001)


def test_pinned_publication_excludes_later_frames_and_patches_header(tmp_path):
    writer, xyz = _writer(tmp_path)
    writer.append(xyz+1)
    snapshot = writer.pin_snapshot()
    assert snapshot[0] == 2
    writer.append(xyz+2)
    assert writer.publish(snapshot=snapshot)
    assert writer.path.stat().st_size == snapshot[1]
    np.testing.assert_array_equal(_read_dcd(writer.path), np.stack([xyz, xyz+1]))
    np.testing.assert_array_equal(_read_dcd(writer.journal), np.stack([xyz, xyz+1, xyz+2]))


def test_async_copy_does_not_block_append_and_has_no_unbounded_queue(tmp_path, monkeypatch):
    writer, xyz = _writer(tmp_path)
    assert writer.publish()
    writer.append(xyz+1)
    publisher = LiveDCDPublisher(writer, min_interval_s=60.0)
    copying, release = threading.Event(), threading.Event()
    original = writer.publish
    calls = []

    def blocked(destination=None, *, snapshot=None):
        calls.append((threading.get_ident(), snapshot))
        copying.set()
        assert release.wait(5.0), "test failed to release background copier"
        return original(destination, snapshot=snapshot)

    monkeypatch.setattr(writer, "publish", blocked)
    try:
        assert publisher.request()
        assert copying.wait(5.0)
        # The request returned while publication is deliberately unfinished.
        assert copying.is_set() and not release.is_set()
        assert calls[0][0] != threading.get_ident()
        writer.append(xyz+2)
        assert writer.frame_count == 3
        for _ in range(20):
            assert not publisher.request(force=True)
        assert len(calls) == 1
        np.testing.assert_array_equal(_read_dcd(writer.path), xyz[None])
        release.set()
        _wait_idle(publisher)
        assert len(calls) == 1  # no deferred copy queue
        np.testing.assert_array_equal(_read_dcd(writer.path), np.stack([xyz, xyz+1]))
        assert publisher.finish()
        np.testing.assert_array_equal(_read_dcd(writer.path), np.stack([xyz, xyz+1, xyz+2]))
    finally:
        release.set()
        _wait_idle(publisher)


def test_append_stays_unlocked_while_the_actual_file_copy_is_paused(tmp_path, monkeypatch):
    from pathlib import Path
    writer, xyz = _writer(tmp_path)
    publisher = LiveDCDPublisher(writer)
    copying, release, appended = threading.Event(), threading.Event(), threading.Event()
    open_path = Path.open
    append_errors = []

    class PausedSource:
        def __init__(self, stream):
            self.stream = stream
            self.paused = False

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def read(self, size=-1):
            data = self.stream.read(size)
            if not self.paused:
                self.paused = True
                copying.set()
                assert release.wait(5.0)
            return data

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def delayed_open(path, mode="r", *args, **kwargs):
        stream = open_path(path, mode, *args, **kwargs)
        return PausedSource(stream) if path == writer.journal and mode == "rb" else stream

    def append_one():
        try:
            writer.append(xyz+1)
        except BaseException as error:
            append_errors.append(error)
        finally:
            appended.set()

    monkeypatch.setattr(Path, "open", delayed_open)
    thread = None
    try:
        assert publisher.request()
        assert copying.wait(5.0)
        thread = threading.Thread(target=append_one)
        thread.start()
        # This assertion happens INSIDE LiveDCDFile._publish's real source read,
        # so an accidental long-held append lock cannot hide behind a mock.
        assert appended.wait(1.0), "journal append blocked behind full-file copying"
        assert not append_errors
        assert not release.is_set()
        release.set()
        publisher.wait()
        assert publisher.finish()
        np.testing.assert_array_equal(_read_dcd(writer.path), np.stack([xyz, xyz+1]))
    finally:
        release.set()
        if thread is not None:
            thread.join(5.0)
        _wait_idle(publisher)


class _Clock:
    def __init__(self, now=100.0):
        self.now = float(now)
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self.now

    def advance(self, dt):
        with self.lock:
            self.now += dt


def test_adaptive_interval_respects_copy_budget_and_minimum(tmp_path, monkeypatch):
    writer, xyz = _writer(tmp_path)
    clock = _Clock()
    publisher = LiveDCDPublisher(writer, min_interval_s=10.0,
                                 copy_budget_fraction=0.1, clock=clock)
    original = writer.publish

    def measured(destination=None, *, snapshot=None):
        result = original(destination, snapshot=snapshot)
        clock.advance(2.0)
        return result

    monkeypatch.setattr(writer, "publish", measured)
    assert publisher.request()
    _wait_idle(publisher)
    # 2 seconds copying + 18 seconds waiting = at most 10% copy duty.
    assert publisher.status["next_due"] == pytest.approx(120.0)
    writer.append(xyz+1)
    clock.advance(17.999)
    assert not publisher.request()
    clock.advance(0.001)
    assert publisher.request()
    _wait_idle(publisher)
    assert publisher.status["next_due"] == pytest.approx(140.0)
    # Force bypasses the timer but does not queue behind a running copy.
    writer.append(xyz+2)
    assert publisher.request(force=True)
    _wait_idle(publisher)
    assert publisher.finish()


def test_minimum_interval_applies_when_copy_is_fast(tmp_path, monkeypatch):
    writer, xyz = _writer(tmp_path)
    clock = _Clock()
    publisher = LiveDCDPublisher(writer, min_interval_s=60.0,
                                 copy_budget_fraction=0.05, clock=clock)
    assert publisher.request()
    _wait_idle(publisher)
    assert publisher.status["next_due"] == pytest.approx(160.0)
    writer.append(xyz+1)
    clock.advance(59.0)
    assert not publisher.request()
    clock.advance(1.0)
    assert publisher.request()
    _wait_idle(publisher)
    assert publisher.finish()


def test_reader_lock_retains_previous_snapshot_and_final_fallback(tmp_path, monkeypatch):
    writer, xyz = _writer(tmp_path)
    assert writer.publish()
    writer.append(xyz+1)
    publisher = LiveDCDPublisher(writer)
    replace = os.replace

    def lock_public(source, destination):
        if os.fspath(destination) == os.fspath(writer.path):
            raise PermissionError("viewer has locked public trajectory")
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", lock_public)
    assert publisher.request()
    _wait_idle(publisher)
    np.testing.assert_array_equal(_read_dcd(writer.path), xyz[None])
    np.testing.assert_array_equal(_read_dcd(writer.journal), np.stack([xyz, xyz+1]))
    assert not publisher.finish()
    complete = tmp_path/"trajectory_complete.dcd"
    assert publisher.finish(complete)
    np.testing.assert_array_equal(_read_dcd(complete), np.stack([xyz, xyz+1]))
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("consumer", ["request", "finish"])
def test_background_io_error_is_observed_by_owner(tmp_path, monkeypatch, consumer):
    writer, xyz = _writer(tmp_path)
    publisher = LiveDCDPublisher(writer)

    def fail(destination=None, *, snapshot=None):
        raise OSError(errno.ENOSPC, "simulated disk full")

    monkeypatch.setattr(writer, "publish", fail)
    assert publisher.request()
    _wait_idle(publisher)
    writer.append(xyz+1)  # append journal remains independently usable
    with pytest.raises(RuntimeError, match="Background DCD publication failed") as captured:
        getattr(publisher, consumer)()
    assert isinstance(captured.value.__cause__, OSError)
    assert captured.value.__cause__.errno == errno.ENOSPC
    assert "simulated disk full" in str(captured.value.__cause__)
    assert writer.frame_count == 2
    np.testing.assert_array_equal(_read_dcd(writer.journal), np.stack([xyz, xyz+1]))


def test_finish_waits_for_copy_then_publishes_latest_complete_frame(tmp_path, monkeypatch):
    writer, xyz = _writer(tmp_path)
    publisher = LiveDCDPublisher(writer)
    started, release, done = threading.Event(), threading.Event(), threading.Event()
    original = writer.publish
    results, errors = [], []
    calls = 0

    def first_copy_waits(destination=None, *, snapshot=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(5.0)
        return original(destination, snapshot=snapshot)

    def finalize():
        try:
            results.append(publisher.finish())
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    monkeypatch.setattr(writer, "publish", first_copy_waits)
    thread = None
    try:
        assert publisher.request()
        assert started.wait(5.0)
        writer.append(xyz+1)
        thread = threading.Thread(target=finalize)
        thread.start()
        assert not done.wait(0.05)
        release.set()
        assert done.wait(5.0)
        assert not errors
        assert results == [True]
        np.testing.assert_array_equal(_read_dcd(writer.path), np.stack([xyz, xyz+1]))
        assert calls == 2
    finally:
        release.set()
        if thread is not None:
            thread.join(5.0)
        _wait_idle(publisher)


@pytest.mark.parametrize("options", [
    {"min_interval_s": -1}, {"min_interval_s": float("nan")},
    {"copy_budget_fraction": 0}, {"copy_budget_fraction": 1.1},
    {"copy_budget_fraction": float("nan")},
])
def test_invalid_publication_policy_is_rejected(tmp_path, options):
    writer, _ = _writer(tmp_path)
    with pytest.raises(ValueError):
        LiveDCDPublisher(writer, **options)


def test_an_older_pinned_snapshot_cannot_replace_a_newer_publication(tmp_path):
    writer, xyz = _writer(tmp_path)
    old = writer.pin_snapshot()
    writer.append(xyz+1)
    assert writer.publish()
    assert writer.publish(snapshot=old)
    np.testing.assert_array_equal(_read_dcd(writer.path), np.stack([xyz,xyz+1]))
