# src/napari_deeplabcut/_tests/tracking/test_memory.py

from __future__ import annotations

import numpy as np
import pytest

from napari_deeplabcut.tracking.core import memory
from napari_deeplabcut.tracking.core.models import Cotracker3, TrackingModel

GB = 1024**3


class _LazyVideo:
    """Stands in for a dask array: has shape/dtype, is not an ndarray, must not be read."""

    def __init__(self, shape, dtype=np.uint8):
        self.shape = shape
        self.dtype = np.dtype(dtype)

    def __array__(self, *args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("memory checks must not materialize the video")


class _LinearTracker:
    """1 GB per frame on the CPU."""

    name = "linear"

    @classmethod
    def preferred_device(cls):
        return "cpu"

    @classmethod
    def estimate_memory_bytes(cls, video, n_frames, n_queries, device):
        return n_frames * GB


@pytest.fixture
def ram(monkeypatch):
    """Set the measured RAM (GB) for both total and free."""

    def _set(gb):
        monkeypatch.setattr(memory, "available_memory", lambda device, kind: int(gb * GB))
        monkeypatch.setattr(memory, "_total_memory", lambda device: int(gb * GB))

    return _set


def test_assess_memory_reports_tight_over_and_max_frames(ram):
    ram(10)
    a = memory.assess_memory(_LinearTracker, None, n_frames=20, n_queries=2, kind="free")
    assert a.over and a.tight
    assert a.max_frames == 8  # 8 GB <= 0.8 * 10 GB
    assert "20 frames" in a.message() and "About 8 frames fit" in a.message()

    a = memory.assess_memory(_LinearTracker, None, n_frames=9, n_queries=2, kind="total")
    assert a.tight and not a.over

    a = memory.assess_memory(_LinearTracker, None, n_frames=5, n_queries=2, kind="free")
    assert not a.tight and a.max_frames == 5


def test_assess_memory_none_without_estimate_or_measurement(ram, monkeypatch):
    monkeypatch.setattr(TrackingModel, "preferred_device", classmethod(lambda cls: "cpu"))
    ram(1)
    assert memory.assess_memory(TrackingModel, None, 100, 2, "free") is None

    monkeypatch.setattr(memory, "available_memory", lambda device, kind: None)
    assert memory.assess_memory(_LinearTracker, None, 100, 2, "free") is None


def test_truncate_range_keeps_reference_frame():
    assert memory.truncate_range((10, 110), 30, backward=False) == (10, 40)
    assert memory.truncate_range((0, 101), 30, backward=True) == (71, 101)
    assert memory.truncate_range((10, 20), 50, backward=False) == (10, 20)


def test_cotracker_estimate_shape_only_and_growing():
    video = _LazyVideo((5000, 480, 640, 3))
    sizes = [Cotracker3.estimate_memory_bytes(video, n, 10, "cuda") for n in range(1, 600, 7)]
    assert sizes == sorted(sizes)
    # Time attention is quadratic: doubling a long range more than doubles memory.
    assert Cotracker3.estimate_memory_bytes(video, 4000, 10, "cuda") > 2.2 * Cotracker3.estimate_memory_bytes(
        video, 2000, 10, "cuda"
    )
    # Grayscale frames are not supported by run(): no estimate.
    assert Cotracker3.estimate_memory_bytes(_LazyVideo((10, 480, 640)), 10, 10, "cuda") is None


def test_cotracker_counts_host_copy_of_lazy_video_on_ram_devices():
    lazy, eager = _LazyVideo((10, 480, 640, 3)), np.zeros((1, 1, 1, 3), np.uint8)
    copy = 10 * 480 * 640 * 3
    assert (
        Cotracker3.estimate_memory_bytes(lazy, 10, 2, "cpu") - Cotracker3.estimate_memory_bytes(lazy, 10, 2, "cuda")
        == copy
    )
    assert Cotracker3.estimate_memory_bytes(eager, 10, 2, "cpu") == Cotracker3.estimate_memory_bytes(
        eager, 10, 2, "cuda"
    )
