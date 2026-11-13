# src/napari_deeplabcut/_tests/tracking/test_memory.py

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from napari_deeplabcut.tracking.core import memory
from napari_deeplabcut.tracking.core.data import TrackingWorkerData
from napari_deeplabcut.tracking.core.models import Cotracker3, TrackingModel


class _LazyVideo:
    """Stands in for a dask array: has shape/dtype, is not an ndarray, must not be read."""

    def __init__(self, shape, dtype=np.uint8):
        self.shape = shape
        self.dtype = np.dtype(dtype)

    def __array__(self, *args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("memory estimate must not materialize the video")


def _cfg(video) -> TrackingWorkerData:
    return TrackingWorkerData(
        tracker_name=Cotracker3.name,
        video=video,
        keypoints=np.zeros((2, 3)),
        keypoint_features=pd.DataFrame({"label": ["a", "b"]}),
        keypoint_range=(0, int(video.shape[0])),
        backward_tracking=False,
    )


def test_base_estimate_is_none_by_default():
    assert TrackingModel.estimate_peak_memory_bytes(_cfg(np.zeros((2, 4, 4, 3), np.uint8)), "cpu") is None


def test_cotracker_estimate_scales_with_frames_and_does_not_read_video():
    small = Cotracker3.estimate_peak_memory_bytes(_cfg(_LazyVideo((10, 480, 640, 3))), "cpu")
    large = Cotracker3.estimate_peak_memory_bytes(_cfg(_LazyVideo((100, 480, 640, 3))), "cpu")
    assert small is not None and large is not None
    assert large == pytest.approx(10 * small)


def test_cotracker_estimate_counts_device_copy_and_materialization():
    shape = (10, 480, 640, 3)
    n = int(np.prod(shape))
    eager_cpu = Cotracker3.estimate_peak_memory_bytes(_cfg(np.zeros(shape, np.uint8)), "cpu")
    lazy_cpu = Cotracker3.estimate_peak_memory_bytes(_cfg(_LazyVideo(shape)), "cpu")
    lazy_cuda = Cotracker3.estimate_peak_memory_bytes(_cfg(_LazyVideo(shape)), "cuda")
    assert lazy_cpu - eager_cpu == n  # uint8 materialization
    assert lazy_cuda - lazy_cpu == n  # uint8 copy on device


def test_check_memory_budget_warns_when_estimate_exceeds_available(monkeypatch):
    cfg = _cfg(_LazyVideo((1000, 1080, 1920, 3)))
    monkeypatch.setattr(memory, "available_memory_bytes", lambda device: 1024**3)  # 1 GB free

    msg = memory.check_memory_budget(Cotracker3, cfg, device="cpu")

    assert msg is not None
    assert "1000 frames" in msg
    assert "RAM" in msg


def test_check_memory_budget_silent_when_it_fits(monkeypatch):
    cfg = _cfg(_LazyVideo((5, 64, 64, 3)))
    monkeypatch.setattr(memory, "available_memory_bytes", lambda device: 64 * 1024**3)

    assert memory.check_memory_budget(Cotracker3, cfg, device="cuda") is None


def test_check_memory_budget_silent_without_estimate_or_measurement(monkeypatch):
    cfg = _cfg(_LazyVideo((1000, 1080, 1920, 3)))

    monkeypatch.setattr(memory, "available_memory_bytes", lambda device: 1)
    assert memory.check_memory_budget(TrackingModel, cfg, device="cpu") is None

    monkeypatch.setattr(memory, "available_memory_bytes", lambda device: None)
    assert memory.check_memory_budget(Cotracker3, cfg, device="cpu") is None


def test_check_memory_budget_uses_gpu_wording_on_cuda(monkeypatch):
    cfg = _cfg(_LazyVideo((1000, 1080, 1920, 3)))
    monkeypatch.setattr(memory, "available_memory_bytes", lambda device: 1024**3)

    msg = memory.check_memory_budget(Cotracker3, cfg, device="cuda")

    assert msg is not None and "GPU memory" in msg
