# src/napari_deeplabcut/_tests/tracking/models/test_cotracker.py

import numpy as np
import pytest
import torch

from napari_deeplabcut.tracking.core.data import TrackingModelInputs
from napari_deeplabcut.tracking.core.models import Cotracker3, Cotracker3Online
from napari_deeplabcut.tracking.core.models.cotracker import (
    COTRACKER3_OFFLINE_WEIGHTS,
    COTRACKER3_ONLINE_WEIGHTS,
    COTRACKER_HUB_REPO,
)


@pytest.mark.parametrize(
    ("cls", "entry"), [(Cotracker3, "cotracker3_offline"), (Cotracker3Online, "cotracker3_online")]
)
def test_cotracker3_load_model_uses_pinned_hub_commit(monkeypatch, cls, entry):
    calls = []

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    def fake_load(*args, **kwargs):
        calls.append((args, kwargs))
        return _Model()

    monkeypatch.setattr(torch.hub, "load", fake_load)

    cls.__new__(cls).load_model("cpu")

    assert calls == [((COTRACKER_HUB_REPO, entry), {"skip_validation": True})]


@pytest.mark.parametrize(
    ("cls", "weights"), [(Cotracker3, COTRACKER3_OFFLINE_WEIGHTS), (Cotracker3Online, COTRACKER3_ONLINE_WEIGHTS)]
)
def test_cotracker3_pending_download_until_weights_cached(monkeypatch, tmp_path, cls, weights):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))

    assert "102 MB" in cls.pending_download()

    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / weights).write_bytes(b"")

    assert cls.pending_download() is None


class _FakeOnlinePredictor:
    """Online CoTracker stand-in: accumulates frames window by window; each track is its frame index."""

    step = 8

    def __init__(self):
        self.windows = []

    def __call__(self, video_chunk, is_first_step=False, queries=None, add_support_grid=False):
        if is_first_step:
            self.queries, self.seen = queries, 0
            return None, None
        self.windows.append(video_chunk.shape[1])
        self.seen = self.seen + self.step if self.windows[1:] else video_chunk.shape[1]
        k = self.queries.shape[1]
        frames = torch.arange(self.seen, dtype=torch.float32)[None, :, None, None].expand(1, self.seen, k, 2)
        return frames.clone(), torch.ones(1, self.seen, k, dtype=torch.bool)  # (B, T, K), as the real predictor


@pytest.mark.parametrize("n_frames", [5, 16, 37])
def test_cotracker3_online_tracks_every_frame_window_by_window(n_frames):
    model = Cotracker3Online.__new__(Cotracker3Online)
    model.device, model.model = "cpu", _FakeOnlinePredictor()
    inputs = TrackingModelInputs(
        video=np.zeros((n_frames, 4, 6, 3), dtype=np.uint8),
        keypoints=np.array([[0.0, 1.0, 2.0], [0.0, 3.0, 1.0]]),
        metadata={},
    )
    progress = []

    out = model.run(inputs, lambda done, total: progress.append((done, total)), lambda: False)

    assert out.keypoints.shape == (n_frames, 2, 2)
    assert out.keypoint_features["visibility"].shape == (n_frames, 2)
    assert np.array_equal(out.keypoints[:, 0, 0], np.arange(n_frames))
    assert set(model.model.windows) == {16}
    assert progress[-1] == (n_frames, n_frames)


def test_cotracker3_online_stops_between_windows():
    model = Cotracker3Online.__new__(Cotracker3Online)
    model.device, model.model = "cpu", _FakeOnlinePredictor()
    inputs = TrackingModelInputs(
        video=np.zeros((40, 4, 6, 3), dtype=np.uint8), keypoints=np.array([[0.0, 1.0, 2.0]]), metadata={}
    )
    calls = iter([False, False, True])

    assert model.run(inputs, lambda *_: None, lambda: next(calls, True)) is None
    assert len(model.model.windows) == 1
