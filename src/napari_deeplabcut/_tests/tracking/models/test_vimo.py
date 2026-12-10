import importlib.util

import huggingface_hub
import numpy as np
import pytest
import torch

from napari_deeplabcut.tracking.core.models import AVAILABLE_TRACKERS, VimoCosmos, VimoFast
from napari_deeplabcut.tracking.core.models.vimo import VIMO_HF_REPO, VIMO_HF_REVISION, VIMO_HUB_REPO


class _StaticVimo:
    """Stands in for a loaded Vimo tracker: every query stays at its position."""

    def __init__(self):
        self.calls = []

    def __call__(self, video, queries):
        self.calls.append((video, queries))
        n_frames = video.shape[0]
        tracks = queries[:, 1:3].expand(n_frames, -1, -1).clone().to(torch.bfloat16)
        visible = torch.ones(n_frames, queries.shape[0], dtype=torch.bool)
        return tracks, visible


def _tracker(cls):
    tracker = cls.__new__(cls)
    tracker.model = _StaticVimo()
    return tracker


def test_vimo_trackers_are_registered():
    assert AVAILABLE_TRACKERS[VimoFast.name]["class"] is VimoFast
    assert AVAILABLE_TRACKERS[VimoCosmos.name]["class"] is VimoCosmos


@pytest.mark.parametrize("cls", [VimoFast, VimoCosmos])
def test_vimo_load_model_uses_pinned_hub_entry_and_device(cls, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: calls.append((args, kwargs)))

    cls.__new__(cls).load_model("cpu")

    assert calls == [((VIMO_HUB_REPO, cls.hub_entry), {"trust_repo": True, "device": "cpu"})]


@pytest.mark.parametrize("backward_tracking", [False, True])
def test_vimo_round_trip_returns_napari_rows(track_worker_inputs, backward_tracking):
    video = np.arange(5 * 4 * 4 * 3, dtype=np.uint8).reshape(5, 4, 4, 3)
    track_worker_inputs.video = video[::-1] if backward_tracking else video
    track_worker_inputs.backward_tracking = backward_tracking
    tracker = _tracker(VimoFast)

    inputs = tracker.prepare_inputs(track_worker_inputs)
    raw = tracker.run(inputs, progress_callback=lambda *_: None, stop_callback=lambda: False)
    output = tracker.prepare_outputs(raw, track_worker_inputs)

    seen_video, seen_queries = tracker.model.calls[0]
    np.testing.assert_array_equal(seen_video.numpy(), track_worker_inputs.video)
    np.testing.assert_array_equal(seen_queries.numpy(), [[0, 20, 10], [0, 40, 30]])

    expected = [[frame, *seed[1:]] for frame in range(5) for seed in track_worker_inputs.keypoints]
    np.testing.assert_array_equal(output.keypoints, expected)
    assert tracker.validate_outputs(inputs, output) == (True, "")


def test_vimo_run_returns_none_when_stopped(track_worker_inputs):
    tracker = _tracker(VimoFast)
    inputs = tracker.prepare_inputs(track_worker_inputs)

    assert tracker.run(inputs, progress_callback=lambda *_: None, stop_callback=lambda: True) is None
    assert tracker.model.calls == []


@pytest.mark.parametrize(("cuda", "bf16"), [(False, False), (True, False)])
def test_vimo_cosmos_refuses_without_cuda_bf16(monkeypatch, cuda, bf16):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_, **__: bf16)

    with pytest.raises(RuntimeError, match="bf16"):
        VimoCosmos.__new__(VimoCosmos).auto_set_device()


def test_vimo_cosmos_uses_cuda_with_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *_, **__: True)

    assert VimoCosmos.__new__(VimoCosmos).auto_set_device() == "cuda"


def test_vimo_requirement_error_names_missing_packages(monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "einops" else find_spec(name, *a))

    assert "einops" in VimoFast.requirement_error()


def test_vimo_requirement_error_points_torchvision_to_matching_torch_build(monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "torchvision" else find_spec(name, *a)
    )

    error = VimoFast.requirement_error()

    assert f"torch {torch.__version__}" in error
    assert "[tracking]" not in error


def test_vimo_fast_has_no_requirement_error_when_installed(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object())

    assert VimoFast.requirement_error() is None


def test_vimo_cosmos_requirement_error_without_cuda_bf16(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert "bf16" in VimoCosmos.requirement_error()


@pytest.mark.parametrize("cls", [VimoFast, VimoCosmos])
def test_vimo_pending_download_until_all_weights_cached(cls, monkeypatch):
    cached = set()

    def from_cache(repo_id, filename, revision=None):
        assert (repo_id, revision) == (VIMO_HF_REPO, VIMO_HF_REVISION)
        return f"/cache/{filename}" if filename in cached else None

    monkeypatch.delenv("VIMO_WEIGHTS", raising=False)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", from_cache)

    assert cls.download_size in cls.pending_download()
    cached.update(cls.weight_files[1:])
    assert cls.pending_download() is not None
    cached.update(cls.weight_files)
    assert cls.pending_download() is None


def test_vimo_pending_download_skipped_with_local_weights(monkeypatch):
    monkeypatch.setenv("VIMO_WEIGHTS", "/weights")

    assert VimoFast.pending_download() is None
