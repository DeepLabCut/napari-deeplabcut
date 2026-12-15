# src/napari_deeplabcut/_tests/tracking/models/test_cotracker.py

import torch

from napari_deeplabcut.tracking.core.models import Cotracker3
from napari_deeplabcut.tracking.core.models.cotracker import COTRACKER3_WEIGHTS, COTRACKER_HUB_REPO


def test_cotracker3_load_model_uses_pinned_hub_commit(monkeypatch):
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

    Cotracker3.__new__(Cotracker3).load_model("cpu")

    assert calls == [((COTRACKER_HUB_REPO, "cotracker3_offline"), {"skip_validation": True})]


def test_cotracker3_pending_download_until_weights_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))

    assert "102 MB" in Cotracker3.pending_download()

    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / COTRACKER3_WEIGHTS).write_bytes(b"")

    assert Cotracker3.pending_download() is None
