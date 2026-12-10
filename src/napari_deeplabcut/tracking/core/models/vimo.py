import logging

import numpy as np

from napari_deeplabcut.tracking.core.data import RawModelOutputs, TrackingModelInputs
from napari_deeplabcut.tracking.core.models.base import PointQueryTracker, register_backbone

logger = logging.getLogger(__name__)

VIMO_HUB_REPO = "CompVis/vimo-tracker:v0.1.0"

_VIMO_INFO = (
    '<a href="https://arxiv.org/abs/2612.13468">Robust, Then Precise: '
    "Making Video Models Great Point Trackers</a> (Bauer and Ommer, 2026). "
    '<a href="https://compvis.github.io/vimo-tracker">Project page</a>, '
    '<a href="https://github.com/CompVis/vimo-tracker">code</a>.<br>'
    'Weights: <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>, '
    "non-commercial use only."
)


class _VimoTracker(PointQueryTracker):
    hub_entry: str

    def load_model(self, device: str):
        import torch

        return torch.hub.load(VIMO_HUB_REPO, self.hub_entry, trust_repo=True, device=device)

    def run(self, inputs: TrackingModelInputs, progress_callback, stop_callback) -> RawModelOutputs:
        import torch

        if stop_callback():
            return None

        video = torch.from_numpy(np.ascontiguousarray(inputs.video))
        queries = torch.from_numpy(inputs.keypoints).float()

        total_frames = int(inputs.video.shape[0])
        progress_callback(0, 0)

        tracks, visible = self.model(video, queries)

        progress_callback(total_frames, total_frames)

        if stop_callback():
            return None

        return RawModelOutputs(
            keypoints=tracks.detach().float().cpu().numpy(),
            keypoint_features={"visibility": visible.detach().cpu().numpy()},
        )


vimo_fast = "VimoTracker fast"


@register_backbone(vimo_fast)
class VimoFast(_VimoTracker):
    name = vimo_fast
    hub_entry = "fast"
    info_text = (
        "VimoTracker fast: TAPNext++ student distilled from VimoTracker cosmos. "
        "Downloads 978 MB of weights on first use.<br>" + _VIMO_INFO
    )


vimo_cosmos = "VimoTracker cosmos"


@register_backbone(vimo_cosmos)
class VimoCosmos(_VimoTracker):
    name = vimo_cosmos
    hub_entry = "cosmos"
    info_text = (
        "VimoTracker cosmos: Cosmos-Predict2.5-2B video model tracker with refiner. "
        "Needs a CUDA GPU with bf16 support and about 13 GB of memory. "
        "Downloads 3.8 GB of weights on first use.<br>" + _VIMO_INFO
    )

    def auto_set_device(self):
        import torch

        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            raise RuntimeError(f"{self.name} needs a CUDA GPU with bf16 support.")
        self.device = "cuda"
        return self.device
