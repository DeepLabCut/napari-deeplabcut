import importlib.util
import logging
import os

import numpy as np

from napari_deeplabcut.tracking.core.data import RawModelOutputs, TrackingModelInputs
from napari_deeplabcut.tracking.core.models.base import PointQueryTracker, register_backbone

logger = logging.getLogger(__name__)

VIMO_HUB_REPO = "CompVis/vimo-tracker:v0.1.0"
VIMO_HF_REPO = "CompVis/vimo-tracker"
VIMO_HF_REVISION = "v0.1.0"
VIMO_HUB_DEPENDENCIES = ("torchvision", "einops", "safetensors", "huggingface_hub")

_VIMO_INFO = (
    '<a href="https://arxiv.org/abs/2612.13468">Robust, Then Precise: '
    "Making Video Models Great Point Trackers</a> (Bauer and Ommer, 2026).<br>"
    '<a href="https://compvis.github.io/vimo-tracker">Project page</a>, '
    '<a href="https://github.com/CompVis/vimo-tracker">code</a>.<br><br>'
    'Weights: <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>, '
    "non-commercial use only."
)


def _cuda_bf16_available() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


class _VimoTracker(PointQueryTracker):
    hub_entry: str
    weight_files: tuple[str, ...]
    download_size: str

    @classmethod
    def requirement_error(cls) -> str | None:
        missing = [name for name in VIMO_HUB_DEPENDENCIES if importlib.util.find_spec(name) is None]
        if not missing:
            return None
        hints = []
        if "torchvision" in missing:
            import torch

            hints.append(
                f"Install the torchvision build matching torch {torch.__version__} "
                "(https://pytorch.org/get-started/locally/)."
                "We cannot install it as it could silently update torch and break your CUDA installation."
            )
        if set(missing) - {"torchvision"}:
            hints.append("Install the other missing packages with `pip install napari-deeplabcut[tracking]`.")
        return f"{cls.name} needs these packages: {', '.join(missing)}. " + " ".join(hints)

    @classmethod
    def pending_download(cls) -> str | None:
        if os.environ.get("VIMO_WEIGHTS"):
            return None
        from huggingface_hub import try_to_load_from_cache

        cached = [try_to_load_from_cache(VIMO_HF_REPO, f, revision=VIMO_HF_REVISION) for f in cls.weight_files]
        if all(isinstance(path, str) for path in cached):
            return None
        return (
            f"{cls.name} will download {cls.download_size} of weights from Hugging Face "
            f"({VIMO_HF_REPO}) into the Hugging Face cache.<br><br>"
            'The weights are licensed <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>: '
            "non-commercial use only."
        )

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


vimo_fast = "VimoTracker [Fast]"


@register_backbone(vimo_fast)
class VimoFast(_VimoTracker):
    name = vimo_fast
    hub_entry = "fast"
    weight_files = ("student_tapnextpp.safetensors",)
    download_size = "978 MB"
    info_text = (
        "VimoTracker fast: TAPNext++ student distilled from VimoTracker cosmos.<br><br>"
        "Downloads 978 MB of weights on first use.<br><br>" + _VIMO_INFO
    )


vimo_cosmos = "VimoTracker [Cosmos]"


@register_backbone(vimo_cosmos)
class VimoCosmos(_VimoTracker):
    name = vimo_cosmos
    hub_entry = "cosmos"
    weight_files = ("tracker_cosmos.safetensors", "refiner_cosmos.safetensors")
    download_size = "3.8 GB"
    info_text = (
        "VimoTracker cosmos: Cosmos-Predict2.5-2B video model tracker with refiner.<br><br>"
        "Needs a CUDA GPU with bf16 support and about 13 GB of memory.<br><br>"
        "Downloads 3.8 GB of weights on first use.<br><br>" + _VIMO_INFO
    )

    @classmethod
    def requirement_error(cls) -> str | None:
        error = super().requirement_error()
        if error is None and not _cuda_bf16_available():
            error = f"{cls.name} needs a CUDA GPU with bf16 support."
        return error

    def auto_set_device(self):
        if not _cuda_bf16_available():
            raise RuntimeError(f"{self.name} needs a CUDA GPU with bf16 support.")
        self.device = "cuda"
        return self.device
