import logging
import os

import numpy as np

from napari_deeplabcut.tracking.core.data import RawModelOutputs, TrackingModelInputs
from napari_deeplabcut.tracking.core.models.base import PointQueryTracker, register_backbone

logger = logging.getLogger(__name__)

COTRACKER_HUB_REPO = "facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
COTRACKER3_OFFLINE_WEIGHTS = "scaled_offline.pth"
COTRACKER3_ONLINE_WEIGHTS = "scaled_online.pth"

_COTRACKER_INFO = (
    '<a href="https://arxiv.org/abs/2410.11831">CoTracker3: Simpler and Better Point Tracking by '
    "Pseudo-Labelling Real Videos</a> (Karaev et al., 2024). "
    '<a href="https://cotracker3.github.io/">Project page</a>.<br>'
    'Weights: <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>, '
    "non-commercial use only."
)


# pragma: no cover
ct3 = "Cotracker 3 [Offline]"


@register_backbone(ct3)
class Cotracker3(PointQueryTracker):
    name = ct3
    hub_entry = "cotracker3_offline"
    weights = COTRACKER3_OFFLINE_WEIGHTS
    info_warning = True
    info_text = (
        "Cotracker 3 offline: sees the whole frame range at once. "
        "<b>Memory grows with the number of frames, expect about 16 GB for 150 frames, "
        "so long frame ranges may exhaust GPU memory or RAM.</b> "
        "Use Cotracker 3 [Online] for long ranges. "
        "Downloads 102 MB of weights on first use.<br>" + _COTRACKER_INFO
    )

    def __init__(self, cfg):
        super().__init__(cfg)

    @classmethod
    def pending_download(cls) -> str | None:
        import torch

        if os.path.isfile(os.path.join(torch.hub.get_dir(), "checkpoints", cls.weights)):
            return None
        return (
            f"{cls.name} will download 102 MB of weights from Hugging Face "
            "(facebook/cotracker3) into the torch hub cache.<br><br>"
            'The weights are licensed <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>: '
            "non-commercial use only."
        )

    def load_model(self, device: str):
        import torch

        model = torch.hub.load(
            COTRACKER_HUB_REPO,
            self.hub_entry,
            skip_validation=True,
        ).to(device)
        model.eval()
        return model

    def run(self, inputs: TrackingModelInputs, progress_callback, stop_callback) -> RawModelOutputs:
        import torch

        if stop_callback():
            return None

        # inputs.video is (T, H, W, C)
        video = (
            torch.from_numpy(inputs.video).to(self.device).float().permute(0, 3, 1, 2)[None]  # -> (1, T, C, H, W)
        )

        # inputs.keypoints is (K, 3), already converted in prepare_inputs()
        queries = torch.from_numpy(inputs.keypoints).to(self.device).float()[None]  # -> (1, K, 3)

        total_frames = int(inputs.video.shape[0])
        # does not support intermediate progress updates,
        # so we just set to unknown state at the start and 100% at the end.
        progress_callback(0, 0)

        with torch.inference_mode():
            pred_tracks, pred_visibility = self.model(
                video,
                queries=queries,
            )

        if pred_tracks is None or pred_visibility is None:
            raise RuntimeError("CoTracker offline returned no predictions for the provided clip and queries.")

        progress_callback(total_frames, total_frames)

        if stop_callback():
            return None

        return _raw_outputs(pred_tracks, pred_visibility)


ct3_online = "Cotracker 3 [Online]"


@register_backbone(ct3_online)
class Cotracker3Online(Cotracker3):
    name = ct3_online
    hub_entry = "cotracker3_online"
    weights = COTRACKER3_ONLINE_WEIGHTS
    info_warning = False
    info_text = (
        "Cotracker 3 online: tracks in sliding windows of 16 frames, so memory does not grow with the number of "
        "frames. Slightly less accurate than offline through occlusions, since each window only sees past frames. "
        "Downloads 102 MB of weights on first use.<br>" + _COTRACKER_INFO
    )

    def run(self, inputs: TrackingModelInputs, progress_callback, stop_callback) -> RawModelOutputs:
        import torch

        if stop_callback():
            return None

        video = np.asarray(inputs.video)
        total_frames = int(video.shape[0])
        step = int(self.model.step)
        padded_frames = max(2 * step, -(-total_frames // step) * step)  # full windows only, trimmed after
        if padded_frames > total_frames:
            video = np.concatenate([video, np.repeat(video[-1:], padded_frames - total_frames, axis=0)])

        def window(start: int):
            chunk = np.ascontiguousarray(video[start : start + 2 * step])
            return torch.from_numpy(chunk).to(self.device).float().permute(0, 3, 1, 2)[None]  # (1, T, C, H, W)

        queries = torch.from_numpy(inputs.keypoints).to(self.device).float()[None]  # (1, K, 3)
        progress_callback(0, total_frames)

        pred_tracks = pred_visibility = None
        with torch.inference_mode():
            self.model(video_chunk=window(0), is_first_step=True, queries=queries, add_support_grid=True)
            for start in range(0, len(video) - step, step):
                if stop_callback():
                    return None
                pred_tracks, pred_visibility = self.model(video_chunk=window(start), add_support_grid=True)
                progress_callback(min(start + 2 * step, total_frames), total_frames)

        if pred_tracks is None or pred_tracks.shape[1] < total_frames:
            raise RuntimeError("CoTracker online returned fewer frames than the provided clip.")

        return _raw_outputs(pred_tracks[:, :total_frames], pred_visibility[:, :total_frames])


def _raw_outputs(pred_tracks, pred_visibility) -> RawModelOutputs:
    tracks = pred_tracks.detach().cpu().numpy()
    visibility = pred_visibility.detach().cpu().numpy()

    # Normalize shapes:
    # expected from model: (1, T, K, 2) and (1, T, K, 1) or similar
    if tracks.ndim == 4 and tracks.shape[0] == 1:
        tracks = tracks[0]  # -> (T, K, 2)

    if visibility.ndim == 4 and visibility.shape[0] == 1:
        visibility = visibility[0]  # -> (T, K, 1)

    if visibility.ndim == 3 and visibility.shape[-1] == 1:
        visibility = visibility[..., 0]  # -> (T, K)

    return RawModelOutputs(
        keypoints=tracks,
        keypoint_features={"visibility": visibility},
    )
