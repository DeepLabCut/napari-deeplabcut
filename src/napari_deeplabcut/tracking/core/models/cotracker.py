import logging

import numpy as np

from napari_deeplabcut.tracking.core.data import RawModelOutputs, TrackingModelInputs
from napari_deeplabcut.tracking.core.models.base import PointQueryTracker, register_backbone

logger = logging.getLogger(__name__)


# pragma: no cover
ct3 = "Cotracker 3"


@register_backbone(ct3)
class Cotracker3(PointQueryTracker):
    name = ct3
    info_text = (
        "Cotracker 3 model from Facebook Research.\n"
        "See https://cotracker3.github.io/ and CoTracker3: "
        "Simpler and Better Point Tracking by "
        "Pseudo-Labelling Real Videos by Karaev et al., 2024."
    )

    def __init__(self, cfg):
        super().__init__(cfg)

    def load_model(self, device: str):
        import torch

        model = torch.hub.load(
            "facebookresearch/co-tracker",
            "cotracker3_offline",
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

    def _process_step(self, window_frames, is_first_step, queries):
        """
        Internal helper for chunked processing.
        """
        import torch

        video_chunk = (
            torch.tensor(np.stack(window_frames[-self.model.step * 2 :]), device=self.device)
            .float()
            .permute(0, 3, 1, 2)[None]
        )  # (1, T, 3, H, W)
        logger.debug(f"Video chunk shape: {video_chunk.shape}, Queries shape: {queries.shape}")
        return self.model(
            video_chunk,
            is_first_step=is_first_step,
            queries=queries[None],
            add_support_grid=True,
        )
