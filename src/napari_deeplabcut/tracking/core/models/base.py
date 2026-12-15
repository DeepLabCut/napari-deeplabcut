import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from napari_deeplabcut.tracking.core.data import (
    RawModelOutputs,
    TrackingModelInputs,
    TrackingWorkerData,
    TrackingWorkerOutput,
    coerce_features_df,
    expand_query_features_over_time,
)

if TYPE_CHECKING:
    from napari_deeplabcut.tracking.core.models import TrackingModel

# List of available tracking models.
# Automatically populated via the @register_backbone decorator.
AVAILABLE_TRACKERS: dict[str, dict[str, Any]] = {}

logger = logging.getLogger(__name__)


def register_backbone(model_name: str):
    def decorator(cls):
        AVAILABLE_TRACKERS[model_name] = {
            "class": cls,
        }
        return cls

    return decorator


class TrackingModel(ABC):
    """Abstract base class for tracking models.
    Use this to add new tracking models.
    """

    # These fields must be set per model
    name: str
    info_text: str
    # If True, the model info button is outlined in yellow to draw attention to a caveat in `info_text`.
    info_warning: bool = False

    def __init__(self, cfg: "TrackingWorkerData"):
        super().__init__()
        self.cfg: TrackingWorkerData = cfg
        if not isinstance(cfg, TrackingWorkerData):
            raise ValueError("cfg must be an instance of TrackingWorkerData")

        self.device = self.auto_set_device()
        self.model = self.load_model(self.device)

    @classmethod
    def requirement_error(cls) -> str | None:
        """Requirement issues blocking a tracker, or None. Checked on the main thread before tracking starts."""
        return None

    @classmethod
    def pending_download(cls) -> str | None:
        """Download required before this tracker runs or None. Shown to the user for info."""
        return None

    def auto_set_device(self):
        """Automatically set the device for the model.
        Override this method if you have specific device requirements.
        """
        import torch

        # check for MPS
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        return self.device

    @abstractmethod
    def load_model(self, device: str) -> Any:
        """Load the model on the specified device.
        Make sure to use proper device and set to eval mode.
        """
        raise NotImplementedError

    @abstractmethod
    def prepare_inputs(self, cfg: "TrackingWorkerData", **kwargs) -> TrackingModelInputs:
        """Prepare inputs for processing."""
        raise NotImplementedError

    @abstractmethod
    def run(self, inputs: TrackingModelInputs, progress_callback, stop_callback, **kwargs) -> RawModelOutputs:
        """Process the inputs and return outputs."""
        raise NotImplementedError

    @abstractmethod
    def prepare_outputs(
        self, model_outputs: RawModelOutputs, worker_inputs: "TrackingWorkerData" = None, **kwargs
    ) -> "TrackingWorkerOutput":
        """Prepare outputs after processing."""
        raise NotImplementedError

    @abstractmethod
    def validate_outputs(self, inputs: TrackingModelInputs, outputs: "TrackingWorkerOutput") -> tuple[bool, str]:
        """Validate the outputs."""
        raise NotImplementedError


class PointQueryTracker(TrackingModel):
    """Base for trackers that return every query on every frame.

    ``run`` receives ``inputs.video`` (T, H, W, C) and ``inputs.keypoints`` (K, 3) as (t, x, y) pixels,
    and returns ``keypoints`` (T, K, 2) as (x, y) pixels, plus an optional ``visibility`` feature (T, K).
    """

    def prepare_inputs(self, cfg: "TrackingWorkerData", **kwargs):
        self.cfg = cfg

        # video is originally (num_frames, H, W, C)
        video = np.asarray(self.cfg.video)

        # IMPORTANT: do NOT mutate worker_inputs in place
        queries = np.asarray(self.cfg.keypoints, dtype=float).copy()

        # napari rows are (t, y, x); subclasses receive (t, x, y)
        queries[:, [1, 2]] = queries[:, [2, 1]]

        metadata = {
            "keypoint_range": self.cfg.keypoint_range,
            "backward_tracking": self.cfg.backward_tracking,
            "reference_frame_index": self.cfg.reference_frame_index,
        }

        return TrackingModelInputs(video=video, keypoints=queries, metadata=metadata)

    def prepare_outputs(
        self,
        model_outputs: RawModelOutputs,
        worker_inputs: TrackingWorkerData = None,
        **kwargs,
    ) -> "TrackingWorkerOutput":
        """
        Convert tracker outputs into canonical plugin format while preserving
        original per-query semantic identity.

        Result:
        - keypoints: (N, 3) = [frame_idx, y, x]
        - keypoint_features: one row per tracked point, aligned with keypoints
        """
        tracks = np.asarray(model_outputs.keypoints, dtype=float)  # expected (T, K, 2)

        if tracks.ndim != 3 or tracks.shape[-1] != 2:
            raise ValueError(f"Expected tracks with shape (T, K, 2), got {tracks.shape}.")

        visibility = model_outputs.keypoint_features.get("visibility")
        if visibility is not None:
            visibility = np.asarray(visibility)
            if visibility.ndim == 3 and visibility.shape[-1] == 1:
                visibility = visibility[..., 0]

        T1, T2 = map(int, worker_inputs.keypoint_range)
        frame_ids = np.arange(T1, T2, dtype=int)

        # IMPORTANT:
        # When backward_tracking=True, the model saw the time-reversed video slice.
        # So we must reverse the TIME axis before flattening, not the flattened rows.
        if worker_inputs.backward_tracking:
            tracks = tracks[::-1, :, :]
            if visibility is not None:
                visibility = visibility[::-1, :]

        T, K, _ = tracks.shape
        if T != len(frame_ids):
            raise ValueError(f"Time dimension mismatch. tracks has T={T}, frame_ids has len={len(frame_ids)}.")

        seed_features = coerce_features_df(worker_inputs.keypoint_features)
        if len(seed_features) != K:
            raise ValueError(f"Seed feature row count mismatch. Expected K={K}, got {len(seed_features)}.")

        # Flatten frame-major, preserving query order inside each frame
        xy = tracks.reshape(T * K, 2)
        keypoints = np.column_stack((np.repeat(frame_ids, K), xy))

        # subclasses return (x, y); napari rows are (y, x)
        keypoints[:, [1, 2]] = keypoints[:, [2, 1]]

        keypoint_features = expand_query_features_over_time(
            seed_features,
            frame_ids=frame_ids,
            visibility=visibility,
            tracker_name=self.name,
        )

        return TrackingWorkerOutput(
            keypoints=keypoints,
            keypoint_features=keypoint_features,
        )

    def validate_outputs(self, inputs: TrackingModelInputs, outputs: "TrackingWorkerOutput") -> tuple[bool, str]:
        """Validate the outputs."""
        if not isinstance(outputs.keypoints, np.ndarray):
            return False, "Outputs keypoints is not a numpy array."
        if not outputs.keypoints.ndim == 2:
            return False, "Outputs keypoints is not a 2D array."
        if not outputs.keypoints.shape[1] == 3:
            return False, "Outputs keypoints does not have 3 columns."
        # Outputs contain tracked keypoints for every frame in the
        # keypoint_range. If keypoint_range = (T1, T2) and there are K input
        # keypoints, we expect (T2 - T1) * K output rows.
        metadata = getattr(inputs, "metadata", None)
        if metadata is None or "keypoint_range" not in metadata:
            return False, "Missing keypoint_range metadata required for validation."
        keypoint_range = metadata["keypoint_range"]
        if not isinstance(keypoint_range, (tuple, list)) or len(keypoint_range) != 2:
            return False, "Invalid keypoint_range metadata; expected (T1, T2)."
        T1, T2 = keypoint_range
        try:
            T1_int = int(T1)
            T2_int = int(T2)
        except (TypeError, ValueError):
            return False, "keypoint_range values must be integers."
        if T2_int <= T1_int:
            return False, "keypoint_range must satisfy T2 > T1."
        K = inputs.keypoints.shape[0]
        expected_n_keypoints = (T2_int - T1_int) * K
        if outputs.keypoints.shape[0] != expected_n_keypoints:
            return (
                False,
                f"Number of output keypoints does not match expected ((T2 - T1) * K) = {expected_n_keypoints}.",
            )
        return True, ""
