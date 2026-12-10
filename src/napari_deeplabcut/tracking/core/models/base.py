import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from napari_deeplabcut.tracking.core.data import (
    RawModelOutputs,
    TrackingModelInputs,
    TrackingWorkerData,
    TrackingWorkerOutput,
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

    def __init__(self, cfg: "TrackingWorkerData"):
        super().__init__()
        self.cfg: TrackingWorkerData = cfg
        if not isinstance(cfg, TrackingWorkerData):
            raise ValueError("cfg must be an instance of TrackingWorkerData")

        self.device = self.auto_set_device()
        self.model = self.load_model(self.device)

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
