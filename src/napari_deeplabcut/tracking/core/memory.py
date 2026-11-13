"""Pre-flight memory check for tracking models.

Models that load the whole clip eagerly (e.g. CoTracker3 offline) can exhaust
RAM or GPU memory on long ranges. Before a run, the widget asks the model class
for a rough peak estimate and warns the user if it exceeds what is free.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from napari_deeplabcut.tracking.core.data import TrackingWorkerData
    from napari_deeplabcut.tracking.core.models import TrackingModel

logger = logging.getLogger(__name__)

# Warn when the estimate exceeds this fraction of the free memory.
# The estimates are rough, and the OS/other processes need headroom.
MEMORY_WARNING_FRACTION = 0.8


def format_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def available_memory_bytes(device: str) -> int | None:
    """Free memory on `device`, in bytes, or None if it cannot be measured.

    - "cuda": free memory on the current CUDA device.
    - "cpu" / "mps": available system RAM (MPS uses unified memory).
    """
    try:
        if str(device).startswith("cuda"):
            import torch

            free, _total = torch.cuda.mem_get_info()
            return int(free)

        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        logger.debug("Could not measure available memory for device %r", device, exc_info=True)
        return None


def check_memory_budget(
    model_cls: type[TrackingModel],
    cfg: TrackingWorkerData,
    device: str | None = None,
) -> str | None:
    """Return a user-facing warning if the run would likely run out of memory.

    Returns None when the model does not provide an estimate, when free memory
    cannot be measured, or when the estimate fits.
    """
    if device is None:
        device = model_cls.preferred_device()

    estimate = model_cls.estimate_peak_memory_bytes(cfg, device)
    if estimate is None:
        return None

    available = available_memory_bytes(device)
    if available is None:
        return None

    logger.debug(
        "Memory check for %s on %s: estimate=%s, available=%s",
        model_cls.name,
        device,
        format_bytes(estimate),
        format_bytes(available),
    )
    if estimate <= MEMORY_WARNING_FRACTION * available:
        return None

    kind = "GPU memory" if str(device).startswith("cuda") else "RAM"
    n_frames = int(cfg.video.shape[0])
    return (
        f"{model_cls.name} loads all {n_frames} frames at once and may need about "
        f"{format_bytes(estimate)} of {kind}, but only {format_bytes(available)} is free. "
        "Tracking may fail, take a very long time, or freeze the system. Consider tracking a shorter frame range."
    )
