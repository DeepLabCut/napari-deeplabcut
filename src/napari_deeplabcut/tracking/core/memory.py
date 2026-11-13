"""Pre-flight memory check for trackers that hold the whole frame range at once.

Assumptions:
- Model estimates are rough (from reading model code, not measured) and grow
  with the number of frames (the max-frames search bisects on that).
- "cuda" draws on GPU memory; "cpu" and "mps" (unified memory) on system RAM.
- "total" memory is stable (used for the live banner) but ignores memory in use;
  "free" memory is a snapshot (used right before a run).
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from napari_deeplabcut.tracking.core.models import TrackingModel

logger = logging.getLogger(__name__)

# Above this fraction of the available memory, a run is "tight". "Track first N
# frames" also targets it, to leave headroom for the OS and the rough estimate.
TIGHT_FRACTION = 0.8


@dataclass(frozen=True)
class MemoryAssessment:
    model_name: str
    n_frames: int
    needed: int
    available: int
    pool: str  # "RAM" or "GPU memory"
    kind: Literal["total", "free"]
    max_frames: int  # largest frame count within TIGHT_FRACTION of `available`

    @property
    def tight(self) -> bool:
        return self.needed > TIGHT_FRACTION * self.available

    @property
    def over(self) -> bool:
        return self.needed > self.available

    def message(self) -> str:
        risk = "Tracking will very likely fail or freeze the system." if self.over else "Tracking may be slow or fail."
        qualifier = "free" if self.kind == "free" else "in total"
        return (
            f"{self.model_name} keeps all {self.n_frames} frames in memory at once and needs about "
            f"{format_bytes(self.needed)} of {self.pool} ({format_bytes(self.available)} {qualifier}). "
            f"{risk} About {self.max_frames} frames fit at this resolution."
        )


def available_memory(device: str, kind: Literal["total", "free"]) -> int | None:
    """Total or free memory for `device`, or None if it cannot be measured.

    On CUDA this initializes the CUDA context in the calling thread if needed.
    """
    try:
        if str(device).startswith("cuda"):
            import torch

            free, total = torch.cuda.mem_get_info()
            return int(total if kind == "total" else free)

        import psutil  # napari dependency

        vm = psutil.virtual_memory()
        return int(vm.total if kind == "total" else vm.available)
    except Exception:
        logger.debug("Could not measure %s memory for %r", kind, device, exc_info=True)
        return None


@functools.cache
def _total_memory(device: str) -> int | None:
    return available_memory(device, "total")


def assess_memory(
    model_cls: type[TrackingModel],
    video,
    n_frames: int,
    n_queries: int,
    kind: Literal["total", "free"],
) -> MemoryAssessment | None:
    """Compare the model's estimate for `n_frames` of `video` with available memory.

    `video` is only inspected for shape/dtype. Returns None if the model gives
    no estimate or memory cannot be measured.
    """
    device = model_cls.preferred_device()

    def estimate(n: int) -> int | None:
        return model_cls.estimate_memory_bytes(video, n, n_queries, device)

    needed = estimate(n_frames)
    if needed is None:
        return None
    available = _total_memory(device) if kind == "total" else available_memory(device, "free")
    if available is None:
        return None

    lo, hi = 0, n_frames  # bisect: largest n with estimate(n) within the tight fraction
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate(mid) <= TIGHT_FRACTION * available:
            lo = mid
        else:
            hi = mid - 1

    return MemoryAssessment(
        model_name=model_cls.name,
        n_frames=n_frames,
        needed=needed,
        available=available,
        pool="GPU memory" if str(device).startswith("cuda") else "RAM",
        kind=kind,
        max_frames=lo,
    )


def truncate_range(keypoint_range: tuple[int, int], n_frames: int, backward: bool) -> tuple[int, int]:
    """Shrink [start, stop) to `n_frames`, keeping the reference frame
    (start for forward runs, stop - 1 for backward runs)."""
    start, stop = map(int, keypoint_range)
    n = max(1, min(int(n_frames), stop - start))
    return (stop - n, stop) if backward else (start, start + n)


def format_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
