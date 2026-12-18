# src/napari_deeplabcut/config/models.py
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from dlccore.io.labeled_data import LabeledDataDescriptor, WideHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# TODO @C-Achard: move to core/


def unsorted_unique(array: Sequence) -> np.ndarray:
    """Return the unsorted unique elements of an array."""
    _, inds = np.unique(array, return_index=True)
    return np.asarray(array)[np.sort(inds)]


# -----------------------------------------------------------------------------
# Enums
# -----------------------------------------------------------------------------
class MetadataKind(str, Enum):
    """High-level metadata container type."""

    IMAGE = "image"
    POINTS = "points"


# -----------------------------------------------------------------------------
# Project structure models
# -----------------------------------------------------------------------------
class DLCProjectContext(BaseModel):
    """
    Best-effort DLC project/location context inferred from available hints.

    All fields are optional because users may open partial project fragments
    (e.g. only a video, only a labeled-data folder, only annotations).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    root_anchor: Path | None = Field(
        default=None,
        description="Base folder anchor used for project-relative resolution when no stronger hint exists.",
    )
    project_root: Path | None = Field(
        default=None,
        description="Folder containing config.yaml, if inferable.",
    )
    config_path: Path | None = Field(
        default=None,
        description="Resolved path to DLC config.yaml, if inferable.",
    )
    dataset_folder: Path | None = Field(
        default=None,
        description="Resolved labeled-data/<dataset> folder, if inferable.",
    )

    @model_validator(mode="after")
    def _normalize_and_validate(self) -> DLCProjectContext:
        def _norm(p: Path | None) -> Path | None:
            if p is None:
                return None
            try:
                return p.expanduser().resolve()
            except Exception:
                return p

        root_anchor = _norm(self.root_anchor)
        project_root = _norm(self.project_root)
        config_path = _norm(self.config_path)
        dataset_folder = _norm(self.dataset_folder)

        # If config_path is present, project_root should default to its parent
        if config_path is not None and project_root is None:
            project_root = config_path.parent

        # If project_root exists and config_path is missing, infer config path conventionally
        if project_root is not None and config_path is None:
            candidate = project_root / "config.yaml"
            if candidate.exists():
                config_path = candidate

        # If root_anchor is missing, prefer project_root, otherwise dataset_folder
        if root_anchor is None:
            root_anchor = project_root or dataset_folder

        object.__setattr__(self, "root_anchor", root_anchor)
        object.__setattr__(self, "project_root", project_root)
        object.__setattr__(self, "config_path", config_path)
        object.__setattr__(self, "dataset_folder", dataset_folder)
        return self


# -----------------------------------------------------------------------------
# Metadata & I/O models
# -----------------------------------------------------------------------------


class AnnotationKind(str, Enum):
    """Semantic kind of keypoint annotations for deterministic IO routing.

    Notes
    -----
    This is used to enforce safe saving policies:
    - ``gt``: ground-truth labels (e.g. ``CollectedData_*.h5``)
    - ``machine``: machine predictions/refinements (e.g. ``machinelabels*.h5``)

    The napari layer display name must never be used to infer this value.
    """

    GT = "gt"
    MACHINE = "machine"


class IOProvenance(BaseModel):
    """Authoritative provenance for a Points layer.

    This model captures *identity* for IO, independent of the napari layer name.

    Design goals
    ------------
    - Prefer project-relative, OS-agnostic paths.
    - Store relative paths using POSIX separators ('/'), even on Windows.
    - Be explicit about annotation kind so saving never relies on directory ordering.

    Fields
    ------
    schema_version:
        Version marker for forward-compatible evolution.
    project_root:
        Optional project root directory. When set, ``source_relpath_posix`` is
        interpreted relative to this root.
    source_relpath_posix:
        Project-relative path encoded with POSIX separators ('/').
        Example: ``labeled-data/test/CollectedData_John.h5``.
    kind:
        Whether this layer is ground-truth or machine output.
    dataset_key:
        HDF5 key used for the keypoints table (default: ``df_with_missing``).
    """

    # Keep minimal but resilient to future additions
    model_config = ConfigDict(extra="allow")

    schema_version: int = Field(default=1, description="Provenance schema version")
    project_root: str | None = Field(default=None, description="Project root directory")
    source_relpath_posix: str | None = Field(
        default=None,
        description="Project-relative POSIX path to the source .h5 (forward slashes).",
    )
    kind: AnnotationKind | None = Field(default=None, description="Annotation kind for routing", strict=True)
    dataset_key: str = Field(default="df_with_missing", description="HDF5 key for keypoints table")

    @field_validator("source_relpath_posix")
    @classmethod
    def _normalize_relpath(cls, v: str | None) -> str | None:
        """Normalize provenance paths to POSIX separators.

        This keeps stored metadata OS-agnostic and stable across platforms.
        """
        if v is None:
            return None
        return v.replace("\\", "/")

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, v: AnnotationKind | str | None) -> AnnotationKind | None:
        """Validate that kind is either an AnnotationKind or a valid string."""
        if v is None:
            return None
        if isinstance(v, AnnotationKind):
            return v
        try:
            return AnnotationKind(v)
        except ValueError as e:
            raise ValueError(f"Invalid annotation kind: {v!r}") from e

    @field_validator("project_root")
    @classmethod
    def _validate_project_root(cls, v: str | None) -> str | None:
        """Store project_root without requiring the path to exist.

        Existence and type (file vs directory) checks are intentionally deferred
        to path resolution time to keep serialized provenance portable across
        machines and project locations.
        """
        if v is None:
            return None
        return str(v)


class ImageMetadata(BaseModel):
    """
    Metadata for Image layers.

    Stored in napari layer.metadata.

    Invariants
    ----------
    - paths, if present, define frame order
    - root, if present, is a directory path
    """

    model_config = ConfigDict(extra="allow")

    kind: MetadataKind = Field(default=MetadataKind.IMAGE, strict=True)
    paths: list[str] | None = None
    root: str | None = None
    shape: tuple[int, ...] | None = None
    name: str | None = None

    def __repr__(self) -> str:
        # Only show non-None fields, truncate long lists
        fields = []
        for k in ("kind", "name", "root", "shape", "paths"):
            v = getattr(self, k)
            if v is not None:
                if k == "paths":
                    if isinstance(v, list):
                        v = f"[{len(v)} paths]"
                fields.append(f"{k}={v!r}")
        return f"ImageMetadata({', '.join(fields)})"


class PointsMetadata(BaseModel):
    """
    Metadata for Points layers.

    Invariants
    ----------
    - descriptor (dlccore's) defines the keypoints: scorer, bodyparts, individuals, unique bodyparts
    - root + paths must align with ImageMetadata when present
    - config_colormap stores the configured bodypart colormap when known
    - face_color_cycles, when present, is derived display state and not authoritative
    """

    kind: MetadataKind = Field(default=MetadataKind.POINTS)

    root: str | None = None
    paths: list[str] | None = None
    shape: tuple[int, ...] | None = None
    name: str | None = None

    dataset_folder: str | None = Field(
        default=None,
        description=(
            "Absolute folder this layer was read from, assigned once at read time and never "
            "rewritten. Unlike root and paths, which are overwritten when a layer adopts a new "
            "image context, this can be used to decide whether that adoption should happen. "
        ),
    )

    project: str | None = None
    descriptor: LabeledDataDescriptor | None = None
    # TEMPORARY: remove once DeepLabCut reads labels through dlccore and single-animal labels are always written with
    # four levels (dlccore's ``WideHeader``, decision 16). Until then the header shape cannot be told from the labels:
    # one individual and no unique bodyparts fits both a single-animal file (three levels) and a multi-animal project's
    # file with one animal (four levels), and DeepLabCut needs each kept. So the layer records the shape it came with.
    wide_header: WideHeader | None = Field(
        default=None,
        description=(
            "The header shape of the file this layer was read from, or the config's project kind for a config "
            "layer; None when neither is known. Temporary, see the comment above."
        ),
    )
    io: IOProvenance | None = None
    save_target: IOProvenance | None = None

    config_colormap: str | None = None
    face_color_cycles: dict[str, dict[str, Any]] | None = None
    colormap_name: str | None = None

    tables: dict[str, dict[str, str]] | None = None

    # Non-serializable runtime attachments (allowed but ignored by pydantic)
    controls: Any | None = Field(default=None, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")


# -----------------------------------------------------------------------------
# Save conflict models
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ConflictEntry:
    frame_label: str
    keypoints: tuple[str, ...]
    deleted_keypoints: tuple[str, ...] = ()


@dataclass(frozen=True)
class OverwriteConflictReport:
    """
    UI-facing overwrite-conflict contract.

    This model is intentionally decoupled from pandas so the dialog layer only
    depends on plain Python data structures.

    Semantics
    ---------
    n_overwrites:
        Number of (frame/image, keypoint) overwrite events.
    n_frames:
        Number of distinct frames/images affected.
    entries:
        Detailed per-frame/image conflict rows to display in the dialog.
    truncated_entries:
        Number of additional frame/image rows omitted from `entries`.
    layer_name:
        Optional source layer name to display in the dialog.
    destination_path:
        Optional destination path to display in the dialog.
    """

    n_overwrites: int
    n_deletions: int
    n_frames: int
    entries: tuple[ConflictEntry, ...]
    truncated_entries: int = 0
    layer_name: str | None = None
    destination_path: str | None = None

    @property
    def has_conflicts(self) -> bool:
        return self.n_overwrites > 0 or self.n_deletions > 0

    @property
    def details_text(self) -> str:
        """
        Build plain-text conflict details for the scrollable details box.

        Expected report entry fields:
        - frame_label
        - keypoints: modified/overwritten keypoints
        - deleted_keypoints: cleared/deleted keypoints
        """
        if not self.entries:
            return "No detailed conflicts."

        lines: list[str] = []

        for entry in self.entries:
            lines.append(str(entry.frame_label))

            modified = tuple(getattr(entry, "keypoints", ()) or ())
            deleted = tuple(getattr(entry, "deleted_keypoints", ()) or ())

            if modified:
                lines.append(f"  Modified: {', '.join(modified)}")

            if deleted:
                lines.append(f"  Deleted / cleared: {', '.join(deleted)}")

            lines.append("")

        if self.truncated_entries:
            lines.append(f"… and {self.truncated_entries} more frame/image entries.")

        return "\n".join(lines).rstrip()


# -----------------------------------------------------------------------------
#  Trails metadata and user settings models
# -----------------------------------------------------------------------------


class TrailsDisplayConfig(BaseModel):
    tail_length: int = Field(default=50, ge=0)
    head_length: int = Field(default=50, ge=0)
    tail_width: float = Field(default=6.0, gt=0)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    blending: str = Field(default="translucent")
    visible: bool = Field(default=True)

    @field_validator("blending")
    @classmethod
    def _validate_blending(cls, v: str) -> str:
        # Keep this list minimal and permissive; extend if needed.
        allowed = {"translucent", "opaque", "additive", "minimum"}
        vv = str(v).strip().lower()
        return vv if vv in allowed else "translucent"


class FolderUIState(BaseModel):
    """
    Folder-scoped persisted UI state stored in .napari-deeplabcut.json.
    """

    model_config = ConfigDict(extra="allow")

    schema_version: int = Field(default=1, ge=1)
    default_scorer: str | None = None
    trails: TrailsDisplayConfig = Field(default_factory=TrailsDisplayConfig)
