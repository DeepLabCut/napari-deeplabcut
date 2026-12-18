# src/napari_deeplabcut/core/dataframes.py
"""The overwrite report a save shows: keypoint tables (``label_merge.keypoint_changes``) as UI entries."""

from __future__ import annotations

import logging

import pandas as pd

from napari_deeplabcut.config.models import ConflictEntry, OverwriteConflictReport

logger = logging.getLogger(__name__)


def _format_image_id(img_id) -> str:
    """Format a row index value into a user-friendly frame/image identifier."""
    if isinstance(img_id, tuple):
        # e.g. ('labeled-data', 'test', 'img000.png')
        return "/".join(map(str, img_id))
    return str(img_id)


def _format_keypoint_id(kp) -> str:
    """Format a keypoint column label into a user-friendly identifier."""
    # kp can be:
    # - scalar bodypart: "nose"
    # - tuple(individual, bodypart): ("animal1", "nose")
    # - larger tuple if upstream grouping shape changes
    if isinstance(kp, tuple):
        if len(kp) == 2:
            ind, bp = kp
            return f"{bp} (id: {ind})" if ind else str(bp)
        return " / ".join(str(x) for x in kp if x not in (None, ""))
    return str(kp)


def build_overwrite_conflict_report(
    key_conflict: pd.DataFrame,
    *,
    deletion_conflict: pd.DataFrame | None = None,
    max_entries: int = 50,
    layer_name: str | None = None,
    destination_path: str | None = None,
) -> OverwriteConflictReport:
    """
    Convert pandas key-conflict tables into a UI-facing overwrite report.

    Parameters
    ----------
    key_conflict:
        Boolean DataFrame indexed by frame/image identifier, with columns
        representing keypoints.
        Truthy cells indicate an existing keypoint value
        will be overwritten by another finite value.

    deletion_conflict:
        Optional boolean DataFrame with the same shape convention.
        Truthy cells indicate an existing keypoint value will be cleared/deleted,
        i.e. written as missing values.

    Returns
    -------
    OverwriteConflictReport
    """
    if deletion_conflict is None:
        deletion_conflict = pd.DataFrame(
            False,
            index=key_conflict.index,
            columns=key_conflict.columns,
        )

    idx = key_conflict.index.union(deletion_conflict.index)
    cols = key_conflict.columns.union(deletion_conflict.columns)

    key_conflict = key_conflict.reindex(index=idx, columns=cols, fill_value=False)
    deletion_conflict = deletion_conflict.reindex(index=idx, columns=cols, fill_value=False)

    # Prefer showing a keypoint as deleted if both flags somehow appear.
    # This avoids duplicated UI entries like "Modified" and "Deleted" for the same keypoint.
    key_conflict = key_conflict & ~deletion_conflict

    n_overwrites = int(key_conflict.to_numpy().sum())
    n_deletions = int(deletion_conflict.to_numpy().sum())

    affected = key_conflict | deletion_conflict
    n_frames = int(affected.any(axis=1).to_numpy().sum())

    entries: list[ConflictEntry] = []

    for img in idx:
        modified: list[str] = []
        deleted: list[str] = []

        for kp, flag in key_conflict.loc[img].items():
            if bool(flag):
                modified.append(_format_keypoint_id(kp))

        for kp, flag in deletion_conflict.loc[img].items():
            if bool(flag):
                deleted.append(_format_keypoint_id(kp))

        if modified or deleted:
            entries.append(
                ConflictEntry(
                    frame_label=_format_image_id(img),
                    keypoints=tuple(modified),
                    deleted_keypoints=tuple(deleted),
                )
            )

    shown = tuple(entries[:max_entries])
    truncated = max(0, len(entries) - len(shown))

    return OverwriteConflictReport(
        n_overwrites=n_overwrites,
        n_deletions=n_deletions,
        n_frames=n_frames,
        entries=shown,
        truncated_entries=truncated,
        layer_name=layer_name,
        destination_path=destination_path,
    )
