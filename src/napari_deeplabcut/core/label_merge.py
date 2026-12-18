# src/napari_deeplabcut/core/label_merge.py
"""Saving a layer's labels into a file's labels, on dlccore's model.

This is napari's save policy only: which values a save writes, when a missing value clears a stored one, and what
the user is warned about. Frames, keypoints and values are dlccore's ``LabeledData``; no table is merged here.

Each side is ``Rows``: labels, and how their rows stand in when they are not frame paths (``layer_labels.RowStandIn``,
temporary until dlccore models such rows).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from dlccore.io.labeled_data import FramePath, LabeledData, LabeledDataArrays, LabeledDataDescriptor

from napari_deeplabcut.core.layer_keypoints import layer_id
from napari_deeplabcut.core.layer_labels import RowStandIn, frame_path, stand_in_frame, stood_in_row

# Before dlccore, napari matched a file keyed by image names to a layer keyed by paths when this share of the names
# matched (dataframes.harmonize_keypoint_row_index).
_NAME_MATCH_SHARE = 0.8


@dataclass(frozen=True)
class Rows:
    """Labels, and how their rows stand in if they are not frame paths."""

    labels: LabeledData
    rows: RowStandIn | None = None


def with_frames(labels: LabeledData, frames: tuple[FramePath, ...]) -> LabeledData:
    """The labels with their frames renamed, in order.

    Raises:
        ValueError: If ``frames`` does not name each frame once.
    """
    return LabeledData.from_arrays(replace(labels.to_arrays(), frames=tuple(frames)))


def on_keypoints_of(labels: LabeledData, descriptor: LabeledDataDescriptor) -> LabeledData:
    """``labels``' values on ``descriptor``'s keypoints, scorer and data fields.

    A keypoint ``descriptor`` lacks is left out, as when the config drops a bodypart; one ``labels`` lacks is NaN.
    When both have exactly one individual, it is the same individual whatever its name (a single-animal file reads as
    dlccore's default individual, a config names its own); otherwise individuals are matched by name.
    """
    source = labels.descriptor
    if source.n_individuals == descriptor.n_individuals == 1 and source.individuals != descriptor.individuals:
        labels = labels.rename_individuals({source.individuals[0]: descriptor.individuals[0]})
    arrays = labels.to_arrays()
    position = {(k.individual, k.bodypart): i for i, k in enumerate(arrays.descriptor.keypoints())}
    targets = [position.get((k.individual, k.bodypart)) for k in descriptor.keypoints()]
    found = [t for t, source_position in enumerate(targets) if source_position is not None]
    sources = [targets[t] for t in found]

    xy = np.full((len(arrays.frames), len(targets), 2), np.nan)
    xy[:, found] = arrays.xy[:, sources]
    likelihood = None
    if descriptor.data_fields.has_likelihood:
        likelihood = np.full((len(arrays.frames), len(targets)), np.nan)
        if arrays.likelihood is not None:
            likelihood[:, found] = arrays.likelihood[:, sources]
    return LabeledData.from_arrays(LabeledDataArrays(arrays.frames, descriptor, xy, likelihood))


def by_image_name(old: Rows, new: Rows) -> tuple[Rows, Rows]:
    """Both sides keyed alike when one names its images by name only and the other by path.

    Legacy files key frames by image name (``rows == "names"``) where a layer has paths. When most names match the
    paths' last parts, the path side is keyed by image name too, as napari did before dlccore. Otherwise, or if two
    paths share a name, both are returned as they are.
    """
    if {old.rows, new.rows} != {"names", None}:
        return old, new
    names, paths = (old, new) if old.rows == "names" else (new, old)
    named = [stand_in_frame(frame[-1]) for frame in paths.labels.frames]
    known = {stood_in_row(frame) for frame in names.labels.frames}
    if not known or len({stood_in_row(f) for f in named} & known) / len(known) < _NAME_MATCH_SHARE:
        return old, new
    try:
        renamed = Rows(with_frames(paths.labels, tuple(named)), "names")
    except ValueError:  # two paths share an image name
        return old, new
    return (names, renamed) if names is old else (renamed, names)


def _frame_key(frame: FramePath, rows: RowStandIn | None):
    if rows == "numbers":
        return int(stood_in_row(frame))
    if rows == "names":
        return frame_path(stood_in_row(frame))
    return frame


def row_key(frame: FramePath, rows: RowStandIn | None) -> Hashable:
    """The row a frame is, as napari shows and writes it: a path's parts, a frame number, or an image name."""
    return stood_in_row(frame) if rows == "names" else _frame_key(frame, rows)


def in_frame_order(side: Rows) -> Rows:
    """The labels with frames in order: paths and names by their parts, frame numbers by number."""
    frames = side.labels.frames
    order = sorted(range(len(frames)), key=lambda i: _frame_key(frames[i], side.rows))
    return Rows(side.labels.select_frames(positions=order), side.rows)


def _aligned(old: Rows, new: Rows) -> tuple[Rows, Rows]:
    """``old`` on ``new``'s keypoints, and both keyed alike; see ``on_keypoints_of`` and ``by_image_name``.

    Raises:
        ValueError: If the two sides key their rows differently (frame numbers against paths or names).
    """
    old = Rows(on_keypoints_of(old.labels, new.labels.descriptor), old.rows)
    old, new = by_image_name(old, new)
    if old.rows != new.rows:
        raise ValueError(
            "Cannot merge annotations whose rows are keyed differently: "
            f"the destination's are {old.rows or 'paths'}, the incoming ones {new.rows or 'paths'}."
        )
    return old, new


def merged(old: Rows, new: Rows, *, nan_clears_existing: bool, require_overlap: bool = True) -> Rows:
    """``new`` saved into ``old``: every frame of either, on ``new``'s keypoints, frames in order.

    Within ``new``'s frames, its values replace ``old``'s. With ``nan_clears_existing``, a value missing in ``new``
    clears the stored one (a directly edited layer deletes points); otherwise it keeps it (machine labels promoted to
    ground truth patch, never delete). Frames only in ``old`` keep their values.

    Raises:
        ValueError: As ``_aligned``; or if ``require_overlap``, ``nan_clears_existing`` and both sides have frames but
            none in common, which would mean saving to another dataset.
    """
    old, new = _aligned(old, new)
    old_frames, new_frames = old.labels.frames, new.labels.frames
    if require_overlap and nan_clears_existing and old_frames and new_frames and not set(old_frames) & set(new_frames):
        raise ValueError(
            "Cannot merge annotations because no annotation rows overlap between the "
            "destination file and the incoming data. "
            "This usually means the annotations refer to different image paths/names "
            "(e.g., a labeled-data folder was moved/renamed, or you are saving to a different dataset). "
            f"Existing row example: {row_key(old_frames[0], old.rows)!r}. "
            f"Incoming row example: {row_key(new_frames[0], new.rows)!r}."
        )

    known = set(old_frames)
    frames = (*old_frames, *(f for f in new_frames if f not in known))
    at = {frame: i for i, frame in enumerate(frames)}
    old_arrays, new_arrays = old.labels.to_arrays(), new.labels.to_arrays()
    rows = [at[frame] for frame in new_frames]

    def combined(old_values: np.ndarray, new_values: np.ndarray) -> np.ndarray:
        values = np.full((len(frames), *old_values.shape[1:]), np.nan)
        values[: len(old_frames)] = old_values
        values[rows] = new_values if nan_clears_existing else np.where(np.isnan(new_values), values[rows], new_values)
        return values

    likelihood = None
    if new_arrays.likelihood is not None:
        likelihood = combined(old_arrays.likelihood, new_arrays.likelihood)
    out = LabeledDataArrays(tuple(frames), new_arrays.descriptor, combined(old_arrays.xy, new_arrays.xy), likelihood)
    return in_frame_order(Rows(LabeledData.from_arrays(out), new.rows))


def keypoint_changes(old: Rows, new: Rows) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What saving ``new`` into ``old`` would change: ``(overwritten, deleted)``, keypoints a save destroys.

    Both are boolean tables over ``new``'s frames (``row_key``) and keypoints, ``(id, label)`` as the layer names them
    (``layer_id``). Overwritten: both have a value and they differ. Deleted: ``old`` has a value, ``new`` none; it is
    a deletion only where a missing value clears (``merged``).

    Raises:
        ValueError: As ``_aligned``.
    """
    old, new = _aligned(old, new)
    descriptor = new.labels.descriptor
    keypoints = pd.MultiIndex.from_tuples([(layer_id(k, descriptor), k.bodypart) for k in descriptor.keypoints()])
    frames = new.labels.frames
    keys = [row_key(frame, new.rows) for frame in frames]
    index = pd.MultiIndex.from_tuples(keys) if keys and new.rows is None else pd.Index(keys)

    old_xy = np.full((len(frames), len(keypoints), 2), np.nan)
    stored = {frame: i for i, frame in enumerate(old.labels.frames)}
    in_old = [i for i, frame in enumerate(frames) if frame in stored]
    old_xy[in_old] = old.labels.to_arrays().xy[[stored[frames[i]] for i in in_old]]
    new_xy = new.labels.to_arrays().xy

    old_has, new_has = ~np.isnan(old_xy), ~np.isnan(new_xy)
    overwritten = (old_has & new_has & (old_xy != new_xy)).any(axis=-1)
    deleted = old_has.any(axis=-1) & ~new_has.any(axis=-1)
    return (
        pd.DataFrame(overwritten, index=index, columns=keypoints),
        pd.DataFrame(deleted, index=index, columns=keypoints),
    )
