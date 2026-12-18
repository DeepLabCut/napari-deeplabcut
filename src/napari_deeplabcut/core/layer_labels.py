# src/napari_deeplabcut/core/layer_labels.py
"""A keypoints Points layer as dlccore labels: its points on its frames, named by its descriptor.

Points are ``[frame, y, x]``; ``frame`` is a position in the layer's ``paths``. Each point names its keypoint by its
``id`` and ``label`` properties (``layer_keypoints``). Everything about DeepLabCut's tables comes from dlccore.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from dlccore.io.labeled_data import (
    FramePath,
    KeypointDataFields,
    LabeledData,
    LabeledDataArrays,
    LabeledDataDescriptor,
)

from napari_deeplabcut.core.layer_keypoints import NO_INDIVIDUAL, keypoint_positions

logger = logging.getLogger(__name__)


def frame_path(path: str) -> FramePath:
    """A layer path's parts, whichever separator it uses."""

    return tuple(part for part in re.split(r"[\\/]", str(path)) if part)


def path_text(frame: FramePath) -> str:
    """A frame as a layer path."""

    return "/".join(frame)


def _layer_id(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return NO_INDIVIDUAL
    return str(value)


def layer_arrays(
    data: Any,
    properties: Mapping[str, Sequence[Any]],
    *,
    descriptor: LabeledDataDescriptor,
    frames: Sequence[FramePath],
) -> LabeledDataArrays:
    """The layer's points as arrays over ``frames`` and the descriptor's keypoints; NaN where there is no point.

    The likelihood comes from the ``likelihood`` property when the descriptor stores one. A keypoint with two points
    on one frame keeps the last. A point on a keypoint the descriptor does not have is left out, as when the config
    drops a bodypart. A point may name its individual even where the layer shows none (labels with one individual).

    Raises:
        ValueError: If the ``label`` or ``id`` property does not have one value per point, or a point is on a frame
            beyond ``frames``.
        RuntimeError: If the layer has finite points and none is on a keypoint of the descriptor.
    """

    points = np.asarray(data, dtype=float).reshape(-1, 3)
    labels = list(properties.get("label", []))
    ids = list(properties.get("id", [NO_INDIVIDUAL] * len(labels)))
    for name, values in (("label", labels), ("id", ids)):
        if len(values) != len(points):
            raise ValueError(f"The {name!r} property has {len(values)} values for {len(points)} points.")
    positions = keypoint_positions(descriptor)
    shape = (len(frames), len(positions))
    # The individual's own name names its keypoint too: never "", so never another keypoint's (id, label).
    positions |= {
        (keypoint.individual, keypoint.bodypart): k
        for k, keypoint in enumerate(descriptor.keypoints())
        if keypoint.individual is not None
    }

    keys = [(_layer_id(i), str(label)) for i, label in zip(ids, labels, strict=True)]
    named = np.array([key in positions for key in keys], dtype=bool)
    if not named.all():
        left_out = sorted({key for key, known in zip(keys, named, strict=True) if not known})
        logger.debug("Leaving out points on (id, label) %s, which are not keypoints of the layer.", left_out)
    finite = np.isfinite(points).all(axis=1)
    if finite.any() and not (finite & named).any():
        raise RuntimeError(
            "Writer produced no finite coordinates although layer contains finite points: none of them is on a "
            f"keypoint of the layer, e.g. (id, label) {keys[int(np.argmax(finite))]}."
        )
    rows = np.flatnonzero(finite & named)
    k = np.array([positions[keys[i]] for i in rows], dtype=int)
    frame = points[rows, 0].astype(int)
    if len(frame) and not (0 <= frame.min() and frame.max() < len(frames)):
        raise ValueError(f"A point is on frame {int(frame.max())}; the layer has {len(frames)} frames.")

    xy = np.full((*shape, 2), np.nan)
    xy[frame, k] = points[rows][:, [2, 1]]
    likelihood = None
    if descriptor.data_fields.has_likelihood:
        likelihood = np.full(shape, np.nan)
        values = np.asarray(properties.get("likelihood", np.ones(len(points))), dtype=float)
        likelihood[frame, k] = values[rows]
    return LabeledDataArrays(tuple(frames), descriptor, xy, likelihood)


def layer_labels(
    data: Any,
    properties: Mapping[str, Sequence[Any]],
    *,
    descriptor: LabeledDataDescriptor,
    paths: Sequence[str],
) -> LabeledData:
    """The layer's points as labels, one frame per layer path; see ``layer_arrays``.

    Raises:
        ValueError: As ``layer_arrays``, or if dlccore refuses a path as a frame.
    """

    arrays = layer_arrays(data, properties, descriptor=descriptor, frames=[frame_path(p) for p in paths])
    return LabeledData.from_arrays(arrays)


def human_labels_descriptor(descriptor: LabeledDataDescriptor, *, scorer: str | None = None) -> LabeledDataDescriptor:
    """The descriptor of human labels with these keypoints: no likelihood, and ``scorer`` if given."""

    return replace(
        descriptor,
        scorer=scorer or descriptor.scorer,
        data_fields=KeypointDataFields.make_2d(with_likelihood=False),
    )


def without_likelihood(labels: LabeledData) -> LabeledData:
    """The labels with their coordinates only."""

    arrays = labels.to_arrays()
    return LabeledData.from_arrays(
        replace(arrays, descriptor=human_labels_descriptor(arrays.descriptor), likelihood=None)
    )


# Temporary, until dlccore models rows that are frame numbers (video pose outputs) or bare image names (legacy files):
# such a row stands in dlccore as the frame ("", "", "<row>"). Delete with the strict xfails
# test_dlccore_models_frame_number_rows and test_dlccore_models_image_name_rows.
# How a table's rows stand in dlccore when they are not frame paths: frame numbers, or names (``stand_in_frame``).
RowStandIn = Literal["numbers", "names"]


def stand_in_frame(row: object) -> FramePath:
    """The frame standing in for a row that is not a frame path."""

    return ("", "", str(row))


def stood_in_row(frame: FramePath) -> str:
    """The row ``stand_in_frame`` stands in for, as text."""

    return frame[-1]
