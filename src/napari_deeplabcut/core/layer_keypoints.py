# src/napari_deeplabcut/core/layer_keypoints.py
"""A Points layer's keypoints: dlccore's descriptor, in the ``label`` and ``id`` properties napari displays.

The descriptor is the layer's identity (``metadata["descriptor"]``). Each point names its keypoint by ``label``, the
bodypart, and ``id``, the individual. The ``id`` is ``""`` for unique bodyparts, and for every point of labels with one
individual: napari shows individuals only when there are several (``shows_individuals``), whatever that one is named.
Within one descriptor, ``(id, label)`` names one keypoint, since a unique bodypart is never also a bodypart and ``""``
is never an individual's name.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dlccore.io.labeled_data import KeypointName, LabeledDataDescriptor

NO_INDIVIDUAL = ""


def shows_individuals(descriptor: LabeledDataDescriptor) -> bool:
    """Whether points are named, colored and chosen by individual: when the labels have several."""

    return descriptor.n_individuals > 1


def layer_id(keypoint: KeypointName, descriptor: LabeledDataDescriptor) -> str:
    """The ``id`` property of a point on ``keypoint``, one of ``descriptor``'s keypoints."""

    if keypoint.individual is None or not shows_individuals(descriptor):
        return NO_INDIVIDUAL
    return keypoint.individual


def keypoint_pairs(descriptor: LabeledDataDescriptor) -> list[tuple[str, str]]:
    """``(id, label)`` of every keypoint, in the descriptor's order."""

    return [(layer_id(k, descriptor), k.bodypart) for k in descriptor.keypoints()]


def keypoint_positions(descriptor: LabeledDataDescriptor) -> dict[tuple[str, str], int]:
    """Each keypoint's position in ``descriptor.keypoints()``, by ``(id, label)``."""

    return {pair: k for k, pair in enumerate(keypoint_pairs(descriptor))}


def label_names(descriptor: LabeledDataDescriptor) -> list[str]:
    """Every ``label`` a point can have, in order: the bodyparts, then the unique bodyparts."""

    return [*descriptor.bodyparts, *descriptor.unique_bodyparts]


def id_names(descriptor: LabeledDataDescriptor) -> list[str]:
    """Every ``id`` a point can have, in order: the individuals shown, then ``""`` if some keypoint has none."""

    return list(dict.fromkeys(layer_id(k, descriptor) for k in descriptor.keypoints()))


def shown_individuals(descriptor: LabeledDataDescriptor) -> list[str]:
    """The individuals points are named and colored by: all of them when there are several, otherwise none."""

    return list(descriptor.individuals) if shows_individuals(descriptor) else []


def descriptor_from_metadata(metadata: Mapping[str, Any] | None) -> LabeledDataDescriptor | None:
    """The layer's descriptor, or ``None`` if its metadata holds none."""

    if not isinstance(metadata, Mapping):
        return None
    descriptor = metadata.get("descriptor")
    if isinstance(descriptor, LabeledDataDescriptor) or descriptor is None:
        return descriptor
    from pydantic import TypeAdapter, ValidationError

    try:
        return TypeAdapter(LabeledDataDescriptor).validate_python(descriptor)
    except ValidationError:
        return None


def descriptor_from_config(config: Mapping[str, Any]) -> LabeledDataDescriptor:
    """The human labels a DeepLabCut ``config.yaml`` describes, read by dlccore.

    Raises:
        ValueError: If dlccore refuses the config, or the labels it describes.
    """

    from dlccore.config import ProjectConfig

    return LabeledDataDescriptor.from_config(ProjectConfig.from_dict(dict(config)))
