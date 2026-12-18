"""Saving a layer's labels into a file's, on dlccore's model (core.label_merge)."""

from __future__ import annotations

import numpy as np
import pytest
from dlccore.io.labeled_data import LabeledData, LabeledDataArrays

from napari_deeplabcut.config.models import PointsMetadata
from napari_deeplabcut.core.io import layer_save_labels, save_descriptor
from napari_deeplabcut.core.label_merge import (
    Rows,
    by_image_name,
    keypoint_changes,
    merged,
    on_keypoints_of,
)
from napari_deeplabcut.core.layer_labels import stand_in_frame

from ..conftest import make_descriptor


def frame(i: int) -> tuple[str, str, str]:
    return ("labeled-data", "test", f"img{i:03d}.png")


def labels(descriptor, values: dict[tuple[str, str, str], list[float]]) -> LabeledData:
    """Labels on ``descriptor``: per frame, x, y of each keypoint in order; NaN for missing."""
    frames = tuple(values)
    xy = np.array([values[f] for f in frames], dtype=float).reshape(len(frames), -1, 2)
    return LabeledData.from_arrays(LabeledDataArrays(frames, descriptor, xy, None))


def xy(side: Rows) -> dict:
    arrays = side.labels.to_arrays()
    return {f: arrays.xy[i].ravel().tolist() for i, f in enumerate(arrays.frames)}


NAN = np.nan
SINGLE = make_descriptor(bodyparts=("nose", "tail"))  # one individual, "animal"
PAIR = make_descriptor(bodyparts=("nose",), individuals=("m1", "m2"))


# merged: what a save writes


def test_a_missing_value_clears_the_stored_one_when_missing_values_clear():
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))
    new = Rows(labels(SINGLE, {frame(0): [NAN, NAN, 3, 4]}))

    out = merged(old, new, nan_clears_existing=True)

    np.testing.assert_array_equal(xy(out)[frame(0)], [NAN, NAN, 3, 4])


def test_a_missing_value_keeps_the_stored_one_in_a_patch():
    """Machine labels promoted to ground truth: finite values overwrite, missing ones never delete."""
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))
    new = Rows(labels(SINGLE, {frame(0): [11, 21, NAN, NAN]}))

    out = merged(old, new, nan_clears_existing=False)

    np.testing.assert_array_equal(xy(out)[frame(0)], [11, 21, 3, 4])


def test_frames_outside_the_save_keep_their_values():
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4], frame(9): [5, 6, 7, 8]}))
    new = Rows(labels(SINGLE, {frame(0): [NAN] * 4}))

    out = merged(old, new, nan_clears_existing=True)

    np.testing.assert_array_equal(xy(out)[frame(9)], [5, 6, 7, 8])


def test_a_patch_adds_frames_the_file_does_not_have_in_frame_order():
    old = Rows(labels(SINGLE, {frame(2): [1, 2, 3, 4]}))
    new = Rows(labels(SINGLE, {frame(1): [5, 6, 7, 8]}))

    out = merged(old, new, nan_clears_existing=False)

    assert out.labels.frames == (frame(1), frame(2))
    np.testing.assert_array_equal(xy(out)[frame(2)], [1, 2, 3, 4])


def test_a_save_sharing_no_frame_with_the_file_is_refused_when_missing_values_clear():
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))
    new = Rows(labels(SINGLE, {frame(1): [5, 6, 7, 8]}))

    with pytest.raises(ValueError, match="no annotation rows overlap"):
        merged(old, new, nan_clears_existing=True)


def test_a_file_keyed_by_image_names_takes_a_layer_keyed_by_paths():
    """Legacy files key frames by image name; the layer's paths are matched by their last part."""
    old = Rows(labels(SINGLE, {stand_in_frame("img000.png"): [1, 2, 3, 4]}), "names")
    new = Rows(labels(SINGLE, {frame(0): [NAN, NAN, 3, 4]}))

    out = merged(old, new, nan_clears_existing=True)

    assert out.rows == "names"
    np.testing.assert_array_equal(xy(out)[stand_in_frame("img000.png")], [NAN, NAN, 3, 4])


def test_names_and_paths_that_mostly_differ_are_not_matched():
    names = Rows(labels(SINGLE, {stand_in_frame("other.png"): [1, 2, 3, 4]}), "names")
    paths = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))

    assert by_image_name(names, paths) == (names, paths)


def test_the_one_individual_of_each_side_is_the_same_whatever_its_name():
    """A single-animal file reads as dlccore's default individual; a config names its own."""
    named = make_descriptor(bodyparts=("nose", "tail"), individuals=("individual_1",))
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))
    new = Rows(labels(named, {frame(1): [5, 6, 7, 8]}))

    out = merged(old, new, nan_clears_existing=False)

    assert out.labels.descriptor.individuals == ("individual_1",)
    np.testing.assert_array_equal(xy(out)[frame(0)], [1, 2, 3, 4])


def test_several_individuals_are_matched_by_name():
    old = Rows(labels(PAIR, {frame(0): [1, 2, 3, 4]}))
    swapped = make_descriptor(bodyparts=("nose",), individuals=("m2", "m1"))

    on_new = on_keypoints_of(old.labels, swapped)

    np.testing.assert_array_equal(on_new.to_arrays().xy[0].ravel(), [3, 4, 1, 2])


def test_a_keypoint_only_the_save_has_is_missing_in_the_stored_frames():
    wider = make_descriptor(bodyparts=("nose", "tail", "ear"))
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))
    new = Rows(labels(wider, {frame(1): [5, 6, 7, 8, 9, 10]}))

    out = merged(old, new, nan_clears_existing=False)

    np.testing.assert_array_equal(xy(out)[frame(0)], [1, 2, 3, 4, NAN, NAN])


def test_remapped_machine_layer_does_not_clear_ground_truth_frames_outside_its_annotations():
    """
    Regression for destructive machine-to-GT promotion after frame remapping.

    The machine layer annotates 20 outlier frames, but once remapped its paths list all 50 viewer frames, so its
    save has 30 empty frames over the 30 ground-truth ones. A promotion is a patch: those must keep their values.
    """
    individuals = tuple(str(i) for i in range(1, 11))
    bodyparts = ("head", "body", "tail")
    descriptor = make_descriptor(bodyparts=bodyparts, individuals=individuals, scorer="S")
    n = len(individuals) * len(bodyparts) * 2
    initial = {frame(i): list(1000.0 + np.arange(n) + i * n) for i in range(30)}
    old = Rows(labels(descriptor, initial))

    points, ids, names = [], [], []
    for f in range(30, 50):
        for a, individual in enumerate(individuals):
            for b, bodypart in enumerate(bodyparts):
                x = 2000.0 + f * 100.0 + a * 10.0 + b
                points.append([float(f), x + 0.5, x])
                ids.append(individual)
                names.append(bodypart)
    remapped = PointsMetadata(descriptor=descriptor, paths=["/".join(frame(i)) for i in range(50)])
    new = Rows(
        *layer_save_labels(
            np.asarray(points),
            remapped,
            {"label": names, "id": ids, "likelihood": [1.0] * len(points)},
            descriptor=save_descriptor(remapped, scorer=None),
        )
    )
    assert len(new.labels.frames) == 50

    out = merged(old, new, nan_clears_existing=False)

    assert len(out.labels.frames) == 50
    for f, values in initial.items():
        np.testing.assert_array_equal(xy(out)[f], values)
    assert all(np.isfinite(xy(out)[frame(i)]).all() for i in range(30, 50))


# keypoint_changes: what a save warns about


def test_a_changed_value_is_an_overwrite_and_a_removed_one_a_deletion():
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))
    new = Rows(labels(SINGLE, {frame(0): [9, 2, NAN, NAN]}))

    overwritten, deleted = keypoint_changes(old, new)

    assert overwritten.loc[frame(0)].to_dict() == {("", "nose"): True, ("", "tail"): False}
    assert deleted.loc[frame(0)].to_dict() == {("", "nose"): False, ("", "tail"): True}


def test_changes_name_individuals_when_there_are_several():
    old = Rows(labels(PAIR, {frame(0): [1, 2, 3, 4]}))
    new = Rows(labels(PAIR, {frame(0): [1, 2, 5, 4]}))

    overwritten, _ = keypoint_changes(old, new)

    assert overwritten.loc[frame(0)].to_dict() == {("m1", "nose"): False, ("m2", "nose"): True}


def test_filling_a_missing_value_changes_nothing():
    old = Rows(labels(SINGLE, {frame(0): [1, 2, NAN, NAN]}))
    new = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))

    overwritten, deleted = keypoint_changes(old, new)

    assert not overwritten.to_numpy().any()
    assert not deleted.to_numpy().any()


def test_frames_outside_the_save_are_never_changes():
    old = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4], frame(9): [5, 6, 7, 8]}))
    new = Rows(labels(SINGLE, {frame(0): [1, 2, 3, 4]}))

    overwritten, deleted = keypoint_changes(old, new)

    assert list(overwritten.index) == [frame(0)]
    assert list(deleted.index) == [frame(0)]


def test_changes_match_a_file_keyed_by_image_names():
    old = Rows(labels(SINGLE, {stand_in_frame("img000.png"): [1, 2, 3, 4]}), "names")
    new = Rows(labels(SINGLE, {frame(0): [1, 2, NAN, NAN]}))

    _, deleted = keypoint_changes(old, new)

    assert deleted.loc["img000.png"].to_dict() == {("", "nose"): False, ("", "tail"): True}
