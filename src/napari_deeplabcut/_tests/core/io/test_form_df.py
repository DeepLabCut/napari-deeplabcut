from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from dlccore.io.labeled_data import WideHeader

from napari_deeplabcut.config.models import PointsMetadata
from napari_deeplabcut.core.io import form_df, layer_save_table, save_descriptor

from ...conftest import make_descriptor


def test_form_df_autofills_likelihood_when_missing():
    points = np.array([[0.0, 44.0, 55.0]])  # [frame,y,x]
    layer_metadata = {
        "descriptor": make_descriptor(bodyparts=("bp1",), with_likelihood=True),
        "paths": ["labeled-data/test/img000.png"],
    }
    layer_properties = {"label": ["bp1"], "id": [""]}  # no likelihood

    df = form_df(points, layer_metadata, layer_properties)
    # Should contain finite coords
    assert np.isfinite(df.to_numpy()).any()
    assert df.loc[df.index[0], ("S", "bp1", "likelihood")] == 1.0


def test_form_df_rejects_properties_length_mismatch():
    points = np.array([[0.0, 44.0, 55.0]])
    layer_metadata = {"descriptor": make_descriptor(bodyparts=("bp1", "bp2"))}
    layer_properties = {"label": ["bp1", "bp2"], "id": [""]}  # label length mismatch

    with pytest.raises(ValueError, match="'label' property"):
        form_df(points, layer_metadata, layer_properties)


def test_form_df_requires_a_descriptor():
    with pytest.raises(ValueError, match="descriptor"):
        form_df(np.array([[0.0, 44.0, 55.0]]), {"paths": ["img000.png"]}, {"label": ["bp1"], "id": [""]})


def test_form_df_writes_xy_in_dlc_order_and_maps_paths_index():
    """Napari [frame, y, x] becomes DLC [x, y]; the layer paths become the row index."""
    df = form_df(
        np.array([[0.0, 44.0, 55.0]]),  # frame=0, y=44, x=55
        {"descriptor": make_descriptor(bodyparts=("bp1",)), "paths": ["labeled-data/test/img000.png"]},
        {"label": ["bp1"], "id": [""]},
    )

    assert isinstance(df.index, pd.MultiIndex)
    assert df.index.to_list() == [("labeled-data", "test", "img000.png")]
    assert df.loc[df.index[0], ("S", "bp1", "x")] == 55.0
    assert df.loc[df.index[0], ("S", "bp1", "y")] == 44.0


def test_form_df_leaves_out_points_on_keypoints_the_descriptor_lacks():
    """As when the config drops a bodypart: the other points are kept."""
    df = form_df(
        np.array([[0.0, 44.0, 55.0], [0.0, 1.0, 2.0]]),
        {"descriptor": make_descriptor(bodyparts=("bp1",)), "paths": ["labeled-data/test/img000.png"]},
        {"label": ["bp1", "dropped"], "id": ["", ""]},
    )

    assert df.columns.get_level_values("bodyparts").unique().to_list() == ["bp1"]
    assert df.loc[df.index[0], ("S", "bp1", "x")] == 55.0


def test_form_df_raises_when_no_finite_point_is_on_a_keypoint():
    """The writer invariant: a layer with finite points never forms a table without coordinates."""
    with pytest.raises(RuntimeError, match="Writer produced no finite coordinates"):
        form_df(
            np.array([[0.0, 44.0, 55.0]]),
            {"descriptor": make_descriptor(bodyparts=("DIFFERENT_BP",)), "paths": ["labeled-data/test/img000.png"]},
            {"label": ["bp1"], "id": [""]},
        )


# -----------------------------------------------------------------------------
# layer_save_table: the full editable save scope
# -----------------------------------------------------------------------------


def test_layer_save_table_expands_all_paths_and_keypoints_with_nan_for_missing():
    descriptor = make_descriptor(bodyparts=("nose", "tail"), individuals=("animal1",))
    pts_meta = PointsMetadata(
        descriptor=descriptor,
        paths=[
            "labeled-data/test/img000.png",
            "labeled-data/test/img001.png",
        ],
    )

    # The layer holds only img000 / nose.
    out = layer_save_table(
        np.array([[0.0, 20.0, 10.0]]),
        pts_meta,
        {"label": ["nose"], "id": ["animal1"]},
        descriptor=descriptor,
        header=WideHeader.FOUR_LEVELS,  # one individual fits three levels; a multi-animal project's file has four
    )

    assert isinstance(out.index, pd.MultiIndex)
    assert out.index.to_list() == [
        ("labeled-data", "test", "img000.png"),
        ("labeled-data", "test", "img001.png"),
    ]
    assert out.columns.to_list() == [
        ("S", "animal1", "nose", "x"),
        ("S", "animal1", "nose", "y"),
        ("S", "animal1", "tail", "x"),
        ("S", "animal1", "tail", "y"),
    ]

    row0 = ("labeled-data", "test", "img000.png")
    row1 = ("labeled-data", "test", "img001.png")

    assert out.loc[row0, ("S", "animal1", "nose", "x")] == 10.0
    assert out.loc[row0, ("S", "animal1", "nose", "y")] == 20.0

    # Missing bodypart in loaded frame becomes explicit NaN.
    assert pd.isna(out.loc[row0, ("S", "animal1", "tail", "x")])
    assert pd.isna(out.loc[row0, ("S", "animal1", "tail", "y")])

    # Entire second frame is in save scope but has no points.
    assert pd.isna(out.loc[row1, ("S", "animal1", "nose", "x")])
    assert pd.isna(out.loc[row1, ("S", "animal1", "tail", "y")])


def test_layer_save_table_writes_human_labels_by_the_given_scorer():
    """A save writes coordinates only (no likelihood), under the target scorer when one is given."""
    descriptor = make_descriptor(bodyparts=("nose",), individuals=("animal1",), with_likelihood=True)
    pts_meta = PointsMetadata(descriptor=descriptor, paths=["labeled-data/test/img000.png"])

    out = layer_save_table(
        np.array([[0.0, 20.0, 10.0]]),
        pts_meta,
        {"label": ["nose"], "id": ["animal1"], "likelihood": [0.7]},
        descriptor=save_descriptor(pts_meta, scorer="Jane"),
        header=WideHeader.FOUR_LEVELS,
    )

    assert "likelihood" not in set(out.columns.get_level_values("coords").astype(str))
    assert out.columns.to_list() == [
        ("Jane", "animal1", "nose", "x"),
        ("Jane", "animal1", "nose", "y"),
    ]


def test_layer_save_table_numbers_the_rows_of_a_layer_without_paths():
    """Video frames: a row per frame number with a point, as napari wrote them before dlccore."""
    descriptor = make_descriptor(bodyparts=("nose", "tail"))
    pts_meta = PointsMetadata(descriptor=descriptor, paths=None)

    out = layer_save_table(
        np.array([[2.0, 20.0, 10.0], [7.0, 40.0, 30.0]]),
        pts_meta,
        {"label": ["nose", "tail"], "id": ["", ""]},
        descriptor=descriptor,
    )

    assert out.index.to_list() == [2, 7]
    assert out.loc[2, ("S", "nose", "x")] == 10.0
    assert out.loc[7, ("S", "tail", "y")] == 40.0
    assert pd.isna(out.loc[2, ("S", "tail", "x")])
