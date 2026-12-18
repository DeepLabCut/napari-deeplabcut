from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from napari_deeplabcut.config.models import AnnotationKind
from napari_deeplabcut.core.errors import AmbiguousSaveError, MissingProvenanceError
from napari_deeplabcut.core.io import (
    resolve_output_path_from_metadata,
    write_hdf,
)

from ...conftest import make_descriptor

FRAME = "labeled-data/test/img000.png"
FRAME_ROW = ("labeled-data", "test", "img000.png")


def test_resolve_output_path_returns_none_for_machine_without_save_target():
    md = {
        "metadata": {
            "io": {
                "schema_version": 1,
                "project_root": str(Path.cwd()),
                "source_relpath_posix": "machinelabels-iter0.h5",
                "kind": AnnotationKind.MACHINE,
                "dataset_key": "df_with_missing",
            }
        }
    }
    out_path, scorer, kind = resolve_output_path_from_metadata(md)
    assert out_path is None
    assert scorer is None
    assert kind == AnnotationKind.MACHINE


def test_write_hdf_refuses_machine_without_promotion(tmp_path: Path):
    # minimal points + metadata for a machine source
    data = np.zeros((1, 3), dtype=float)
    attrs = {
        "metadata": {
            "root": str(tmp_path),
            "io": {
                "schema_version": 1,
                "project_root": str(tmp_path),
                "source_relpath_posix": "machinelabels-iter0.h5",
                "kind": AnnotationKind.MACHINE,
                "dataset_key": "df_with_missing",
            },
            # descriptor and paths are required by writer
            "descriptor": make_descriptor(bodyparts=("bp1",)),
            "paths": [FRAME],
        },
        "properties": {"label": ["bp1"], "id": [""], "likelihood": [1.0]},
    }

    with pytest.raises(MissingProvenanceError):
        write_hdf("__dlc__.h5", data, attrs)


def test_write_hdf_raises_ambiguous_when_multiple_gt_candidates_and_no_provenance(tmp_path: Path):
    # Create two GT candidates in root folder
    (tmp_path / "CollectedData_John.h5").write_bytes(b"dummy")
    (tmp_path / "CollectedData_Jane.h5").write_bytes(b"dummy")

    data = np.zeros((1, 3), dtype=float)
    attrs = {
        "metadata": {
            "root": str(tmp_path),
            "descriptor": make_descriptor(bodyparts=("bp1",)),
            "paths": [FRAME],
            # No io/source_h5 => triggers GT fallback scan => ambiguous
        },
        "properties": {"label": ["bp1"], "id": [""], "likelihood": [1.0]},
    }

    with pytest.raises(AmbiguousSaveError):
        write_hdf("__dlc__.h5", data, attrs)


def test_write_hdf_aborts_machine_without_promotion_target(tmp_path: Path):
    data = np.array([[0.0, 44.0, 55.0]], dtype=float)
    attrs = {
        "metadata": {
            "root": str(tmp_path),
            "io": {
                "schema_version": 1,
                "project_root": str(tmp_path),
                "source_relpath_posix": "machinelabels-iter0.h5",
                "kind": AnnotationKind.MACHINE,
                "dataset_key": "df_with_missing",
            },
            "descriptor": make_descriptor(bodyparts=("bp1",)),
            "paths": [FRAME],
        },
        "properties": {"label": ["bp1"], "id": [""], "likelihood": [1.0]},
    }

    with pytest.raises(MissingProvenanceError):
        write_hdf("__dlc__.h5", data, attrs)


def _write_gt(path: Path, coords: tuple[str, ...], values: list[float]) -> None:
    cols = pd.MultiIndex.from_product([["John"], ["bp1"], list(coords)], names=["scorer", "bodyparts", "coords"])
    pd.DataFrame([values], index=pd.MultiIndex.from_tuples([FRAME_ROW]), columns=cols).to_hdf(
        path, key="df_with_missing", mode="w"
    )


def _likelihood_layer_attrs(root: Path, *, labels: list[str], likelihood: list[float]) -> dict:
    """A layer whose keypoints carry a likelihood (machine-like), saved to the GT file in ``root``."""
    return {
        "metadata": {
            "root": str(root),
            "descriptor": make_descriptor(bodyparts=("bp1",), scorer="John", with_likelihood=True),
            "paths": [FRAME],
        },
        "properties": {"label": labels, "id": [""] * len(labels), "likelihood": likelihood},
    }


def test_write_hdf_merge_prevents_machine_likelihood_from_leaking(tmp_path: Path):
    """
    Regression test for GT merge-on-save.

    Machine labels may contain a likelihood coord, while GT labels should not.
    Merging must not keep it in the union of columns.
    """
    gt = tmp_path / "CollectedData_John.h5"
    _write_gt(gt, ("x", "y"), [1.0, 2.0])

    attrs = _likelihood_layer_attrs(tmp_path, labels=["bp1"], likelihood=[0.95])
    write_hdf("__dlc__.h5", np.array([[0.0, 20.0, 10.0]]), attrs)

    df_out = pd.read_hdf(gt, key="df_with_missing")
    assert "likelihood" not in df_out.columns.get_level_values("coords")
    expected = pd.DataFrame(
        [[10.0, 20.0]],
        index=pd.MultiIndex.from_tuples([FRAME_ROW]),
        columns=pd.MultiIndex.from_product([["John"], ["bp1"], ["x", "y"]], names=["scorer", "bodyparts", "coords"]),
        dtype="float32",  # dlccore writes coordinates as float32
    )
    pd.testing.assert_frame_equal(df_out, expected, check_index_type=False)


def test_write_hdf_cleans_likelihood_from_existing_gt_columns_too(tmp_path: Path):
    """
    If an existing GT file already contains likelihood columns from a
    previous bad write, they must still be removed before the merged result
    is saved again.
    """
    gt = tmp_path / "CollectedData_John.h5"
    _write_gt(gt, ("x", "y", "likelihood"), [1.0, 2.0, 0.4])

    attrs = _likelihood_layer_attrs(tmp_path, labels=["bp1"], likelihood=[0.95])
    write_hdf("__dlc__.h5", np.array([[0.0, 20.0, 10.0]]), attrs)

    df_out = pd.read_hdf(gt, key="df_with_missing")
    assert list(df_out.columns.get_level_values("coords")) == ["x", "y"]


def test_write_hdf_removes_likelihood_from_an_empty_layer(tmp_path: Path):
    """
    Regression guard: likelihood coords must be removed even when the layer
    has no points, e.g. an empty machine layer promoted to GT.
    """
    attrs = _likelihood_layer_attrs(tmp_path, labels=[], likelihood=[])
    write_hdf("__dlc__.h5", np.empty((0, 3)), attrs)

    df_out = pd.read_hdf(tmp_path / "CollectedData_John.h5", key="df_with_missing")
    assert df_out.isna().all().all()
    assert list(df_out.columns.get_level_values("coords")) == ["x", "y"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Single-animal labels are still written with three levels (decision 16: four once the latest DeepLabCut "
        "release reads labels through dlccore). Until then a layer records the header shape it came with "
        "(PointsMetadata.wide_header), because labels with one individual fit both shapes, and core.io chooses from "
        "it (layer_header, save_header). When this passes, a new file always has four levels and an existing file "
        "keeps its own: delete PointsMetadata.wide_header, layer_header and this marker."
    ),
)
def test_a_new_file_of_single_animal_labels_has_four_levels(tmp_path: Path):
    attrs = {
        "metadata": {
            "root": str(tmp_path),
            "descriptor": make_descriptor(bodyparts=("bp1",), scorer="John"),
            "paths": [FRAME],
            "wide_header": "three_levels",  # as recorded when the layer was read from a single-animal file
        },
        "properties": {"label": ["bp1"], "id": [""]},
    }

    (written, _) = write_hdf("__dlc__.h5", np.array([[0.0, 20.0, 10.0]]), attrs)

    assert "individuals" in pd.read_hdf(written, key="df_with_missing").columns.names
