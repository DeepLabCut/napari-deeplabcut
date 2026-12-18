from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from dlccore.io.labeled_data import WideHeader

import napari_deeplabcut.core.conflicts as conflicts_mod
from napari_deeplabcut.config.models import AnnotationKind, DLCProjectContext
from napari_deeplabcut.core.errors import AmbiguousSaveError, MissingProvenanceError
from napari_deeplabcut.core.label_merge import Rows

from ..conftest import make_descriptor


def _make_points_meta(
    *,
    descriptor_scorer: str | None = "scorerA",
    save_target=None,
    io_kind=AnnotationKind.GT,
    root: str | None = None,
):
    descriptor = None if descriptor_scorer is None else make_descriptor(scorer=descriptor_scorer)
    io = None if io_kind is None else SimpleNamespace(kind=io_kind)
    return SimpleNamespace(
        descriptor=descriptor,
        save_target=save_target,
        io=io,
        root=root,
        paths=["labeled-data/test/img000.png"],
        wide_header=None,
    )


def _stub_validation_pipeline(
    monkeypatch,
    *,
    pts_meta,
    attrs_obj=None,
    completed_df=None,
    old_df=None,
    stub_save_table=True,
    stub_existing_table=True,
):
    """
    Stub schema validation + parse_points_metadata + the save's labels and the file's.

    This keeps tests focused on the routing/conflict logic rather than on
    pydantic/schema correctness or merging labels, which are tested elsewhere (test_label_merge).
    """
    if attrs_obj is None:
        attrs_obj = SimpleNamespace(
            metadata={"some": "meta"},
            properties={"label": ["nose"], "id": [1]},
        )
    if completed_df is None:
        completed_df = pd.DataFrame({"completed": [1]})
    if old_df is None:
        old_df = pd.DataFrame({"old": [1]})

    monkeypatch.setattr(
        conflicts_mod.dlc_schemas.PointsLayerAttributesModel,
        "model_validate",
        lambda payload: attrs_obj,
    )
    monkeypatch.setattr(
        conflicts_mod,
        "parse_points_metadata",
        lambda metadata, drop_descriptor=False: pts_meta,
    )

    seen = {}

    def fake_layer_save_labels(data, metadata, properties, *, descriptor):
        seen["layer_save_labels"] = (data, metadata, properties, descriptor)
        return completed_df, None

    def fake_read_labels_file(path):
        seen["read_labels_file"] = Path(path)
        return SimpleNamespace(rows=Rows(old_df))

    # The stand-ins are not labels: keep them as they are.
    monkeypatch.setattr(conflicts_mod, "without_likelihood", lambda labels: labels)
    if stub_save_table:
        monkeypatch.setattr(conflicts_mod, "layer_save_labels", fake_layer_save_labels)
    if stub_existing_table:
        monkeypatch.setattr(conflicts_mod, "read_labels_file", fake_read_labels_file)

    return SimpleNamespace(
        attrs_obj=attrs_obj,
        completed_df=completed_df,
        old_df=old_df,
        seen=seen,
    )


def test_compute_overwrite_report_raises_when_descriptor_missing(monkeypatch):
    pts_meta = _make_points_meta(descriptor_scorer=None)
    _stub_validation_pipeline(monkeypatch, pts_meta=pts_meta, stub_save_table=False)

    with pytest.raises(ValueError, match="descriptor"):
        conflicts_mod.compute_overwrite_report_for_points_save(
            data=[[0, 1, 2]],
            attributes={"name": "points"},
        )


def test_compute_overwrite_report_raises_for_machine_source_without_resolved_target(monkeypatch):
    pts_meta = _make_points_meta(io_kind=AnnotationKind.MACHINE)
    _stub_validation_pipeline(monkeypatch, pts_meta=pts_meta)

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (None, None, AnnotationKind.MACHINE),
    )

    with pytest.raises(MissingProvenanceError, match="MACHINE source"):
        conflicts_mod.compute_overwrite_report_for_points_save(
            data=[[0, 1, 2]],
            attributes={"name": "points"},
        )


def test_compute_overwrite_report_raises_when_gt_fallback_is_ambiguous(monkeypatch, tmp_path):
    pts_meta = _make_points_meta(io_kind=AnnotationKind.GT)
    _stub_validation_pipeline(monkeypatch, pts_meta=pts_meta)

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (None, None, AnnotationKind.GT),
    )
    monkeypatch.setattr(
        conflicts_mod,
        "infer_dlc_project_from_points_meta",
        lambda *args, **kwargs: DLCProjectContext(
            root_anchor=tmp_path,
            dataset_folder=tmp_path,
        ),
    )

    (tmp_path / "CollectedData_a.h5").touch()
    (tmp_path / "CollectedData_b.h5").touch()

    with pytest.raises(AmbiguousSaveError) as excinfo:
        conflicts_mod.compute_overwrite_report_for_points_save(
            data=[[0, 1, 2]],
            attributes={"name": "points"},
        )

    err = excinfo.value
    assert "Multiple CollectedData_*.h5 files found" in str(err)
    assert sorted(Path(p).name for p in err.candidates) == [
        "CollectedData_a.h5",
        "CollectedData_b.h5",
    ]


def test_compute_overwrite_report_returns_none_for_non_gt_destination(monkeypatch, tmp_path):
    out = tmp_path / "machine_output.h5"

    pts_meta = _make_points_meta(
        save_target=None,
        io_kind=AnnotationKind.MACHINE,
    )
    _stub_validation_pipeline(monkeypatch, pts_meta=pts_meta)

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (str(out), None, AnnotationKind.GT),
    )

    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=[[0, 1, 2]],
        attributes={"name": "points"},
    )

    assert result is None


def test_compute_overwrite_report_returns_none_when_output_does_not_exist(monkeypatch, tmp_path):
    out = tmp_path / "CollectedData_scorerA.h5"

    pts_meta = _make_points_meta(io_kind=AnnotationKind.GT)
    _stub_validation_pipeline(monkeypatch, pts_meta=pts_meta)

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (str(out), None, AnnotationKind.GT),
    )

    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=[[0, 1, 2]],
        attributes={"name": "points"},
    )

    assert result is None


def test_compute_overwrite_report_returns_report_for_existing_gt_file_with_conflicts(monkeypatch, tmp_path):
    out = tmp_path / "CollectedData_target.h5"
    out.touch()

    old_df = pd.DataFrame({"old": [1]})
    completed_df = pd.DataFrame({"completed": [1]})

    key_conflict = object()
    deletion_conflict = object()
    report = SimpleNamespace(has_conflicts=True, marker="REPORT")

    pts_meta = _make_points_meta(io_kind=AnnotationKind.GT)
    stub = _stub_validation_pipeline(
        monkeypatch,
        pts_meta=pts_meta,
        completed_df=completed_df,
        old_df=old_df,
    )

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (str(out), "target_scorer", AnnotationKind.GT),
    )

    seen = {}

    def fake_keypoint_changes(old, new):
        seen["keypoint_changes"] = (old.labels, new.labels)
        return key_conflict, deletion_conflict

    def fake_build_report(conflicts, *, deletion_conflict, layer_name, destination_path):
        seen["build_report"] = (conflicts, deletion_conflict, layer_name, destination_path)
        return report

    monkeypatch.setattr(conflicts_mod, "keypoint_changes", fake_keypoint_changes)
    monkeypatch.setattr(conflicts_mod, "build_overwrite_conflict_report", fake_build_report)

    data = [[0, 1, 2]]
    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=data,
        attributes={"name": "my-points-layer"},
    )

    assert result is report

    saved_data, saved_meta, saved_properties, saved_descriptor = stub.seen["layer_save_labels"]
    assert saved_data is data
    assert saved_meta is pts_meta
    assert saved_properties is stub.attrs_obj.properties
    assert saved_descriptor.scorer == "target_scorer"
    assert not saved_descriptor.data_fields.has_likelihood

    assert stub.seen["read_labels_file"] == out

    assert seen["keypoint_changes"] == (old_df, completed_df)
    assert seen["build_report"] == (
        key_conflict,
        deletion_conflict,
        "my-points-layer",
        str(out),
    )


def test_compute_overwrite_report_returns_none_when_report_has_no_conflicts(monkeypatch, tmp_path):
    out = tmp_path / "CollectedData_target.h5"
    out.touch()

    old_df = pd.DataFrame({"old": [1]})
    completed_df = pd.DataFrame({"completed": [1]})
    report = SimpleNamespace(has_conflicts=False)

    pts_meta = _make_points_meta(io_kind=AnnotationKind.GT)
    _stub_validation_pipeline(
        monkeypatch,
        pts_meta=pts_meta,
        old_df=old_df,
        completed_df=completed_df,
    )

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (str(out), None, AnnotationKind.GT),
    )
    monkeypatch.setattr(conflicts_mod, "keypoint_changes", lambda old, new: ("conflicts", "deletions"))
    monkeypatch.setattr(
        conflicts_mod,
        "build_overwrite_conflict_report",
        lambda conflicts, *, deletion_conflict, layer_name, destination_path: report,
    )

    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=[[0, 1, 2]],
        attributes={"name": "my-points-layer"},
    )

    assert result is None


def test_compute_overwrite_report_falls_back_when_keyed_hdf_read_fails(monkeypatch, tmp_path):
    out = tmp_path / "CollectedData_target.h5"
    out.touch()

    table = pd.DataFrame(
        [[1.0, 2.0]],
        index=pd.MultiIndex.from_tuples([("labeled-data", "test", "img000.png")]),
        columns=pd.MultiIndex.from_product([["S"], ["nose"], ["x", "y"]], names=["scorer", "bodyparts", "coords"]),
    )
    report = SimpleNamespace(has_conflicts=True)

    pts_meta = _make_points_meta(io_kind=AnnotationKind.GT)
    _stub_validation_pipeline(
        monkeypatch,
        pts_meta=pts_meta,
        completed_df=table,
        stub_existing_table=False,
    )

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (str(out), None, AnnotationKind.GT),
    )

    calls = []

    def fake_read_hdf(path, key=None):
        calls.append((Path(path), key))
        if key is not None:
            raise KeyError("missing key")
        return table

    seen = {}

    def fake_keypoint_changes(old, new):
        seen["old"] = old.labels
        return "conflicts", "deletions"

    monkeypatch.setattr(pd, "read_hdf", fake_read_hdf)
    monkeypatch.setattr(conflicts_mod, "keypoint_changes", fake_keypoint_changes)
    monkeypatch.setattr(
        conflicts_mod,
        "build_overwrite_conflict_report",
        lambda conflicts, *, deletion_conflict, layer_name, destination_path: report,
    )

    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=[[0, 1, 2]],
        attributes={"name": "my-points-layer"},
    )

    assert result is report
    assert calls == [(out, "df_with_missing"), (out, "keypoints"), (out, None)]
    stored = seen["old"].to_wide_df(header=WideHeader.THREE_LEVELS)
    pd.testing.assert_frame_equal(stored, table.astype("float32"))  # dlccore keeps x, y as float32


def test_compute_overwrite_report_passes_deletion_conflicts_to_report_builder(monkeypatch, tmp_path):
    out = tmp_path / "CollectedData_target.h5"
    out.touch()

    old_df = pd.DataFrame({"old": [1]})
    completed_df = pd.DataFrame({"completed": [1]})

    key_conflict = pd.DataFrame([[False]])
    deletion_conflict = pd.DataFrame([[True]])
    report = SimpleNamespace(has_conflicts=True, n_deletions=1)

    pts_meta = _make_points_meta(io_kind=AnnotationKind.GT)
    _stub_validation_pipeline(
        monkeypatch,
        pts_meta=pts_meta,
        old_df=old_df,
        completed_df=completed_df,
    )

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (str(out), None, AnnotationKind.GT),
    )
    monkeypatch.setattr(conflicts_mod, "keypoint_changes", lambda old, new: (key_conflict, deletion_conflict))

    seen = {}

    def fake_build_report(conflicts, *, deletion_conflict, layer_name, destination_path):
        seen["args"] = (conflicts, deletion_conflict, layer_name, destination_path)
        return report

    monkeypatch.setattr(conflicts_mod, "build_overwrite_conflict_report", fake_build_report)

    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=[[0, 1, 2]],
        attributes={"name": "my-points-layer"},
    )

    assert result is report
    assert seen["args"] == (
        key_conflict,
        deletion_conflict,
        "my-points-layer",
        str(out),
    )


def test_compute_overwrite_report_skips_deletions_for_machine_to_gt_promotion(
    monkeypatch,
    tmp_path,
):
    """
    Machine-to-GT promotion uses non-deleting save semantics.

    The completed machine dataframe may contain NaN values for existing GT
    frames after remapping/save scope creation. Those NaNs are not applied as
    deletions by the writer and therefore must not be reported as deletions by
    the overwrite preflight.

    Valid machine overwrites of GT keypoints must still be reported.
    """
    out = tmp_path / "CollectedData_target.h5"
    out.touch()

    old_df = pd.DataFrame({"old": [1]})
    completed_df = pd.DataFrame({"completed": [1]})

    key_conflict = pd.DataFrame(
        [[True]],
        index=["img000.png"],
        columns=["nose"],
    )
    report = SimpleNamespace(
        has_conflicts=True,
        n_overwrites=1,
        n_deletions=0,
    )

    # The presence of save_target makes the destination GT, while io.kind
    # identifies the selected source layer as MACHINE.
    pts_meta = _make_points_meta(
        io_kind=AnnotationKind.MACHINE,
        save_target=object(),
    )

    _stub_validation_pipeline(
        monkeypatch,
        pts_meta=pts_meta,
        old_df=old_df,
        completed_df=completed_df,
    )

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (
            str(out),
            "target_scorer",
            AnnotationKind.MACHINE,
        ),
    )
    # A promotion never deletes: the deletions keypoint_changes finds must not reach the report.
    monkeypatch.setattr(conflicts_mod, "keypoint_changes", lambda old, new: (key_conflict, "deletions"))

    seen = {}

    def fake_build_report(
        conflicts,
        *,
        deletion_conflict,
        layer_name,
        destination_path,
    ):
        seen["args"] = (
            conflicts,
            deletion_conflict,
            layer_name,
            destination_path,
        )
        return report

    monkeypatch.setattr(
        conflicts_mod,
        "build_overwrite_conflict_report",
        fake_build_report,
    )

    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=[[0, 1, 2]],
        attributes={"name": "machinelabels-iter0"},
    )

    assert result is report
    assert seen["args"] == (
        key_conflict,
        None,
        "machinelabels-iter0",
        str(out),
    )


def test_compute_overwrite_report_returns_none_for_disjoint_machine_to_gt_promotion(
    monkeypatch,
    tmp_path,
):
    """
    A disjoint machine-to-GT promotion has only additions.

    Missing machine values are not deletions, so if there are no finite
    overwrite conflicts the preflight must return None and show no warning.
    """
    out = tmp_path / "CollectedData_target.h5"
    out.touch()

    old_df = pd.DataFrame({"old": [1]})
    completed_df = pd.DataFrame({"completed": [1]})

    no_overwrites = pd.DataFrame(
        [[False]],
        index=["img000.png"],
        columns=["nose"],
    )

    pts_meta = _make_points_meta(
        io_kind=AnnotationKind.MACHINE,
        save_target=object(),
    )

    _stub_validation_pipeline(
        monkeypatch,
        pts_meta=pts_meta,
        old_df=old_df,
        completed_df=completed_df,
    )

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (
            str(out),
            "target_scorer",
            AnnotationKind.MACHINE,
        ),
    )
    # Missing machine values are not deletions: whatever keypoint_changes finds, there are none to report.
    monkeypatch.setattr(conflicts_mod, "keypoint_changes", lambda old, new: (no_overwrites, "deletions"))

    result = conflicts_mod.compute_overwrite_report_for_points_save(
        data=[[0, 1, 2]],
        attributes={"name": "machinelabels-iter0"},
    )

    assert result is None


def test_compute_overwrite_report_raises_when_gt_fallback_has_no_root_and_no_dataset_dir(monkeypatch):
    pts_meta = _make_points_meta(io_kind=AnnotationKind.GT, root=None)
    _stub_validation_pipeline(monkeypatch, pts_meta=pts_meta)

    monkeypatch.setattr(
        conflicts_mod,
        "resolve_output_path_from_metadata",
        lambda attributes: (None, None, AnnotationKind.GT),
    )
    monkeypatch.setattr(
        conflicts_mod,
        "infer_dlc_project_from_points_meta",
        lambda *args, **kwargs: DLCProjectContext(),
    )

    with pytest.raises(MissingProvenanceError, match="GT fallback requires root"):
        conflicts_mod.compute_overwrite_report_for_points_save(
            data=[[0, 1, 2]],
            attributes={"name": "points"},
        )


def test_compute_overwrite_report_for_extracted_labels_row_returns_none_when_output_missing(tmp_path):
    out = tmp_path / "machinelabels-iter0.h5"

    result = conflicts_mod.compute_overwrite_report_for_extracted_labels_row(out, Rows("new"))

    assert result is None


def _stub_extracted_file(monkeypatch, old):
    """The machinelabels file holds ``old``; the extracted frame is put on its keypoints as it is."""
    seen = {}

    def fake_read_labels_file(path):
        seen.setdefault("read_labels_file", []).append(Path(path))
        return SimpleNamespace(rows=Rows(old))

    monkeypatch.setattr(conflicts_mod, "read_labels_file", fake_read_labels_file)
    monkeypatch.setattr(conflicts_mod, "on_keypoints_of", lambda labels, descriptor: labels)
    monkeypatch.setattr(conflicts_mod, "Rows", lambda labels, rows=None: Rows(labels, rows))
    return seen


class _Labels(SimpleNamespace):
    descriptor = "file descriptor"


def test_compute_overwrite_report_for_extracted_labels_row_returns_report(monkeypatch, tmp_path):
    out = tmp_path / "machinelabels-iter0.h5"
    out.touch()

    old, new = _Labels(name="old"), _Labels(name="new")
    key_conflict = object()
    report = SimpleNamespace(has_conflicts=True)
    seen = _stub_extracted_file(monkeypatch, old)

    def fake_keypoint_changes(old_side, new_side):
        seen["keypoint_changes"] = (old_side.labels, new_side.labels)
        return key_conflict, "deletions"

    def fake_build_report(conflicts, *, layer_name, destination_path):
        seen["build_report"] = (conflicts, layer_name, destination_path)
        return report

    monkeypatch.setattr(conflicts_mod, "keypoint_changes", fake_keypoint_changes)
    monkeypatch.setattr(conflicts_mod, "build_overwrite_conflict_report", fake_build_report)

    result = conflicts_mod.compute_overwrite_report_for_extracted_labels_row(
        out,
        Rows(new),
        layer_name="extracted-row",
    )

    assert result is report
    assert seen["read_labels_file"] == [out]
    assert seen["keypoint_changes"] == (old, new)
    assert seen["build_report"] == (key_conflict, "extracted-row", str(out))


def test_compute_overwrite_report_for_extracted_labels_row_returns_none_when_report_has_no_conflicts(
    monkeypatch,
    tmp_path,
):
    out = tmp_path / "machinelabels-iter0.h5"
    out.touch()

    report = SimpleNamespace(has_conflicts=False)
    _stub_extracted_file(monkeypatch, _Labels(name="old"))
    monkeypatch.setattr(conflicts_mod, "keypoint_changes", lambda old, new: ("conflicts", "deletions"))
    monkeypatch.setattr(
        conflicts_mod,
        "build_overwrite_conflict_report",
        lambda conflicts, *, layer_name, destination_path: report,
    )

    result = conflicts_mod.compute_overwrite_report_for_extracted_labels_row(
        out,
        Rows(_Labels(name="new")),
        layer_name="extracted-row",
    )

    assert result is None
