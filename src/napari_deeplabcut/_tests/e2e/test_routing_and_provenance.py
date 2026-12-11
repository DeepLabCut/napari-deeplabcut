import importlib
import logging

import numpy as np
import pandas as pd
import pytest
from napari.layers import Points

import napari_deeplabcut._widgets as widgets_mod
from napari_deeplabcut.config.models import AnnotationKind
from napari_deeplabcut.core.errors import MissingProvenanceError

from .utils import (
    _assert_only_these_files_changed,
    _make_dlc_project_with_multiple_gt,
    _make_labeled_folder_with_machine_only,
    _make_project_config_and_frames_no_gt,
    _set_or_add_bodypart_xy,
    _snapshot_coords,
    _write_dlc_config,
    _write_frames,
    file_sig,
)

logger = logging.getLogger(__name__)


@pytest.fixture
def save_workflow_mod():
    """
    Module object where PointsLayerSaveWorkflow is defined and whose imported
    names must be monkeypatched for save-flow tests.
    """
    return importlib.import_module(widgets_mod.PointsLayerSaveWorkflow.__module__)


@pytest.fixture
def forbid_project_config_dialog(monkeypatch, save_workflow_mod):
    monkeypatch.setattr(
        save_workflow_mod,
        "prompt_for_project_config_for_save",
        lambda *args, **kwargs: pytest.fail("Unexpected project-config dialog."),
    )
    monkeypatch.setattr(
        save_workflow_mod,
        "maybe_confirm_dataset_path_rewrite",
        lambda *args, **kwargs: pytest.fail("Unexpected dataset path rewrite confirmation."),
    )
    monkeypatch.setattr(
        save_workflow_mod,
        "warn_existing_dataset_folder_conflict",
        lambda *args, **kwargs: pytest.fail("Unexpected dataset-folder conflict warning."),
    )


@pytest.fixture
def skip_project_config_dialog(monkeypatch, save_workflow_mod):
    """
    Simulate the new promotion policy when no config.yaml exists.

    The save flow now asks whether the user wants to locate a DLC config.yaml
    before falling back to sidecar/manual scorer entry. In these no-config e2e
    scenarios, emulate the user explicitly choosing to continue without config.
    """
    from napari_deeplabcut.ui import dialogs as ui_dialogs

    calls = {"count": 0, "kwargs": None}

    def _skip(*args, **kwargs):
        calls["count"] += 1
        calls["kwargs"] = kwargs
        return ui_dialogs.ProjectConfigPromptResult(
            action=ui_dialogs.ProjectConfigPromptAction.SKIP,
        )

    monkeypatch.setattr(save_workflow_mod, "prompt_for_project_config_for_save", _skip)
    return calls


def _get_single_point_label_at_xy(
    layer: Points,
    *,
    x: float,
    y: float,
    atol: float = 1e-6,
) -> str:
    """
    Return the plugin-visible label for the unique point at x/y.

    napari Points data is [frame, y, x], so:
      data[:, 1] == y
      data[:, 2] == x
    """
    labels = np.asarray(layer.properties.get("label", []), dtype=object)
    data = np.asarray(layer.data)

    assert data.ndim == 2 and data.shape[1] >= 3, data
    assert len(labels) == len(data), f"Property/data length mismatch: labels={len(labels)} data={len(data)}"

    mask = np.isclose(data[:, 2], x, atol=atol) & np.isclose(data[:, 1], y, atol=atol)

    assert mask.any(), f"Expected a point at x={x}, y={y}. Observed data: {data}; labels: {list(labels)}"

    matching_labels = labels[mask]
    assert len(matching_labels) == 1, (
        f"Expected exactly one point at x={x}, y={y}; got labels={list(matching_labels)} data={data[mask]}"
    )

    return str(matching_labels[0])


def _assert_points_layer_has_label_xy(
    layer: Points,
    label: str,
    *,
    x: float,
    y: float,
    atol: float = 1e-6,
):
    """
    Assert a plugin-visible Points layer contains `label` at x/y.

    napari Points data is [frame, y, x].
    """
    labels = np.asarray(layer.properties.get("label", []), dtype=object)
    data = np.asarray(layer.data)

    assert data.ndim == 2 and data.shape[1] >= 3, data
    assert len(labels) == len(data), f"Property/data length mismatch: labels={len(labels)} data={len(data)}"

    mask = labels == label
    assert mask.any(), f"Expected at least one point for {label!r}. Observed labels: {list(labels)}"

    xy_match = np.isclose(data[mask, 2], x, atol=atol) & np.isclose(data[mask, 1], y, atol=atol)

    assert xy_match.any(), f"Expected {label!r} at x={x}, y={y}. Observed data for label: {data[mask]}"


@pytest.mark.usefixtures("qtbot")
def test_save_routes_to_correct_gt_when_multiple_gt_exist(
    viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm
):
    """
    Contract: Saving a Points layer must write back ONLY to the file it came from.
    No 'first CollectedData*.h5' selection when multiple exist.
    """
    overwrite_confirm.forbid()

    project, config_path, labeled_folder, gt_paths, _ = _make_dlc_project_with_multiple_gt(
        tmp_path, scorers=("John", "Jane"), with_machine=False
    )
    gt_a, gt_b = gt_paths

    before = {p: _snapshot_coords(p) for p in gt_paths}
    # Open both GT files explicitly so we get two Points layers
    viewer.open(str(gt_a), plugin="napari-deeplabcut")
    viewer.open(str(gt_b), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len([ly for ly in viewer.layers if isinstance(ly, Points)]) >= 2, timeout=10_000)
    qtbot.wait(200)

    # Select the layer corresponding to gt_b
    points_b = next((ly for ly in viewer.layers if isinstance(ly, Points) and ly.name == gt_b.stem), None)
    assert points_b is not None, f"Expected a Points layer named {gt_b.stem}"

    store_b = keypoint_controls.get_layer_store(points_b)
    assert store_b is not None

    # Fill NaNs for bodypart2 in B only (no overwrite dialog)
    _set_or_add_bodypart_xy(points_b, store_b, "bodypart2", x=77.0, y=66.0)

    logger.info("BEFORE SAVE : name=%s, sig=%s", gt_paths[0].name, file_sig(gt_paths[0]))
    logger.info("BEFORE SAVE : name=%s, sig=%s", gt_paths[1].name, file_sig(gt_paths[1]))

    viewer.layers.selection.active = points_b
    logger.info("Layer selected for save: %s", points_b.name)
    # logger.info("Layer metadata: %s", points_b.metadata)
    viewer.layers.save("__dlc__.h5", selected=True, plugin="napari-deeplabcut")

    logger.info("AFTER SAVE : name=%s, sig=%s", gt_paths[0].name, file_sig(gt_paths[0]))
    logger.info("AFTER SAVE : name=%s, sig=%s", gt_paths[1].name, file_sig(gt_paths[1]))

    qtbot.wait(200)

    after = {p: _snapshot_coords(p) for p in gt_paths}

    _assert_only_these_files_changed(before, after, changed={gt_b})
    assert after[gt_b]["b2x"] == 77.0


@pytest.mark.usefixtures("qtbot")
def test_machine_layer_does_not_modify_gt_on_save(viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm):
    """
    Contract: machine outputs must never save to their own file.
    Users must explicitly provide a scorer name that is then used to save the h5.
    """
    overwrite_confirm.forbid()

    project, config_path, labeled_folder, gt_paths, machine_path = _make_dlc_project_with_multiple_gt(
        tmp_path, scorers=("John", "Jane"), with_machine=True
    )
    assert machine_path is not None

    before = {p: _snapshot_coords(p) for p in gt_paths + [machine_path]}

    viewer.open(str(machine_path), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len([ly for ly in viewer.layers if isinstance(ly, Points)]) >= 1, timeout=10_000)
    qtbot.wait(200)

    machine_layer = next((ly for ly in viewer.layers if isinstance(ly, Points) and ly.name == machine_path.stem), None)
    assert machine_layer is not None

    store = keypoint_controls.get_layer_store(machine_layer)
    assert store is not None

    # Fill NaNs in machine file (no overwrite prompt)
    _set_or_add_bodypart_xy(machine_layer, store, "bodypart2", x=55.0, y=44.0)

    viewer.layers.selection.active = machine_layer

    with pytest.raises(MissingProvenanceError):
        viewer.layers.save("__dlc__.h5", selected=True, plugin="napari-deeplabcut")

    qtbot.wait(200)

    after = {p: _snapshot_coords(p) for p in gt_paths + [machine_path]}

    # Machine file should be unchanged (no save path),
    # and GT files should be unchanged (machine edits must not touch GT).
    _assert_only_these_files_changed(before, after, changed=set())
    # assert after[machine_path]["b2x"] == 55.0


@pytest.mark.usefixtures("qtbot")
def test_layer_rename_does_not_change_save_target(viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm):
    """
    Contract: layer renaming must not redirect output or create new file.
    """
    overwrite_confirm.forbid()

    project, config_path, labeled_folder, gt_paths, _ = _make_dlc_project_with_multiple_gt(
        tmp_path, scorers=("John", "Jane"), with_machine=False
    )
    gt_a = gt_paths[0]

    before = {p: _snapshot_coords(p) for p in gt_paths}

    viewer.open(str(gt_a), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len([ly for ly in viewer.layers if isinstance(ly, Points)]) >= 1, timeout=10_000)
    qtbot.wait(200)

    layer = next((ly for ly in viewer.layers if isinstance(ly, Points) and ly.name == gt_a.stem), None)
    assert layer is not None
    store = keypoint_controls.get_layer_store(layer)
    assert store is not None

    # Rename in UI
    layer.name = "foo"

    # Fill NaNs so no overwrite dialog
    _set_or_add_bodypart_xy(layer, store, "bodypart2", x=12.0, y=34.0)

    viewer.layers.selection.active = layer
    viewer.layers.save("__dlc__.h5", selected=True, plugin="napari-deeplabcut")
    qtbot.wait(200)

    # Must not create foo.h5 in the folder
    assert not (gt_a.parent / "foo.h5").exists(), "Renaming must not create foo.h5"

    after = {p: _snapshot_coords(p) for p in gt_paths}
    _assert_only_these_files_changed(before, after, changed={gt_a})


@pytest.mark.usefixtures("qtbot")
def test_ambiguous_placeholder_save_aborts_when_multiple_gt_exist(
    viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm
):
    """
    Contract: If provenance is missing and multiple candidate GT files exist,
    save must refuse (deterministic) rather than silently choosing.
    """
    overwrite_confirm.forbid()

    project, config_path, labeled_folder, gt_paths, _ = _make_dlc_project_with_multiple_gt(
        tmp_path, scorers=("John", "Jane"), with_machine=False
    )

    before = {p: _snapshot_coords(p) for p in gt_paths}

    from napari_deeplabcut.core import keypoints

    # Open config first => placeholder points layer
    viewer.open(str(config_path), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len([ly for ly in viewer.layers if isinstance(ly, Points)]) >= 1, timeout=5_000)
    qtbot.wait(200)

    placeholder = next((ly for ly in viewer.layers if isinstance(ly, Points)), None)
    assert placeholder is not None

    # Ensure it's a placeholder (no actual data)
    assert placeholder.data is None or len(placeholder.data) == 0

    # Open labeled folder (images) so root/paths are present for saving attempt
    viewer.open(str(labeled_folder), plugin="napari-deeplabcut")
    qtbot.wait(200)

    store = keypoint_controls.get_layer_store(placeholder)
    assert store is not None

    # Add a point to placeholder
    store.current_keypoint = keypoints.Keypoint("bodypart2", "")
    placeholder.add(np.array([0.0, 33.0, 44.0], dtype=float))

    viewer.layers.selection.active = placeholder

    # Expect save to abort deterministically
    try:
        viewer.layers.save("__dlc__.h5", selected=True, plugin="napari-deeplabcut")
    except Exception:
        pass  # acceptable in headless/test mode

    qtbot.wait(200)

    after = {p: _snapshot_coords(p) for p in gt_paths}
    _assert_only_these_files_changed(before, after, changed=set())


@pytest.mark.usefixtures("qtbot")
def test_folder_open_loads_all_h5_when_multiple_exist(viewer, qtbot, tmp_path):
    """
    Contract: Opening a labeled-data folder with multiple H5 files should not
    silently pick the first one. Preferred policy: load all as separate Points layers.
    """
    project, config_path, labeled_folder, gt_paths, machine_path = _make_dlc_project_with_multiple_gt(
        tmp_path, scorers=("John", "Jane"), with_machine=True
    )

    viewer.open(str(labeled_folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len(viewer.layers) >= 2, timeout=10_000)  # images + points at least
    qtbot.wait(200)

    pts = [ly for ly in viewer.layers if isinstance(ly, Points)]
    # Expected: one points layer per H5 file (2 GT + 1 machine)
    assert len(pts) == 3, f"Expected 3 Points layers (2 GT + 1 machine), got {len(pts)}: {[p.name for p in pts]}"
    # ------------------------------------------------------------------
    # New assertion: each Points layer must carry authoritative source_h5
    # matching the file it originated from (stable across layer renames).
    # ------------------------------------------------------------------
    all_expected = list(gt_paths) + ([machine_path] if machine_path is not None else [])
    expected_by_stem = {p.stem: str(p.expanduser().resolve()) for p in all_expected}

    for ly in pts:
        assert "source_h5" in ly.metadata, f"Missing source_h5 in layer.metadata for {ly.name}"
        # Ensure it points to the actual file for that layer stem
        assert ly.metadata["source_h5"] == expected_by_stem[ly.name], (
            f"Layer {ly.name} has wrong source_h5:\n"
            f"  got: {ly.metadata['source_h5']}\n"
            f"  expected: {expected_by_stem[ly.name]}"
        )

        assert "io" in (ly.metadata or {}), f"Missing io provenance dict in layer.metadata for {ly.name}"
        assert ly.metadata["io"].get("source_relpath_posix"), f"io.source_relpath_posix missing for {ly.name}"


@pytest.mark.usefixtures("qtbot")
def test_config_first_save_writes_gt_into_dataset_folder(viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm):
    """
    Regression: config-first workflow must save CollectedData_<scorer>.h5 inside
    project/labeled-data/<dataset>/, not next to config.yaml.
    """
    overwrite_confirm.forbid()

    project, config_path, labeled_folder = _make_project_config_and_frames_no_gt(tmp_path)

    # Open config first -> placeholder points layer
    viewer.open(str(config_path), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)

    # Open dataset folder -> provides dataset context
    viewer.open(str(labeled_folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len(viewer.layers) >= 2, timeout=10_000)
    qtbot.wait(200)

    pts_layers = [ly for ly in viewer.layers if isinstance(ly, Points)]
    assert pts_layers, "Expected a Points layer from config.yaml"

    points = pts_layers[0]
    store = keypoint_controls.get_layer_store(points)
    assert store is not None

    # Add a point and save
    _set_or_add_bodypart_xy(points, store, "bodypart1", x=11.0, y=22.0)

    viewer.layers.selection.active = points
    viewer.layers.save("__dlc__.h5", selected=True, plugin="napari-deeplabcut")
    qtbot.wait(300)

    expected = labeled_folder / "CollectedData_John.h5"
    assert expected.exists(), f"Expected GT to be created in dataset folder: {expected}"

    wrong = project / "CollectedData_John.h5"
    assert not wrong.exists(), f"Must not save next to config.yaml: {wrong}"


@pytest.mark.usefixtures("qtbot")
def test_promotion_first_save_skip_config_then_prompt_scorer_and_create_sidecar(
    viewer, keypoint_controls, qtbot, tmp_path, inputdialog, skip_project_config_dialog
):
    """
    First save on a machine/prediction layer (no config.yaml, no sidecar):
    - offers project-config lookup first
    - user continues without config
    - then prompts for scorer
    - writes .napari-deeplabcut.json sidecar
    - creates CollectedData_<scorer>.h5
    - does NOT modify machinelabels-iter0.h5
    """
    labeled_folder = _make_labeled_folder_with_machine_only(tmp_path)

    machine_path = labeled_folder / "machinelabels-iter0.h5"
    machine_pre = pd.read_hdf(machine_path, key="df_with_missing")

    # Open folder
    viewer.open(str(labeled_folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len(viewer.layers) >= 2, timeout=10_000)
    qtbot.wait(200)

    # Find machine points layer
    pts_layers = [ly for ly in viewer.layers if isinstance(ly, Points)]
    assert any(p.name == "machinelabels-iter0" for p in pts_layers)
    machine_layer = next(p for p in pts_layers if p.name == "machinelabels-iter0")

    # Edit: add bodypart2 (use helper that works across versions)
    store = keypoint_controls.get_layer_store(machine_layer)
    assert store is not None
    _set_or_add_bodypart_xy(machine_layer, store, "bodypart2", x=44.0, y=33.0)

    # Set user input for scorer
    inputdialog.set("Alice", ok=True)

    # Save via the widget path (ensures prompt runs)
    viewer.layers.selection.active = machine_layer
    keypoint_controls.viewer.layers.selection.active = machine_layer
    keypoint_controls.viewer.layers.selection.select_only(machine_layer)

    assert "io" in machine_layer.metadata
    assert machine_layer.metadata["io"].get("kind") in ("machine", AnnotationKind.MACHINE)

    # Call your menu-hooked save action (this hits promotion logic)
    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(200)
    assert "save_target" in machine_layer.metadata, machine_layer.metadata.keys()

    viewer.layers.selection.active = machine_layer
    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(200)

    assert skip_project_config_dialog["count"] == 1
    assert skip_project_config_dialog["kwargs"]["resolve_scorer"] is True
    assert "save_target" in machine_layer.metadata, machine_layer.metadata.keys()

    # Sidecar created
    sidecar = labeled_folder / ".napari-deeplabcut.json"
    assert sidecar.exists()
    assert "Alice" in sidecar.read_text(encoding="utf-8")

    # GT created
    gt_path = labeled_folder / "CollectedData_Alice.h5"
    assert gt_path.exists()

    # Machine file unchanged
    machine_post = pd.read_hdf(machine_path, key="df_with_missing")
    pd.testing.assert_frame_equal(machine_pre, machine_post)


@pytest.mark.usefixtures("qtbot")
def test_promotion_second_save_skip_config_then_use_sidecar_without_scorer_prompt(
    viewer, keypoint_controls, qtbot, tmp_path, inputdialog, skip_project_config_dialog
):
    """
    After sidecar exists, saving again with no config.yaml available:
    - offers project-config lookup first
    - user continues without config
    - QInputDialog.getText not called because sidecar provides scorer
    - writes/updates same CollectedData_<scorer>.h5
    - machine file unchanged
    """
    labeled_folder = _make_labeled_folder_with_machine_only(tmp_path)

    # Pre-create sidecar (as if first run already happened)
    sidecar = labeled_folder / ".napari-deeplabcut.json"
    sidecar.write_text('{"schema_version": 1, "default_scorer": "Alice"}', encoding="utf-8")

    machine_path = labeled_folder / "machinelabels-iter0.h5"
    machine_pre = pd.read_hdf(machine_path, key="df_with_missing")

    controls = keypoint_controls
    viewer.window.add_dock_widget(controls, name="Keypoint controls", area="right")

    viewer.open(str(labeled_folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len(viewer.layers) >= 2, timeout=10_000)
    qtbot.wait(200)

    pts_layers = [ly for ly in viewer.layers if isinstance(ly, Points)]
    machine_layer = next(p for p in pts_layers if p.name == "machinelabels-iter0")

    store = controls.get_layer_store(machine_layer)
    assert store is not None
    _set_or_add_bodypart_xy(machine_layer, store, "bodypart1", x=99.0, y=88.0)

    # No prompt expected
    inputdialog.forbid()

    # Save via widget path
    controls._save_layers_dialog(selected=True)
    qtbot.wait(200)

    assert inputdialog.calls == 0

    gt_path = labeled_folder / "CollectedData_Alice.h5"
    assert gt_path.exists()

    machine_post = pd.read_hdf(machine_path, key="df_with_missing")
    pd.testing.assert_frame_equal(machine_pre, machine_post)

    viewer.layers.selection.active = machine_layer
    controls._save_layers_dialog(selected=True)
    qtbot.wait(200)

    assert skip_project_config_dialog["count"] == 1
    assert skip_project_config_dialog["kwargs"]["resolve_scorer"] is True
    assert inputdialog.calls == 0


@pytest.mark.usefixtures("qtbot")
def test_projectless_folder_save_can_associate_with_config_and_coerce_paths_to_dlc_row_keys(
    viewer,
    keypoint_controls,
    qtbot,
    tmp_path,
    monkeypatch,
    overwrite_confirm,
    save_workflow_mod,
):
    """
    Contract: a project-less labeled folder can be associated with a chosen DLC
    project at save time by rewriting safe paths to canonical DLC row keys.

    E2E goals
    ---------
    - Use the current external folder name as the target dataset name.
    - Save into the chosen DLC project's labeled-data/<dataset>/ folder.
    - Use normalized DLC row-key metadata consistently for overwrite preflight
      and actual write.
    - Persist the improved metadata on the live layer after successful save.
    - Reopen the saved H5 through the plugin and recover the same plugin-visible
      keypoint annotation.

    Non-goals
    ---------
    - Do not assert the raw pandas/HDF row-index representation.
      Mixed-depth paths may be represented internally as padded MultiIndex rows.
      That is a lower-level writer/dataframe contract, not this E2E contract.
    - Do not require the current files to already be inside the selected project.
    - Do not move external image files on disk.
    - Unrelated outside paths are invalid for a successful association save and
        are covered by the refusal test.
    - Do not test active-keypoint selection mechanics. This test records the
      actual plugin-visible label assigned to the added point and verifies that
      label survives save/readback.
    """
    overwrite_confirm.forbid()

    project, config_path, _project_dataset_folder = _make_project_config_and_frames_no_gt(tmp_path)

    # External project-less folder that the user labeled outside the project.
    external_folder = tmp_path / "session_external"
    external_folder.mkdir()

    inside_abs = external_folder / "img001.png"
    inside_abs.write_bytes(b"placeholder")
    dataset = external_folder.name

    outside_dir = tmp_path / "external-images"
    outside_dir.mkdir()
    outside_img = outside_dir / "img999.png"
    outside_img.write_bytes(b"placeholder")

    # Open config first -> placeholder/config-derived Points layer.
    viewer.open(str(config_path), plugin="napari-deeplabcut")
    qtbot.waitUntil(
        lambda: any(isinstance(ly, Points) for ly in viewer.layers),
        timeout=5_000,
    )
    qtbot.wait(200)

    points = next(ly for ly in viewer.layers if isinstance(ly, Points))
    store = keypoint_controls.get_layer_store(points)
    assert store is not None

    # Simulate a project-less labeled folder association candidate.
    #
    # This mirrors a layer that has image/path context, but no known DLC project.
    # The save workflow should ask the user to associate it with config.yaml.
    points.metadata = dict(points.metadata or {})
    points.metadata["root"] = str(external_folder)
    points.metadata["paths"] = [
        str(inside_abs),  # direct child of source_root -> should coerce
        "img002.png",  # basename -> should coerce
        f"labeled-data/{dataset}/img003.png",  # already canonical -> preserve
    ]
    points.metadata.pop("project", None)

    # Add one visible annotation using the plugin-facing helper.
    #
    # The plugin add wrapper owns keypoint assignment. In this E2E test we
    # intentionally record the actual plugin-visible label assigned to the
    # point, then assert that the same label/coordinate survives save + reopen.
    _set_or_add_bodypart_xy(points, store, "bodypart1", x=22.0, y=11.0)

    saved_label = _get_single_point_label_at_xy(
        points,
        x=22.0,
        y=11.0,
    )

    import napari_deeplabcut.core.conflicts as conflicts
    from napari_deeplabcut.ui import dialogs as ui_dialogs

    real_compute = conflicts.compute_overwrite_report_for_points_save
    captured = {}

    def _wrapped_compute(data, attributes):
        captured["attributes"] = attributes
        return real_compute(data, attributes)

    # Simulate the user choosing the project config.yaml.
    monkeypatch.setattr(
        save_workflow_mod,
        "prompt_for_project_config_for_save",
        lambda *args, **kwargs: ui_dialogs.ProjectConfigPromptResult(
            action=ui_dialogs.ProjectConfigPromptAction.ASSOCIATE,
            config_path=str(config_path),
        ),
    )

    # Simulate accepting the metadata path rewrite confirmation.
    monkeypatch.setattr(
        save_workflow_mod,
        "maybe_confirm_dataset_path_rewrite",
        lambda *args, **kwargs: True,
    )

    # Capture the exact metadata seen by overwrite preflight.
    monkeypatch.setattr(
        save_workflow_mod,
        "compute_overwrite_report_for_points_save",
        _wrapped_compute,
    )

    viewer.layers.selection.active = points
    keypoint_controls.viewer.layers.selection.active = points
    keypoint_controls.viewer.layers.selection.select_only(points)

    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(300)

    # After project association, save should route into the chosen project's
    # labeled-data/<dataset>/ folder inferred from rewritten metadata.
    expected_dataset_dir = project / "labeled-data" / dataset
    expected_h5 = expected_dataset_dir / "CollectedData_John.h5"
    expected_csv = expected_dataset_dir / "CollectedData_John.csv"

    assert expected_h5.exists(), f"Expected H5 to be created: {expected_h5}"
    assert expected_csv.exists(), f"Expected CSV to be created: {expected_csv}"

    # It must not create GT files next to the external source folder.
    assert not (external_folder / "CollectedData_John.h5").exists()
    assert not (external_folder / "CollectedData_John.csv").exists()

    expected_paths = [
        f"labeled-data/{dataset}/{inside_abs.name}",
        f"labeled-data/{dataset}/img002.png",
        f"labeled-data/{dataset}/img003.png",
    ]

    # Preflight saw normalized metadata.
    assert captured["attributes"]["metadata"]["project"] == str(project)
    assert captured["attributes"]["metadata"]["paths"] == expected_paths

    # Live layer metadata persisted the successful normalization.
    assert points.metadata["project"] == str(project)
    assert points.metadata["paths"] == expected_paths

    # E2E readback contract:
    # the plugin should be able to reopen the saved H5 and recover the same
    # plugin-visible annotation.
    existing = set(viewer.layers)

    viewer.open(str(expected_h5), plugin="napari-deeplabcut")
    qtbot.waitUntil(
        lambda: any(isinstance(ly, Points) and ly not in existing for ly in viewer.layers),
        timeout=10_000,
    )
    qtbot.wait(200)

    reopened = next(ly for ly in viewer.layers if isinstance(ly, Points) and ly not in existing)

    _assert_points_layer_has_label_xy(
        reopened,
        saved_label,
        x=22.0,
        y=11.0,
    )

    reopened_paths = [str(path).replace("\\", "/") for path in (reopened.metadata.get("paths") or [])]

    expected_saved_path = f"labeled-data/{dataset}/{inside_abs.name}"
    assert expected_saved_path in reopened_paths, (
        f"Expected reopened layer metadata paths to include {expected_saved_path!r}. Observed paths: {reopened_paths}"
    )


@pytest.mark.usefixtures("qtbot")
def test_projectless_folder_save_refuses_when_target_dataset_folder_already_contains_files(
    viewer,
    keypoint_controls,
    qtbot,
    tmp_path,
    monkeypatch,
    overwrite_confirm,
    save_workflow_mod,
):
    """
    Contract: project-association save must refuse if the target dataset folder
    already exists in the chosen project and contains files.
    """
    overwrite_confirm.forbid()

    project, config_path, existing_project_dataset = _make_project_config_and_frames_no_gt(tmp_path)
    dataset = existing_project_dataset.name

    # Existing populated target dataset folder inside project -> must refuse
    assert existing_project_dataset.exists()
    assert any(existing_project_dataset.iterdir()), "Expected existing project dataset folder to already contain files."

    # External project-less folder with the SAME dataset name
    external_parent = tmp_path / "external-root"
    external_parent.mkdir()
    external_folder = external_parent / dataset
    external_folder.mkdir()

    external_img = external_folder / "img_external.png"
    external_img.write_bytes(b"placeholder")

    from napari_deeplabcut.core import keypoints

    viewer.open(str(config_path), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)

    points = next(ly for ly in viewer.layers if isinstance(ly, Points))
    store = keypoint_controls.get_layer_store(points)
    assert store is not None

    points.metadata = dict(points.metadata or {})
    points.metadata["root"] = str(external_folder)
    points.metadata["paths"] = [str(external_img)]
    points.metadata.pop("project", None)

    store.current_keypoint = keypoints.Keypoint("bodypart1", "")
    points.add(np.array([0.0, 11.0, 22.0], dtype=float))

    warned = {}

    from napari_deeplabcut.ui import dialogs as ui_dialogs

    monkeypatch.setattr(
        save_workflow_mod,
        "prompt_for_project_config_for_save",
        lambda *args, **kwargs: ui_dialogs.ProjectConfigPromptResult(
            action=ui_dialogs.ProjectConfigPromptAction.ASSOCIATE,
            config_path=str(config_path),
        ),
    )
    monkeypatch.setattr(
        save_workflow_mod,
        "warn_existing_dataset_folder_conflict",
        lambda *args, **kwargs: warned.setdefault("called", True),
    )
    monkeypatch.setattr(
        save_workflow_mod,
        "maybe_confirm_dataset_path_rewrite",
        lambda *args, **kwargs: True,
    )

    keypoint_controls.viewer.layers.selection.active = points
    keypoint_controls.viewer.layers.selection.select_only(points)

    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(200)

    assert warned.get("called", False), "Expected conflict warning for populated target dataset folder."

    # No GT should be created in the external folder because association was refused.
    assert not (external_folder / "CollectedData_John.h5").exists()


@pytest.mark.usefixtures("qtbot")
def test_promotion_nearby_config_wins_no_dialog_no_prompt(
    viewer,
    keypoint_controls,
    qtbot,
    tmp_path,
    monkeypatch,
    inputdialog,
    save_workflow_mod,
):
    """
    If a valid DLC config.yaml is discoverable near a machine-labeled layer,
    promotion must use the scorer from that config without showing either:
    - the project-config selection dialog
    - the manual scorer prompt

    Sidecar, if present, must be ignored in favor of config.yaml.
    """
    project, config_path, labeled_folder, _gt_paths, machine_path = _make_dlc_project_with_multiple_gt(
        tmp_path, scorers=("John", "Jane"), with_machine=True
    )
    assert machine_path is not None

    # Create a conflicting sidecar scorer to prove config.yaml wins.
    sidecar = labeled_folder / ".napari-deeplabcut.json"
    sidecar.write_text('{"schema_version": 1, "default_scorer": "Alice"}', encoding="utf-8")

    machine_pre = pd.read_hdf(machine_path, key="df_with_missing")

    dialog_calls = {"count": 0}

    def _unexpected_config_dialog(*args, **kwargs):
        dialog_calls["count"] += 1
        pytest.fail("Config-selection dialog must not appear when nearby config.yaml is auto-discovered.")

    monkeypatch.setattr(
        save_workflow_mod,
        "prompt_for_project_config_for_save",
        _unexpected_config_dialog,
    )

    # Manual scorer prompt must not be used either.
    inputdialog.forbid()

    viewer.open(str(labeled_folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len(viewer.layers) >= 2, timeout=10_000)
    qtbot.wait(200)

    pts_layers = [ly for ly in viewer.layers if isinstance(ly, Points)]
    machine_layer = next(p for p in pts_layers if p.name == machine_path.stem)

    store = keypoint_controls.get_layer_store(machine_layer)
    assert store is not None
    _set_or_add_bodypart_xy(machine_layer, store, "bodypart2", x=54.0, y=43.0)

    viewer.layers.selection.active = machine_layer
    keypoint_controls.viewer.layers.selection.active = machine_layer
    keypoint_controls.viewer.layers.selection.select_only(machine_layer)

    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(300)

    assert dialog_calls["count"] == 0
    assert inputdialog.calls == 0
    assert "save_target" in machine_layer.metadata, machine_layer.metadata.keys()

    # Config scorer must win over sidecar scorer.
    expected_gt = labeled_folder / "CollectedData_John.h5"
    unexpected_gt = labeled_folder / "CollectedData_Alice.h5"
    assert expected_gt.exists(), f"Expected GT with config scorer to be created: {expected_gt}"
    assert not unexpected_gt.exists(), f"Sidecar scorer must be ignored when config.yaml is nearby: {unexpected_gt}"

    machine_post = pd.read_hdf(machine_path, key="df_with_missing")
    pd.testing.assert_frame_equal(machine_pre, machine_post)


@pytest.mark.usefixtures("qtbot")
def test_promotion_selected_external_config_wins_no_scorer_prompt(
    viewer,
    keypoint_controls,
    qtbot,
    tmp_path,
    monkeypatch,
    inputdialog,
    save_workflow_mod,
):
    """
    If no nearby config.yaml is found, but the user points the save flow to a
    valid external DLC config.yaml, promotion must use that config scorer and
    must not show the manual scorer prompt.

    Sidecar, if present, must be ignored in favor of the user-selected config.
    """
    labeled_folder = _make_labeled_folder_with_machine_only(tmp_path)
    machine_path = labeled_folder / "machinelabels-iter0.h5"
    machine_pre = pd.read_hdf(machine_path, key="df_with_missing")

    # External DLC project whose config scorer should be used.
    external_project, external_config_path, _external_dataset = _make_project_config_and_frames_no_gt(
        tmp_path / "extproj"
    )
    assert external_config_path.exists()

    # Create a conflicting sidecar scorer to prove selected config wins.
    sidecar = labeled_folder / ".napari-deeplabcut.json"
    sidecar.write_text('{"schema_version": 1, "default_scorer": "Alice"}', encoding="utf-8")

    from napari_deeplabcut.ui import dialogs as ui_dialogs

    dialog_calls = {"count": 0, "kwargs": None}

    def _choose_external_config(*args, **kwargs):
        dialog_calls["count"] += 1
        dialog_calls["kwargs"] = kwargs
        return ui_dialogs.ProjectConfigPromptResult(
            action=ui_dialogs.ProjectConfigPromptAction.ASSOCIATE,
            config_path=str(external_config_path),
            scorer="John",
        )

    monkeypatch.setattr(
        save_workflow_mod,
        "prompt_for_project_config_for_save",
        _choose_external_config,
    )

    # Manual scorer prompt must not be used when selected config already resolves scorer.
    inputdialog.forbid()

    viewer.open(str(labeled_folder), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len(viewer.layers) >= 2, timeout=10_000)
    qtbot.wait(200)

    pts_layers = [ly for ly in viewer.layers if isinstance(ly, Points)]
    machine_layer = next(p for p in pts_layers if p.name == "machinelabels-iter0")

    store = keypoint_controls.get_layer_store(machine_layer)
    assert store is not None
    _set_or_add_bodypart_xy(machine_layer, store, "bodypart1", x=91.0, y=82.0)

    viewer.layers.selection.active = machine_layer
    keypoint_controls.viewer.layers.selection.active = machine_layer
    keypoint_controls.viewer.layers.selection.select_only(machine_layer)

    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(300)

    assert dialog_calls["count"] == 1
    assert dialog_calls["kwargs"]["resolve_scorer"] is True
    assert inputdialog.calls == 0
    assert "save_target" in machine_layer.metadata, machine_layer.metadata.keys()

    expected_gt = labeled_folder / "CollectedData_John.h5"
    unexpected_gt = labeled_folder / "CollectedData_Alice.h5"
    assert expected_gt.exists(), f"Expected GT with user-selected config scorer to be created: {expected_gt}"
    assert not unexpected_gt.exists(), (
        f"Sidecar scorer must be ignored when a valid external config is selected: {unexpected_gt}"
    )

    machine_post = pd.read_hdf(machine_path, key="df_with_missing")
    pd.testing.assert_frame_equal(machine_pre, machine_post)


@pytest.mark.usefixtures("qtbot")
def test_direct_video_labeling_save_is_blocked_without_paths(
    viewer,
    keypoint_controls,
    qtbot,
    tmp_path,
    monkeypatch,
    overwrite_confirm,
):
    """
    Unsupported workflow guard:
    - user has a video layer open
    - user adds config.yaml / placeholder points layer
    - points layer has no extracted-frame paths
    - save must abort with a warning before overwrite preflight / writer save
    """
    overwrite_confirm.forbid()

    project, config_path, labeled_folder = _make_project_config_and_frames_no_gt(tmp_path)

    # 1) Open config first -> placeholder Points layer with valid DLC header
    viewer.open(str(config_path), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(isinstance(ly, Points) for ly in viewer.layers), timeout=5_000)
    qtbot.wait(200)

    points = next(ly for ly in viewer.layers if isinstance(ly, Points))
    store = keypoint_controls.get_layer_store(points)
    assert store is not None

    # Ensure the placeholder truly has no extracted-frame paths
    points.metadata = dict(points.metadata or {})
    points.metadata["paths"] = []
    # Keep a root/project hint if your normal workflow would have one
    points.metadata.setdefault("project", str(project))
    points.metadata.setdefault("root", str(labeled_folder))

    # Add one point so the layer looks "dirty" / save-worthy
    _set_or_add_bodypart_xy(points, store, "bodypart1", x=11.0, y=22.0)

    # 2) Add a synthetic video image layer to create the unsupported context
    viewer.add_image(
        np.zeros((3, 8, 8, 3), dtype=np.uint8),
        name="clip.mp4",
        metadata={"dlc": {"session_role": "video"}},
    )
    qtbot.wait(100)

    # Select the points layer for save
    viewer.layers.selection.active = points
    keypoint_controls.viewer.layers.selection.active = points
    keypoint_controls.viewer.layers.selection.select_only(points)

    warned = {"called": False}

    # Patch the save workflow module where the imported symbols are actually used
    save_mod = importlib.import_module(keypoint_controls._save_workflow.__class__.__module__)

    # If you added a dedicated warning helper, patch that directly (cleanest)
    if hasattr(keypoint_controls._save_workflow, "_warn_unsupported_direct_video_label_save"):
        monkeypatch.setattr(
            keypoint_controls._save_workflow,
            "_warn_unsupported_direct_video_label_save",
            lambda layer, metadata: warned.__setitem__("called", True),
        )
    else:
        # Fallback if you still use QMessageBox.warning directly in the workflow module
        monkeypatch.setattr(
            save_mod.QMessageBox,
            "warning",
            lambda *args, **kwargs: warned.__setitem__("called", True),
        )

    # Guard must abort BEFORE overwrite preflight
    monkeypatch.setattr(
        save_mod,
        "compute_overwrite_report_for_points_save",
        lambda *args, **kwargs: pytest.fail("Overwrite preflight must not run for unsupported direct-video save."),
    )

    # Optional extra safety: writer save must not be reached either

    def _unexpected_save(*args, **kwargs):
        pytest.fail("viewer.layers.save must not be called for unsupported direct-video save.")

    monkeypatch.setattr(viewer.layers, "save", _unexpected_save)

    # Call the workflow directly so we can assert on the outcome
    outcome = keypoint_controls._save_workflow.save_layers(selected=True)
    qtbot.wait(100)

    assert outcome.saved is False
    assert warned["called"] is True

    # No GT file should have been created in the dataset folder
    assert not (labeled_folder / "CollectedData_John.h5").exists()


@pytest.mark.usefixtures("qtbot")
def test_projectless_folder_save_refuses_unresolved_outside_paths(
    viewer,
    keypoint_controls,
    qtbot,
    tmp_path,
    monkeypatch,
    overwrite_confirm,
    save_workflow_mod,
):
    """
    Contract: when a project-less labeled folder is associated with an
    existing DLC project via config.yaml, all image paths must be safely
    rewritable to DLC project dataset row keys.

    In this project-associated save mode, DLC annotation H5 row keys must be:

        labeled-data/<dataset>/<image>

    Unrelated absolute paths must never be kept as-is or written into the
    destination CollectedData_*.h5. If any path cannot be safely rewritten,
    the save must be refused before confirmation/overwrite preflight.
    """
    overwrite_confirm.forbid()

    project, config_path, _project_dataset_folder = _make_project_config_and_frames_no_gt(tmp_path)

    external_folder = tmp_path / "session_external"
    external_folder.mkdir()

    inside_abs = external_folder / "img001.png"
    inside_abs.write_bytes(b"placeholder")
    dataset = external_folder.name

    outside_dir = tmp_path / "external-images"
    outside_dir.mkdir()
    outside_img = outside_dir / "img999.png"
    outside_img.write_bytes(b"placeholder")

    viewer.open(str(config_path), plugin="napari-deeplabcut")
    qtbot.waitUntil(
        lambda: any(isinstance(ly, Points) for ly in viewer.layers),
        timeout=5_000,
    )
    qtbot.wait(200)

    points = next(ly for ly in viewer.layers if isinstance(ly, Points))
    store = keypoint_controls.get_layer_store(points)
    assert store is not None

    points.metadata = dict(points.metadata or {})
    points.metadata["root"] = str(external_folder)
    points.metadata["paths"] = [
        str(inside_abs),
        str(outside_img),
    ]
    points.metadata.pop("project", None)

    _set_or_add_bodypart_xy(points, store, "bodypart1", x=22.0, y=11.0)

    from napari_deeplabcut.ui import dialogs as ui_dialogs

    monkeypatch.setattr(
        save_workflow_mod,
        "prompt_for_project_config_for_save",
        lambda *args, **kwargs: ui_dialogs.ProjectConfigPromptResult(
            action=ui_dialogs.ProjectConfigPromptAction.ASSOCIATE,
            config_path=str(config_path),
        ),
    )

    monkeypatch.setattr(
        save_workflow_mod,
        "maybe_confirm_dataset_path_rewrite",
        lambda *args, **kwargs: pytest.fail(
            "Dataset path rewrite confirmation must not be shown when unresolved paths exist."
        ),
    )

    monkeypatch.setattr(
        save_workflow_mod,
        "compute_overwrite_report_for_points_save",
        lambda *args, **kwargs: pytest.fail("Overwrite preflight must not run when unresolved outside paths exist."),
    )

    warned = {"called": False, "title": "", "text": ""}

    def _warn(parent, title, text, *args, **kwargs):
        warned["called"] = True
        warned["title"] = title
        warned["text"] = text
        return save_workflow_mod.QMessageBox.Ok

    monkeypatch.setattr(save_workflow_mod.QMessageBox, "warning", _warn)

    keypoint_controls.viewer.layers.selection.active = points
    keypoint_controls.viewer.layers.selection.select_only(points)

    outcome = keypoint_controls._save_workflow.save_layers(selected=True)
    qtbot.wait(200)

    assert outcome.saved is False
    assert warned["called"] is True
    assert "could not be safely rewritten" in warned["text"]
    assert outside_img.name in warned["text"]

    expected_dataset_dir = project / "labeled-data" / dataset
    assert not (expected_dataset_dir / "CollectedData_John.h5").exists()
    assert not (expected_dataset_dir / "CollectedData_John.csv").exists()

    assert not (external_folder / "CollectedData_John.h5").exists()
    assert not (external_folder / "CollectedData_John.csv").exists()


@pytest.mark.usefixtures("qtbot")
def test_promotion_save_opens_the_labels_file_where_deletions_persist(
    viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm, monkeypatch
):
    infos = []
    monkeypatch.setattr(
        "napari_deeplabcut.ui.ui_dialogs.save.QMessageBox.information",
        lambda parent, title, text, *args, **kwargs: infos.append(text),
    )

    project = tmp_path / "project"
    labeled = _write_frames(project / "labeled-data" / "test", ("img000.png", "img001.png"))
    _write_dlc_config(project, scorer="John")
    cols = pd.MultiIndex.from_product(
        [["machine"], ["bodypart1", "bodypart2"], ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    rows = pd.MultiIndex.from_tuples([("labeled-data", "test", name) for name in ("img000.png", "img001.png")])
    pd.DataFrame([[10.0, 20.0, 30.0, 40.0], [11.0, 21.0, 31.0, 41.0]], index=rows, columns=cols).to_hdf(
        labeled / "machinelabels-iter0.h5", key="df_with_missing", mode="w"
    )

    viewer.window.add_dock_widget(keypoint_controls, name="Keypoint controls", area="right")
    viewer.open(str(labeled), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: any(ly.name == "machinelabels-iter0" for ly in viewer.layers), timeout=10_000)
    qtbot.wait(200)
    machine = next(ly for ly in viewer.layers if ly.name == "machinelabels-iter0")

    def delete_frame_and_save(layer, frame):
        layer.selected_data = set(np.flatnonzero(np.asarray(layer.data)[:, 0] == frame).tolist())
        layer.remove_selected()
        viewer.layers.selection.active = layer
        keypoint_controls._save_layers_dialog(selected=True)
        qtbot.wait(200)

    delete_frame_and_save(machine, 0)

    gt_path = labeled / "CollectedData_John.h5"
    opened = [ly for ly in viewer.layers if isinstance(ly, Points) and ly.name == "CollectedData_John"]
    assert len(opened) == 1
    assert infos == [
        "Your edits were saved to CollectedData_John.h5 and opened as the CollectedData_John layer.\n\n"
        "Note that saving in the machine labels layer can only add or update labels. "
        "If you need to delete keypoints, please edit the CollectedData_John layer directly."
    ]

    delete_frame_and_save(opened[0], 1)

    post = pd.read_hdf(gt_path, key="df_with_missing")
    assert post.isna().all().all(), post

    delete_frame_and_save(machine, 1)

    assert [ly.name for ly in viewer.layers if isinstance(ly, Points)].count("CollectedData_John") == 1
    assert infos[-1].startswith(
        "Your edits were saved to CollectedData_John.h5, and the CollectedData_John layer was updated.\n\n"
    )


@pytest.mark.usefixtures("qtbot")
def test_promotion_save_updates_an_open_labels_layer(
    viewer, keypoint_controls, qtbot, tmp_path, overwrite_confirm, monkeypatch
):
    overwrite_confirm.capture()
    monkeypatch.setattr("napari_deeplabcut.ui.ui_dialogs.save.QMessageBox.information", lambda *args, **kwargs: None)

    images = ("img000.png", "img001.png")
    project = tmp_path / "project"
    labeled = _write_frames(project / "labeled-data" / "test", images)
    _write_dlc_config(project, scorer="John")
    rows = pd.MultiIndex.from_tuples([("labeled-data", "test", name) for name in images])

    def write(path, scorer, values):
        cols = pd.MultiIndex.from_product(
            [[scorer], ["bodypart1", "bodypart2"], ["x", "y"]], names=["scorer", "bodyparts", "coords"]
        )
        pd.DataFrame(values, index=rows, columns=cols).to_hdf(path, key="df_with_missing", mode="w")

    gt_path = labeled / "CollectedData_John.h5"
    write(gt_path, "John", [[10.0, 20.0, 30.0, 40.0], [np.nan] * 4])
    write(labeled / "machinelabels-iter0.h5", "machine", [[np.nan] * 4, [11.0, 21.0, 31.0, 41.0]])

    viewer.window.add_dock_widget(keypoint_controls, name="Keypoint controls", area="right")
    viewer.open(str(labeled), plugin="napari-deeplabcut")
    qtbot.waitUntil(lambda: len([ly for ly in viewer.layers if isinstance(ly, Points)]) >= 2, timeout=10_000)
    qtbot.wait(200)
    labels = next(ly for ly in viewer.layers if ly.name == "CollectedData_John")
    machine = next(ly for ly in viewer.layers if ly.name == "machinelabels-iter0")

    viewer.layers.selection.active = machine
    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(200)

    assert sorted(np.asarray(labels.data)[:, 0].astype(int).tolist()) == [0, 0, 1, 1]

    viewer.layers.selection.active = labels
    keypoint_controls._save_layers_dialog(selected=True)
    qtbot.wait(200)

    post = pd.read_hdf(gt_path, key="df_with_missing")
    assert post.notna().all().all(), post
    assert all(call.get("n_deletions", 0) == 0 for call in overwrite_confirm.calls)
