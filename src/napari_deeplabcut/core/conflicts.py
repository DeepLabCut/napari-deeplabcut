# src/napari_deeplabcut/core/conflicts.py
from __future__ import annotations

from pathlib import Path

import pandas as pd

from napari_deeplabcut.config.models import AnnotationKind, OverwriteConflictReport, PointsMetadata
from napari_deeplabcut.core import schemas as dlc_schemas
from napari_deeplabcut.core.dataframes import (
    build_overwrite_conflict_report,
    keypoint_conflicts,
    keypoint_deletions,
)
from napari_deeplabcut.core.errors import AmbiguousSaveError, MissingProvenanceError
from napari_deeplabcut.core.io import (
    DLC_CANONICAL_H5_KEY,
    existing_save_table,
    layer_save_table,
    save_descriptor,
    save_header,
)
from napari_deeplabcut.core.metadata import parse_points_metadata
from napari_deeplabcut.core.project_paths import infer_dlc_project_from_points_meta
from napari_deeplabcut.core.provenance import (
    resolve_output_path_from_metadata,
    should_nan_clear_existing_for_save,
)


def compute_overwrite_report_for_points_save(
    data,
    attributes: dict,
) -> OverwriteConflictReport | None:
    """
    Compute an overwrite-conflict report for a prospective points-layer save.

    This is a non-interactive preflight helper intended for UI/controller code
    to call *before* invoking the napari writer. It mirrors the writer's save
    routing logic closely enough to predict whether saving this points layer
    would merge into an existing GT file and overwrite existing keypoints.

    Parameters
    ----------
    data:
        Napari Points layer data, expected to be array-like of shape (N, 3)
        in [frame, y, x] order.
    attributes:
        Napari layer attributes dict for the points layer. This is the same
        payload shape passed to the npe2 writer.

    Returns
    -------
    OverwriteConflictReport | None
        - OverwriteConflictReport if the save target is an existing GT file and
          at least one keypoint overwrite conflict would occur.
        - None if:
            * there is no existing GT file to merge into,
            * the destination is not GT,
            * or no overwrite conflicts are detected.

    Raises
    ------
    ValueError
        If the layer attributes / points payload are invalid for save.
    MissingProvenanceError
        If saving a MACHINE source without a resolvable promotion target.
    AmbiguousSaveError
        If GT fallback resolution finds multiple CollectedData_*.h5 files.
    """
    # Local imports keep core.conflicts free of import cycles:
    # - core.dataframes imports ConflictEntry / OverwriteConflictReport
    # - core.io imports dataframe helpers and metadata parsing

    attrs = dlc_schemas.PointsLayerAttributesModel.model_validate(attributes or {})
    pts_meta: PointsMetadata = parse_points_metadata(attrs.metadata, drop_descriptor=False)

    out_path, target_scorer, source_kind = resolve_output_path_from_metadata(attributes)

    descriptor = save_descriptor(pts_meta, scorer=target_scorer)

    # Never write back to machine sources without an explicit promotion target
    if not out_path and source_kind == AnnotationKind.MACHINE:
        raise MissingProvenanceError("Cannot resolve provenance output path for MACHINE source.")

    # Same GT fallback logic as write_hdf(...)
    if not out_path:
        project_ctx = infer_dlc_project_from_points_meta(pts_meta, prefer_project_root=False)
        dataset_dir = project_ctx.dataset_folder

        if dataset_dir is not None:
            dataset_dir.mkdir(parents=True, exist_ok=True)
            root_path = dataset_dir
        else:
            root = pts_meta.root
            if not root:
                raise MissingProvenanceError("GT fallback requires root (and dataset folder could not be inferred).")
            root_path = Path(root)

        candidates = sorted(root_path.glob("CollectedData_*.h5"))
        if len(candidates) > 1:
            raise AmbiguousSaveError(
                f"Multiple CollectedData_*.h5 files found in {root_path}."
                " Cannot determine where to save."
                " Please specify a save_target with explicit path and scorer.",
                candidates=[str(c) for c in candidates],
            )
        elif len(candidates) == 1:
            out = candidates[0]
        else:
            out = root_path / f"CollectedData_{descriptor.scorer}.h5"
    else:
        out = Path(out_path)

    # Only GT merge-on-save can produce overwrite conflicts
    has_save_target = pts_meta.save_target is not None
    destination_kind = (
        AnnotationKind.GT
        if has_save_target
        else ((pts_meta.io.kind if pts_meta.io is not None else None) or AnnotationKind.GT)
    )

    if destination_kind != AnnotationKind.GT:
        return None

    # No existing file -> no merge -> no overwrite conflict
    if not out.exists():
        return None

    df_new = layer_save_table(
        data, pts_meta, attrs.properties, descriptor=descriptor, header=save_header(out, pts_meta, descriptor)
    )
    df_old = existing_save_table(out, columns=df_new.columns)

    key_conflict = keypoint_conflicts(df_old, df_new)

    nan_clears_existing = should_nan_clear_existing_for_save(source_kind=source_kind, destination_kind=destination_kind)
    deletion_conflict = keypoint_deletions(df_old, df_new) if nan_clears_existing else None

    report = build_overwrite_conflict_report(
        key_conflict,
        deletion_conflict=deletion_conflict,
        layer_name=attributes.get("name"),
        destination_path=str(out),
    )

    return report if report.has_conflicts else None


def compute_overwrite_report_for_extracted_labels_row(
    destination_path: str | Path,
    df_new: pd.DataFrame,
    *,
    layer_name: str | None = None,
) -> OverwriteConflictReport | None:
    """
    Compute an overwrite-conflict report for a single extracted-frame labels row
    being merged into an existing machinelabels-iter0.h5 file.

    Parameters
    ----------
    destination_path:
        Existing or prospective machinelabels file.
    df_new:
        A one-row DLC-style dataframe for the extracted frame, indexed by the
        canonical image path tuple.
    layer_name:
        Optional display name for the source layer in the dialog.

    Returns
    -------
    OverwriteConflictReport | None
        Report if overwrites would occur, otherwise None.
    """

    out = Path(destination_path)
    if not out.exists():
        return None

    try:
        df_old = pd.read_hdf(out, key=DLC_CANONICAL_H5_KEY)
    except (KeyError, ValueError):
        df_old = pd.read_hdf(out)

    key_conflict = keypoint_conflicts(df_old, df_new)

    report = build_overwrite_conflict_report(
        key_conflict,
        layer_name=layer_name or "Extracted frame labels",
        destination_path=str(out),
    )

    return report if report.has_conflicts else None
