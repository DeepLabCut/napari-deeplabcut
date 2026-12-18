"""
Core IO utilities.

Includes:
- Config file reading/writing
- HDF reading with provenance attachment
- Lazy image reading with Dask support
- Video reading with OpenCV and dask-backed block loader
- Superkeypoints diagram and JSON loading

NOTE: write_hdf could use some refactoring to split responsibilities more cleanly
A potentially interesting direction could be to move toward a more schema-centric
architecture, where objects own and guarantee their own validity, and writing
is just a translation of already-valid objects to disk. This would also make
validation more consistent across reads and writes.
Config I/O is an especially good candidate for this, the logic is a bit spread right now
(here, config_sync.py, and the sidecar JSON)

Also consider breaking this down into video/csv/config modules.
"""
# src/napari_deeplabcut/core/io.py

from __future__ import annotations

import fnmatch
import json
import logging
import os
from collections.abc import Callable
from glob import has_magic
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import cv2
import dask.array as da
import numpy as np
import pandas as pd
import yaml
from dask import delayed
from dask_image.imread import imread
from dlccore.io.labeled_data import LabeledData, LabeledDataDescriptor, WideHeader
from napari.types import LayerData
from natsort import natsorted

from napari_deeplabcut.config.models import AnnotationKind, PointsMetadata
from napari_deeplabcut.config.settings import (
    DEFAULT_SINGLE_ANIMAL_CMAP,
    VIDEO_READER_CHUNK_TARGET_MB,
    VIDEO_READER_MIN_CHUNK_SIZE,
)
from napari_deeplabcut.config.supported_files import SUPPORTED_IMAGES, SUPPORTED_VIDEOS
from napari_deeplabcut.core import schemas as dlc_schemas
from napari_deeplabcut.core.dataframes import merge_save_df
from napari_deeplabcut.core.errors import AmbiguousSaveError, MissingProvenanceError
from napari_deeplabcut.core.layer_keypoints import descriptor_from_config, layer_id
from napari_deeplabcut.core.layer_labels import (
    frame_path,
    human_labels_descriptor,
    layer_arrays,
    layer_labels,
    path_text,
    stand_in_frame,
    stood_in_row,
    without_likelihood,
)
from napari_deeplabcut.core.layers import populate_keypoint_layer_properties
from napari_deeplabcut.core.metadata import attach_source_and_io_to_layer_kwargs, parse_points_metadata
from napari_deeplabcut.core.project_paths import (
    canonicalize_path,
    find_nearest_config,
    infer_dlc_project_from_points_meta,
    resolve_dataset_folder,
)
from napari_deeplabcut.core.provenance import resolve_output_path_from_metadata, should_nan_clear_existing_for_save
from napari_deeplabcut.utils.debug import log_timing

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Supported formats (shared by image/video readers)
# -----------------------------------------------------------------------------
_SUPPORTED_SUFFIXES = {ext.lower() for ext in SUPPORTED_IMAGES}
DLC_CANONICAL_H5_KEY = "df_with_missing"  # TODO use this key instead of str literal in all places

# "keypoints" is a legacy key written by this package, not an arbitrary fallback.
# `_writer.py` used `key="keypoints"` from 30f37ca (2022-05-12) through a686875
# (2026-04-27), when the canonical key was adopted. DeepLabCut uses "df_with_missing".
#
# Projects labelled during that period may legitimately hold either key.
# Keep this to preserve compatibility with labelling data produced by earlier versions.
FALLBACK_H5_KEYS = ["keypoints"]

# -----------------------------------------------------------------------------
#  Debug consts
# -----------------------------------------------------------------------------
LOG_VIDEO_READER_TIMING = False

# =============================================================================
# CONFIG (YAML)
# =============================================================================


def load_config(config_path: str):
    # NOTE: intentionally minimal; callers own error handling
    try:
        with open(config_path) as file:
            return yaml.safe_load(file)
    except yaml.YAMLError as e:
        logger.warning(f"Invalid YAML in config file {config_path}: {e}")
        raise e


# Read config file and create keypoint layer metadata
def read_config(configname: str) -> list[LayerData]:
    config = load_config(configname)
    layer_props = populate_keypoint_layer_properties(
        descriptor_from_config(config),
        size=config["dotsize"],
        pcutoff=config["pcutoff"],
        colormap=config["colormap"],
        likelihood=np.array([1]),
    )
    layer_props["name"] = f"CollectedData_{config['scorer']}"
    layer_props["ndim"] = 3
    layer_props["property_choices"] = layer_props.pop("properties")
    layer_props["metadata"]["project"] = str(Path(configname).parent)
    layer_props["metadata"]["wide_header"] = _config_header(config)
    layer_props["metadata"]["config_colormap"] = str(config.get("colormap", DEFAULT_SINGLE_ANIMAL_CMAP))

    conversion_tables = config.get("SuperAnimalConversionTables")
    if conversion_tables is not None:
        super_animal, table = conversion_tables.popitem()
        layer_props["metadata"]["tables"] = {super_animal: table}
    return [(None, layer_props, "points")]


def write_config(config_path: str | Path, params: dict[str, Any]) -> None:
    """Write DeepLabCut config.yaml parameters."""
    with open(str(config_path), "w", encoding="utf-8") as f:
        yaml.safe_dump(params, f)


# =============================================================================
# KEYPOINTS / ANNOTATIONS (HDF5)
# =============================================================================
# NOTE: This reader returns a napari Points layer (data + metadata + "points")
# and attaches provenance via attach_source_and_io_to_layer_kwargs.


def _read_hdf_any_key(file: Path) -> pd.DataFrame:
    """Read an HDF file without knowing the key in advance. Try common DLC keys."""
    file = str(file)
    try:
        return pd.read_hdf(file, key=DLC_CANONICAL_H5_KEY)
    except (KeyError, ValueError):
        logger.warning(f"Key '{DLC_CANONICAL_H5_KEY}' not found in {file}. Trying fallback keys.")
    for k in FALLBACK_H5_KEYS:
        try:
            return pd.read_hdf(file, key=k)
        except (KeyError, ValueError):
            logger.warning(f"Key '{k}' not found in {file}.")
    logger.warning(
        f"None of the expected keys {FALLBACK_H5_KEYS + [DLC_CANONICAL_H5_KEY]} were found in {file}. "
        "Falling back to default read_hdf which may raise its own error if no valid key is found."
    )
    return pd.read_hdf(file)  # Let pandas guess instead


# How a table's rows stand in dlccore when they are not frame paths: frame numbers, or names (``stand_in_frame``).
# Temporary: delete with the strict xfails test_dlccore_models_frame_number_rows and
# test_dlccore_models_image_name_rows.
RowStandIn = Literal["numbers", "names"]


def _points_layer(labels: LabeledData, *, colormap: str, rows: RowStandIn | None) -> tuple[np.ndarray, dict]:
    """Points ``[frame, y, x]`` of the labeled keypoints, and the layer's properties.

    With ``rows``, the frames stand in for rows (``_labels_of_table``): names become the layer's paths; frame numbers
    become the points' frames, and the layer has no paths.
    """
    arrays = labels.to_arrays()
    keypoints = arrays.descriptor.keypoints()
    frame, k = np.nonzero(arrays.labeled)
    yx = arrays.xy[frame, k, ::-1]
    if rows is None:
        paths = [path_text(path) for path in arrays.frames]
    elif rows == "names":
        paths = [stood_in_row(path) for path in arrays.frames]
    else:
        paths = []
    layer_props = populate_keypoint_layer_properties(
        arrays.descriptor,
        labels=[keypoints[i].bodypart for i in k],
        ids=[layer_id(keypoints[i], arrays.descriptor) for i in k],
        likelihood=None if arrays.likelihood is None else arrays.likelihood[frame, k],
        paths=paths,
        colormap=colormap,
    )
    if rows == "numbers":
        frame = np.array([int(stood_in_row(arrays.frames[f])) for f in frame], dtype=int)
    return np.column_stack([frame, yx]).astype(float), layer_props


def _labels_of_table(table: pd.DataFrame) -> tuple[LabeledData, RowStandIn | None]:
    """The labels a wide table holds, and how its rows stand in if they are not frame paths.

    Rows dlccore does not model yet stand in as frames: integers as ``"numbers"``, anything else as ``"names"``, a row
    of several parts joined by ``/``.

    Raises:
        ValueError: dlccore's reason, if dlccore has no labels model for the table even with its rows standing in.
    """
    try:
        return LabeledData.from_wide_df(table), None
    except ValueError as model_error:
        rows: RowStandIn
        if pd.api.types.is_integer_dtype(table.index.dtype):
            rows, texts = "numbers", [str(int(n)) for n in table.index]
        else:
            rows = "names"
            texts = ["/".join(map(str, r)) if isinstance(r, tuple) else str(r) for r in table.index]
        stood = table.copy()
        stood.index = pd.MultiIndex.from_tuples([stand_in_frame(text) for text in texts])
        try:
            return LabeledData.from_wide_df(stood), rows
        except ValueError:
            raise model_error from None


def stored_header(table: pd.DataFrame) -> WideHeader:
    """The header a DeepLabCut wide table is stored with: four levels when it names individuals."""
    return WideHeader.FOUR_LEVELS if "individuals" in table.columns.names else WideHeader.THREE_LEVELS


# TEMPORARY, like PointsMetadata.wide_header: the header shape is chosen here only until single-animal labels are
# always written with four levels (decision 16). Labels with one individual and no unique bodyparts fit both shapes,
# so the shape comes from where the labels came from, never from the labels themselves.


def _config_header(config: dict | None) -> WideHeader | None:
    """The header shape a config's project kind gives, or None without one."""
    if not isinstance(config, dict) or "multianimalproject" not in config:
        return None
    return WideHeader.FOUR_LEVELS if config["multianimalproject"] else WideHeader.THREE_LEVELS


def layer_header(
    metadata: PointsMetadata, descriptor: LabeledDataDescriptor, *, near: Path | None = None
) -> WideHeader:
    """The header shape of the layer's labels.

    In order: the shape the layer recorded (``PointsMetadata.wide_header``: its file's, or its config's project kind);
    the project kind of the config nearest ``near`` or the layer's root; four levels when three cannot hold the labels
    (several individuals, or unique bodyparts); otherwise three, as a new file without a config (decision 15).
    """
    if metadata.wide_header is not None:
        return WideHeader(metadata.wide_header)
    start = near if near is not None else metadata.root
    if start is not None:
        try:
            header = _config_header(load_config(find_nearest_config(start, max_levels=3)))
        except Exception:
            header = None
        if header is not None:
            return header
    if descriptor.n_individuals > 1 or descriptor.unique_bodyparts:
        return WideHeader.FOUR_LEVELS
    return WideHeader.THREE_LEVELS


def save_header(out: Path, metadata: PointsMetadata, descriptor: LabeledDataDescriptor) -> WideHeader:
    """The header a save writes to ``out``: an existing file keeps its own, otherwise the layer's (``layer_header``)."""
    if out.exists():
        try:
            return stored_header(_read_hdf_any_key(out))
        except Exception:
            logger.debug("Could not read the header of %s; using the layer's.", out, exc_info=True)
    return layer_header(metadata, descriptor, near=out)


def _table_of_labels(labels: LabeledData, *, rows: RowStandIn | None, header: WideHeader) -> pd.DataFrame:
    """The labels as a wide table with ``header``, and the rows their frames stand in for."""
    table = labels.to_wide_df(header=header)
    if rows == "numbers":
        table.index = pd.Index([int(stood_in_row(frame)) for frame in labels.frames])
    elif rows == "names":
        table.index = pd.MultiIndex.from_tuples([frame_path(stood_in_row(frame)) for frame in labels.frames])
    return table


def _layer_labels(
    data, properties: dict, *, descriptor: LabeledDataDescriptor, paths: list[str]
) -> tuple[LabeledData, RowStandIn | None]:
    """The layer's points as labels, and how its rows stand in (``_labels_of_table``).

    Paths dlccore takes as frames give a frame each. Other paths stand in as names; a layer without paths has a frame
    per frame number with a point.
    """
    if not paths:
        points = np.asarray(data, dtype=float).reshape(-1, 3)
        numbers = np.unique(points[np.isfinite(points).all(axis=1), 0].astype(int))
        positioned = points.copy()
        positioned[:, 0] = np.searchsorted(numbers, points[:, 0].astype(int))
        arrays = layer_arrays(
            positioned, properties, descriptor=descriptor, frames=[stand_in_frame(n) for n in numbers]
        )
        return LabeledData.from_arrays(arrays), "numbers"
    try:
        return layer_labels(data, properties, descriptor=descriptor, paths=paths), None
    except ValueError as model_error:
        try:
            frames = [stand_in_frame(path) for path in paths]
            return LabeledData.from_arrays(
                layer_arrays(data, properties, descriptor=descriptor, frames=frames)
            ), "names"
        except ValueError:
            raise model_error from None


def read_hdf(filename: str) -> list[LayerData]:
    layers = []
    for file in Path(filename).parent.glob(Path(filename).name):
        layers.extend(read_hdf_single(file))
    return layers


def read_hdf_single(file: Path, *, kind: AnnotationKind | None = None) -> list[LayerData]:
    """Read a single H5 file and attach provenance with optional explicit kind.
    Dataset may be under keypoints/ or df_with_missing/ for compatibility with various DLC versions.
    We use _read_hdf_any_key with df_with_missing and other legacy keys,
    and then without specifying a key to allow pandas to auto-detect the correct one.
    See _read_hdf_any_key for details.

    - Produces one Points layer per H5 file
    - Points.data contains only finite coordinates
    - Unlabeled keypoints are omitted from Points.data
    - Empty Points layers are valid
    """
    table = _read_hdf_any_key(file)
    logger.debug("READ_HDF file=%s", file)

    # Colormap selection falls back to config when possible.
    try:
        cfg = load_config(find_nearest_config(file, max_levels=3))
        config_colormap = str(cfg.get("colormap", DEFAULT_SINGLE_ANIMAL_CMAP))
    except Exception as e:
        logger.warning("Could not load config for %s; falling back to default colormap. Error: %s", file, e)
        config_colormap = DEFAULT_SINGLE_ANIMAL_CMAP

    labels, rows = _labels_of_table(table)
    data, layer_props = _points_layer(labels, colormap=config_colormap, rows=rows)
    layer_props["name"] = file.stem
    layer_props["metadata"]["root"] = str(file.parent)
    layer_props["metadata"]["dataset_folder"] = resolve_dataset_folder(file.parent)
    layer_props["metadata"]["name"] = layer_props["name"]
    layer_props["metadata"]["config_colormap"] = config_colormap
    layer_props["metadata"]["wide_header"] = stored_header(table)  # temporary: see PointsMetadata.wide_header

    # Attach provenance. If explicit kind provided, we store it directly.
    if kind is not None:
        meta = layer_props.setdefault("metadata", {})
        # Keep legacy source fields too
        attach_source_and_io_to_layer_kwargs(layer_props, file)
        # Override kind in io with explicit kind arg
        if isinstance(meta.get("io"), dict):
            meta["io"]["kind"] = kind  # stored as actual enum, not value
    else:
        attach_source_and_io_to_layer_kwargs(layer_props, file)

    return [(data, layer_props, "points")]


def form_df(
    points_data,
    layer_metadata: dict,
    layer_properties: dict,
) -> pd.DataFrame:
    """The layer's points as DeepLabCut's wide table, built by dlccore: a row per layer frame, every keypoint.

    Arguments
    ---------
    points_data:
        array-like of shape (N, 3) in napari-style [frame, y, x]
    layer_metadata:
        must hold the layer's ``descriptor``; ``paths`` name its frames
    layer_properties:
        ``label`` and ``id`` of each point, and ``likelihood`` when the descriptor stores one

    Rows dlccore does not model yet keep their form, as for reading (``_labels_of_table``): a layer without paths
    (video frames) gets a row per frame number that has a point.

    Raises
    ------
        If the metadata holds no descriptor, or the properties do not name each point (``layer_arrays``).
        If the metadata holds no descriptor, or a point names no keypoint of it.
    """
    pts_meta = parse_points_metadata(layer_metadata or {}, drop_descriptor=False)
    if pts_meta.descriptor is None:
        raise ValueError("Layer metadata must include the layer's descriptor to form its table.")
    labels, rows = _layer_labels(
        points_data, layer_properties or {}, descriptor=pts_meta.descriptor, paths=pts_meta.paths or []
    )
    return _table_of_labels(labels, rows=rows, header=layer_header(pts_meta, labels.descriptor))


def save_descriptor(metadata: PointsMetadata, *, scorer: str | None) -> LabeledDataDescriptor:
    """The descriptor a save writes: the layer's keypoints as human labels, by ``scorer`` if given.

    Raises
    ------
    ValueError
        If the layer has no descriptor.
    """
    if metadata.descriptor is None:
        raise ValueError("Layer metadata must include the layer's descriptor to write keypoints.")
    return human_labels_descriptor(metadata.descriptor, scorer=scorer)


def layer_save_labels(
    data, metadata: PointsMetadata, properties: dict, *, descriptor: LabeledDataDescriptor
) -> tuple[LabeledData, RowStandIn | None]:
    """The labels a save writes for the layer, and how their rows stand in; see ``layer_save_table``.

    Raises
    ------
    ValueError
        If the properties do not name each point (``layer_arrays``).
    """
    return _layer_labels(data, properties, descriptor=descriptor, paths=metadata.paths or [])


def layer_save_table(
    data,
    metadata: PointsMetadata,
    properties: dict,
    *,
    descriptor: LabeledDataDescriptor,
    header: WideHeader | None = None,
):
    """The table a save writes for the layer: a row per layer frame, a column value per keypoint of ``descriptor``.

    A deleted point is NaN within the save's scope. Rows keep their form as in ``form_df``. The header is ``header``,
    or by default the layer's (``layer_header``); a save passes ``save_header``'s.

    Raises
    ------
    ValueError
        If the properties do not name each point (``layer_arrays``), or the labels do not fit ``header``.
    """
    labels, rows = layer_save_labels(data, metadata, properties, descriptor=descriptor)
    return _table_of_labels(labels, rows=rows, header=header or layer_header(metadata, descriptor))


def existing_save_table(path: Path, *, columns: pd.MultiIndex) -> pd.DataFrame:
    """The labels in ``path`` as the table a save merges into: coordinates only, on the layer's ``columns``.

    Raises
    ------
    ValueError
        If dlccore has no labels model for the file, or the file and ``columns`` disagree on naming individuals.
    """
    table = _read_hdf_any_key(path)
    labels, rows = _labels_of_table(table)
    existing = _table_of_labels(without_likelihood(labels), rows=rows, header=stored_header(table))
    if existing.columns.nlevels != columns.nlevels:
        raise ValueError(
            f"{path} and the layer disagree on naming individuals; a single-animal and a multi-animal table "
            "cannot be merged."
        )
    return existing.reindex(columns=columns)


def _atomic_to_hdf(df: pd.DataFrame, out_path: Path, key: str = DLC_CANONICAL_H5_KEY) -> None:
    """Best-effort atomic write: write to temp and replace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp = out_path.parent / f".{out_path.stem}.tmp{out_path.suffix}"

    try:
        df.to_hdf(tmp, key=key, mode="w")
        tmp.replace(out_path)
    except Exception:
        logger.exception("Failed atomic HDF write tmp=%s out=%s", tmp, out_path)
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            logger.debug("Failed to remove temporary HDF file %s", tmp, exc_info=True)
        raise


def write_hdf(path: str, data, attributes: dict) -> list[str]:
    """
    NPE2 single-layer writer.

    Signature required by napari (manifest-based writers):
        def writer(path: str, data: Any, attributes: dict) -> List[str]
    Writers must return a list of successfully-written paths.

    Contract:
    - Empty Points layers may be written only if promoted
    - Finite Points must always produce finite stored coordinates

    This function writes DLC keypoints to .h5 (and companion .csv).
    """
    attrs = dlc_schemas.PointsLayerAttributesModel.model_validate(attributes or {})
    pts_meta: PointsMetadata = parse_points_metadata(attrs.metadata, drop_descriptor=False)

    # provenance/save_target is always the source of truth for where to write
    out_path, target_scorer, source_kind = resolve_output_path_from_metadata(attributes)

    descriptor = save_descriptor(pts_meta, scorer=target_scorer)
    new_labels, new_rows = layer_save_labels(data, pts_meta, attrs.properties, descriptor=descriptor)

    # Never write back to machine sources without an explicit promotion target
    if not out_path and source_kind == AnnotationKind.MACHINE:
        raise MissingProvenanceError("Cannot resolve provenance output path for MACHINE source.")

    # If provenance returned nothing, default to requested path
    if not out_path:
        # Strict only for MACHINE
        if source_kind == AnnotationKind.MACHINE:
            raise MissingProvenanceError("Cannot resolve provenance output path for MACHINE source.")

        # Prefer dataset folder if inferable (DLC convention)
        project_ctx = infer_dlc_project_from_points_meta(pts_meta, prefer_project_root=False)
        dataset_dir = None
        if project_ctx is not None and project_ctx.dataset_folder is not None:
            dataset_dir = project_ctx.dataset_folder

        # If dataset_dir exists or can be created, use it; else fall back to pts_meta.root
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

    header = save_header(out, pts_meta, descriptor)
    df_new = _table_of_labels(new_labels, rows=new_rows, header=header)

    # Determine destination kind (promotion writes to GT target)
    has_save_target = pts_meta.save_target is not None
    destination_kind = (
        AnnotationKind.GT
        if has_save_target
        else ((pts_meta.io.kind if pts_meta.io is not None else None) or AnnotationKind.GT)
    )

    # Merge-on-save for GT
    if destination_kind == AnnotationKind.GT and out.exists():
        df_old = existing_save_table(out, columns=df_new.columns)
        nan_clears_existing = should_nan_clear_existing_for_save(
            source_kind=source_kind,
            destination_kind=destination_kind,
        )
        logger.debug(
            "Merging save dataframe source_kind=%s destination_kind=%s nan_clears_existing=%s old_rows=%d new_rows=%d",
            source_kind,
            destination_kind,
            nan_clears_existing,
            len(df_old.index),
            len(df_new.index),
        )
        df_out = merge_save_df(df_old, df_new, nan_clears_existing=nan_clears_existing)
    else:
        df_out = df_new

    # dlccore checks the merged table and lays it out: rows sorted, columns in the descriptor's order.
    labels, rows = _labels_of_table(df_out.sort_index().reindex(columns=df_new.columns))
    df_out = _table_of_labels(labels, rows=rows, header=header)

    # Write .h5 and .csv
    try:
        logger.debug("Writing HDF to %s", out)
        _atomic_to_hdf(df_out, out, key=DLC_CANONICAL_H5_KEY)

        csv_path = out.with_suffix(".csv")
        logger.debug("Writing CSV to %s", csv_path)
        df_out.to_csv(csv_path)

        written = [str(out), str(csv_path)]
        logger.debug("write_hdf returning %r exists=%r", written, [(p, Path(p).exists()) for p in written])
        return written

    except Exception:
        logger.exception("write_hdf failed during final disk write")
        raise


# =============================================================================
# SUPERKEYPOINTS (assets: diagram + JSON)
# =============================================================================
# NOTE: These are used to support DLCHeaderModel superkeypoints workflows.


def load_superkeypoints_json_from_path(json_path: str | Path):
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Superkeypoints JSON file not found at {json_path}.")
    with open(path) as f:
        payload = json.load(f)
        if payload:
            return payload
        else:
            raise ValueError(f"Superkeypoints JSON file at {json_path} is empty or invalid.")


def load_superkeypoints_diagram_from_path(image_path: str | Path):
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Superkeypoints diagram not found at {image_path}.")
    try:
        return imread(path).squeeze()
    except Exception as e:
        raise RuntimeError(f"Superkeypoints diagram could not be loaded from {image_path}.") from e


def load_superkeypoints_diagram(super_animal: str):
    path = resources.files("napari_deeplabcut") / "assets" / f"{super_animal}.jpg"
    return load_superkeypoints_diagram_from_path(path)


def load_superkeypoints(super_animal: str):
    path = resources.files("napari_deeplabcut") / "assets" / f"{super_animal}.json"
    return load_superkeypoints_json_from_path(path)


# =============================================================================
# IMAGES (lazy stack with Dask)
# =============================================================================
# NOTE: Image reading uses OpenCV for normalization and Dask for laziness.


# Helper functions for lazy image reading and normalization
# NOTE : forced keyword-only arguments for clarity
def _read_and_normalize(*, filepath: Path, normalize_func: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    arr = cv2.imread(str(filepath), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise OSError(f"Could not read image: {filepath}")
    return normalize_func(arr)


def _normalize_to_rgb(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


# FIXME remove later
# def _expand_image_paths(path: str | Path | list[str | Path] | tuple[str | Path, ...]) -> list[Path]:
#     # Normalize input to list[Path]
#     raw_paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]

#     expanded: list[Path] = []
#     for p in tqdm(raw_paths, desc="Expanding image paths", leave=False, unit="files"):
#         if p.is_dir() and p.suffix.lower() != ".zarr":
#             file_matches: list[Path] = []
#             for ext in SUPPORTED_IMAGES:
#                 file_matches.extend(p.glob(f"*{ext}"))
#             expanded.extend(x for x in natsorted(file_matches, key=str) if x.is_file())
#         else:
#             matches = list(p.parent.glob(p.name))
#             expanded.extend(matches or [p])

#     return [p for p in expanded if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGES]


def _expand_image_paths(path: str | Path | list[str | Path] | tuple[str | Path, ...]) -> list[Path]:
    raw_paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]
    expanded: list[Path] = []

    for p in raw_paths:
        if p.is_dir() and p.suffix.lower() != ".zarr":
            try:
                with os.scandir(p) as it:
                    files = [
                        Path(entry.path)
                        for entry in it
                        if entry.is_file() and Path(entry.name).suffix.lower() in _SUPPORTED_SUFFIXES
                    ]
            except OSError:
                continue

            files.sort(key=lambda q: q.name)
            expanded.extend(files)
            continue

        if not has_magic(p.name):
            if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES:
                expanded.append(p)
            continue

        parent = p.parent if str(p.parent) else Path(".")
        pattern = p.name
        try:
            with os.scandir(parent) as it:
                matches = [
                    Path(entry.path)
                    for entry in it
                    if entry.is_file()
                    and fnmatch.fnmatchcase(entry.name, pattern)
                    and Path(entry.name).suffix.lower() in _SUPPORTED_SUFFIXES
                ]
        except OSError:
            continue

        matches.sort(key=lambda q: q.name)
        expanded.extend(matches)

    return expanded


# Lazy image reader that supports directories and lists of files
def _lazy_imread(
    filenames: str | Path | list[str | Path],
    use_dask: bool | None = None,
    stack: bool = True,
) -> np.ndarray | da.Array | list[np.ndarray | da.Array]:
    """Lazily reads one or more images with optional Dask support.

    Resolves file paths using `_expand_image_paths`, ensuring consistent
    handling of directories, glob patterns, and lists/tuples of paths.
    Images are normalized to RGB and may be wrapped in Dask delayed
    objects for lazy loading.

    Behavior:
        * If a single image is resolved:
            - The image is read eagerly and returned as a NumPy array.
        * If multiple images are resolved:
            - The first image is read eagerly to determine shape and dtype.
            - Subsequent images are loaded lazily via Dask unless
              `use_dask=False`.
            - Stacking behavior is controlled by `stack`.

    Args:
        filenames (str | Path | list[str | Path]):
            File path(s), directory, or glob pattern(s) to load.
        use_dask (bool | None, optional):
            Whether to load images lazily using Dask.
            Defaults to `True` when multiple files are found, otherwise
            `False`.
        stack (bool, optional):
            If True, stack images along axis 0 into a single array.
            If False, return a list of arrays or delayed arrays.
            Defaults to True.

    Returns:
        np.ndarray | da.Array | list[np.ndarray | da.Array]:
            Loaded image data. The return type depends on the number of
            images found, the `use_dask` flag, and the `stack` option.

    Raises:
        ValueError: If no supported images are found.
    """
    expanded = _expand_image_paths(filenames)

    if not expanded:
        raise ValueError(f"No supported images were found for input: {filenames}")

    if use_dask is None:
        use_dask = len(expanded) > 1

    images = []
    first_shape = None
    first_dtype = None

    def make_delayed_array(fp: Path, first_shape: tuple[int, ...], first_dtype: np.dtype) -> da.Array:
        """Create a dask array for a single file."""
        return da.from_delayed(
            delayed(_read_and_normalize)(filepath=fp, normalize_func=_normalize_to_rgb),
            shape=first_shape,
            dtype=first_dtype,
        )

    for fp in expanded:
        if first_shape is None:
            arr0 = _read_and_normalize(filepath=fp, normalize_func=_normalize_to_rgb)
            first_shape = arr0.shape
            first_dtype = arr0.dtype

            if use_dask:
                images.append(make_delayed_array(fp, first_shape, first_dtype))
            else:
                images.append(arr0)
            continue

        if use_dask:
            images.append(make_delayed_array(fp, first_shape, first_dtype))
        else:
            images.append(_read_and_normalize(filepath=fp, normalize_func=_normalize_to_rgb))

    if len(images) == 1:
        return images[0]

    try:
        return da.stack(images) if use_dask and stack else (np.stack(images) if stack else images)
    except ValueError as e:
        raise ValueError(
            "Cannot stack images with different shapes using NumPy. "
            "Ensure all images have the same shape or set stack=False."
        ) from e


def _build_image_layer_kwargs(
    *,
    filepaths: list[Path],
    dlc_meta: dict | None = None,
    name: str = "images",
) -> dict[str, Any]:
    metadata = {
        "paths": [canonicalize_path(fp, 3) for fp in filepaths],
        "root": str(filepaths[0].parent),
        "dataset_folder": resolve_dataset_folder(filepaths[0].parent),
    }
    if dlc_meta is not None:
        metadata["dlc"] = dlc_meta

    return {
        "name": name,
        "metadata": metadata,
    }


# Read images from a list of files or a glob/string path
def read_images(
    path: str | Path | list[str | Path],
    *,
    dlc_meta: dict | None = None,
) -> list[LayerData]:
    filepaths = _expand_image_paths(path)
    if not filepaths:
        raise OSError(f"No supported images were found in {path}")

    filepaths = natsorted(filepaths, key=str)
    kwargs = _build_image_layer_kwargs(filepaths=filepaths, dlc_meta=dlc_meta, name="images")

    if len(filepaths) > 1:
        data = _lazy_imread(filepaths, use_dask=True, stack=True)
    else:
        data = imread(str(filepaths[0]))

    return [(data, kwargs, "image")]


# =============================================================================
# VIDEO (OpenCV)
# =============================================================================


def is_video(filename: str) -> bool:
    return any(filename.lower().endswith(ext) for ext in SUPPORTED_VIDEOS)


# Video reader using OpenCV
class Video:
    """
    Better reader for viewer-like access:
    - preserves decoder state
    - small forward jumps decode forward instead of seeking
    """

    def __init__(self, video_path):
        if not Path(video_path).is_file():
            raise ValueError(f'Video path "{video_path}" does not point to a file.')

        self.path = str(video_path)
        self.stream = cv2.VideoCapture(self.path)
        if not self.stream.isOpened():
            raise OSError("Video could not be opened.")

        self._n_frames = int(self.stream.get(cv2.CAP_PROP_FRAME_COUNT))
        self._width = int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._pos = 0  # next frame to read

    def __len__(self):
        return self._n_frames

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    def seek(self, ind: int):
        with log_timing(logger, f"Seeking video to frame {ind}", enable=LOG_VIDEO_READER_TIMING, threshold_ms=1):
            ind = max(0, min(ind, len(self) - 1))
            if ind != self._pos:
                ok = self.stream.set(cv2.CAP_PROP_POS_FRAMES, ind)
                if not ok:
                    raise OSError(f"Failed to seek to frame {ind}")
                self._pos = ind

    def read_next(self):
        ok, frame = self.stream.read()
        if not ok:
            raise IndexError("Could not read frame")
        self._pos += 1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def grab_next(self):
        ok = self.stream.grab()
        if not ok:
            raise IndexError("Could not grab frame")
        self._pos += 1
        return ok

    def read_frame(self, ind: int):
        if ind < 0 or ind >= len(self):
            raise IndexError(f"Frame index {ind} out of bounds for video with {len(self)} frames.")

        with log_timing(logger, f"Reading video frame {ind}", enable=LOG_VIDEO_READER_TIMING, threshold_ms=2):
            if ind == self._pos:
                return self.read_next()

            # Small forward jumps: decode forward instead of reseeking
            if ind > self._pos and (ind - self._pos) <= 8:
                while self._pos < ind:
                    self.grab_next()
                return self.read_next()

            self.seek(ind)
            return self.read_next()

    def read_frames(self, start: int, stop: int):
        start = max(0, start)
        stop = min(stop, len(self))
        if stop <= start:
            return np.empty((0, self.height, self.width, 3), dtype=np.uint8)

        self.seek(start)
        out = np.empty((stop - start, self.height, self.width, 3), dtype=np.uint8)

        for i in range(stop - start):
            out[i] = self.read_next()

        return out

    def close(self):
        self.stream.release()


def _choose_chunk_size(
    height: int,
    width: int,
    target_mb: int = VIDEO_READER_CHUNK_TARGET_MB,
    min_chunk_size: int = VIDEO_READER_MIN_CHUNK_SIZE,
    max_chunk_size: int = 32,
) -> int:
    """Here we have to trade off between:

    - Larger chunks: better for local frame access (going frame-by-frame),
    but when changing chunks, feels slower. So dragging fast is more expensive.
    - Smaller chunks: feels more responsive when dragging fast,
    but chunks recompute more often, so more latency when dragging slowly or frame-by-frame.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid video dimensions for chunk size calculation: height={height}, width={width}.")

    target_mb = max(1, int(target_mb))
    min_chunk_size = max(1, int(min_chunk_size))
    max_chunk_size = max(min_chunk_size, int(max_chunk_size))

    bytes_per_frame = height * width * 3
    target_bytes = target_mb * 1024 * 1024
    chunk = target_bytes // bytes_per_frame

    return int(min(max(chunk, min_chunk_size), max_chunk_size))


def read_video(filename: str, *, dlc_meta: dict | None = None, chunk_size: int | None = None):
    probe = Video(filename)
    try:
        n_frames = len(probe)
        height = probe.height
        width = probe.width
        shape = (height, width, 3)

        if n_frames <= 0:
            raise OSError(f"Video {filename} contains no frames or could not be read.")

        if height <= 0 or width <= 0:
            raise OSError(f"Video {filename} has invalid dimensions ({width}x{height}).")

        if chunk_size is None:
            chunk_size = _choose_chunk_size(height, width)
            logger.debug(
                "Auto-chosen chunk size for video %s: %d frames (target ~%sMB)",
                filename,
                chunk_size,
                VIDEO_READER_CHUNK_TARGET_MB,
            )
        elif chunk_size <= 0:
            raise ValueError(f"Chunk size must be a positive integer, got {chunk_size}.")
    finally:
        probe.close()

    @delayed
    def _read_block(start: int, stop: int):
        with log_timing(logger, f"Reading video block {start}-{stop}", enable=LOG_VIDEO_READER_TIMING, threshold_ms=5):
            vid = Video(filename)
            try:
                return vid.read_frames(start, stop)
            finally:
                vid.close()

    blocks = []
    for start in range(0, n_frames, chunk_size):
        stop = min(start + chunk_size, n_frames)
        block = da.from_delayed(
            _read_block(start, stop),
            shape=(stop - start, *shape),
            dtype=np.uint8,
        )
        blocks.append(block)

    movie = da.concatenate(blocks, axis=0)
    elems = list(Path(filename).parts)
    elems[-2] = "labeled-data"
    elems[-1] = Path(elems[-1]).stem  # + Path(filename).suffix
    root = str(Path(*elems))
    params = {
        "name": filename,
        "metadata": {
            "root": root,
            "dataset_folder": resolve_dataset_folder(root),
        },
    }
    if dlc_meta is not None:
        params["metadata"]["dlc"] = dlc_meta

    return [(movie, params, "image")]
