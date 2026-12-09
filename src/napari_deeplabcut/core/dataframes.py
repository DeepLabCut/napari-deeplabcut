# src/napari_deeplabcut/core/dataframes.py

from __future__ import annotations

import logging

import pandas as pd

from napari_deeplabcut.config.models import ConflictEntry, OverwriteConflictReport

logger = logging.getLogger(__name__)


def guarantee_multiindex_rows(df: pd.DataFrame) -> None:
    """Ensure that DataFrame rows are a MultiIndex of path components.
    Legacy DLC data may use an index with pathto/video/file.png strings as Index.
    The new format uses a MultiIndex with each path component as a level.
    """
    if len(df.index) == 0:
        return

    # Make paths platform-agnostic if they are not already
    if not isinstance(df.index, pd.MultiIndex):  # Backwards compatibility
        path = df.index[0]
        try:
            sep = "/" if "/" in path else "\\"
            splits = tuple(df.index.str.split(sep))
            df.index = pd.MultiIndex.from_tuples(splits)
        except TypeError:  # Ignore numerical index of frame indices
            pass


def harmonize_keypoint_row_index(df_new: pd.DataFrame, df_old: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Harmonize row index representation between a freshly formed points dataframe (df_new)
    and an existing on-disk dataframe (df_old) to make combine_first/align stable.

    Strategy:
    - Ensure both indices are MultiIndex via misc.guarantee_multiindex_rows
    - If nlevels differ and one is 1-level while the other is >1, attempt to collapse
      the deeper one to basename if it matches the 1-level index sufficiently.

    """
    # FUTURE NOTE @C-Achard 2026-02-18 hardcoded DLC structure:
    # DLC's CollectedData files are commonly keyed by per-folder image names (basenames),
    # even when the runtime layer may store relpaths including subfolders.
    df_new2 = df_new.copy()
    df_old2 = df_old.copy()

    # Make both MultiIndex (project convention)
    guarantee_multiindex_rows(df_new2)
    guarantee_multiindex_rows(df_old2)

    inew = df_new2.index
    iold = df_old2.index

    if not isinstance(inew, pd.MultiIndex) or not isinstance(iold, pd.MultiIndex):
        return df_new2, df_old2

    if inew.nlevels == iold.nlevels:
        return df_new2, df_old2

    # Identify which is "deep" and which is "shallow"
    if inew.nlevels > iold.nlevels:
        deep_df, shallow_df = df_new2, df_old2
    else:
        deep_df, shallow_df = df_old2, df_new2

    deep_idx = deep_df.index
    shallow_idx = shallow_df.index

    # Only try collapse when shallow is 1-level and deep is >1
    if not isinstance(shallow_idx, pd.MultiIndex) or shallow_idx.nlevels != 1:
        return df_new2, df_old2
    if not isinstance(deep_idx, pd.MultiIndex) or deep_idx.nlevels <= 1:
        return df_new2, df_old2

    # Collapse deep MultiIndex to last component (basename)
    deep_last = deep_idx.to_frame(index=False).iloc[:, -1].astype(str).tolist()
    shallow_vals = shallow_idx.to_frame(index=False).iloc[:, 0].astype(str).tolist()

    # Measure overlap (set-based)
    overlap = len(set(deep_last) & set(shallow_vals))
    denom = max(1, len(set(shallow_vals)))
    ratio = overlap / denom

    # If most shallow keys exist as basenames in deep, collapse deep to shallow representation
    if ratio >= 0.8:
        deep_df2 = deep_df.copy()
        deep_df2.index = pd.MultiIndex.from_arrays([deep_last])

        # Return in original order
        if deep_df is df_new2:
            return deep_df2, shallow_df
        else:
            return shallow_df, deep_df2

    return df_new2, df_old2


def harmonize_keypoint_column_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DLC keypoints columns are a 4-level MultiIndex with individuals inserted if missing."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    cols = df.columns

    # Already 4 levels: try to ensure correct names
    if cols.nlevels == 4:
        # set_names is safe even if already correct
        df2 = df.copy()
        df2.columns = cols.set_names(["scorer", "individuals", "bodyparts", "coords"])
        return df2

    # Single animal 3-level: (scorer, bodyparts, coords) -> insert individuals=""
    # THIS IS ONLY FOR INTERNAL COMPARISONS; we do NOT want to write an SA header
    # with an empty individuals level to disk.
    if cols.nlevels == 3:
        # We only insert individuals if it looks like the DLC pattern
        # (names might be missing/None depending on earlier ops)
        list(cols.names)
        # accept either correct names or unknown names
        # but we assume order is scorer/bodyparts/coords
        frame = cols.to_frame(index=False)

        # If names are already scorer/bodyparts/coords, this is perfect.
        # If not, we still insert individuals at position 1.
        frame.insert(1, "individuals", "")

        df2 = df.copy()
        df2.columns = pd.MultiIndex.from_frame(frame, names=["scorer", "individuals", "bodyparts", "coords"])
        return df2

    # Other nlevels not expected: leave unchanged
    return df


def align_old_new(df_old: pd.DataFrame, df_new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align both dataframes to union of index and columns."""
    # First harmonize row index structure (deep path MI vs shallow basename index)
    df_new, df_old = harmonize_keypoint_row_index(df_new, df_old)

    df_old = harmonize_keypoint_column_index(df_old)
    df_new = harmonize_keypoint_column_index(df_new)

    idx = df_old.index.union(df_new.index)
    cols = df_old.columns.union(df_new.columns)
    return (
        df_old.reindex(index=idx, columns=cols),
        df_new.reindex(index=idx, columns=cols),
    )


def merge_save_df(
    df_old: pd.DataFrame,
    df_new: pd.DataFrame,
    *,
    nan_clears_existing: bool = True,
) -> pd.DataFrame:
    """Merge incoming DLC annotations into an existing DLC dataframe.

    Args:
        df_old: Existing on-disk DLC annotations.
        df_new: Incoming annotations to save.
        nan_clears_existing: Controls how missing values in ``df_new`` are interpreted.

            - If ``True``, ``df_new`` is authoritative within its row/column scope.
              Incoming values, including NaN, replace existing values. This enables
              intentional deletion when saving a directly edited GT layer.
            - If ``False``, ``df_new`` is applied as a non-deleting patch.
              Only non-missing incoming values are applied; incoming NaN values
              preserve existing values. This is used when promoting machine
              annotations into GT.

    Returns:
        pandas.DataFrame: A dataframe containing the union of old and new row/column
        indexes, with ``df_new`` applied according to ``nan_clears_existing``.

    Raises:
        ValueError: If ``nan_clears_existing=True`` and row indexes in ``df_old``
            and ``df_new`` do not overlap after harmonization. This guards against
            accidental destructive saves when incoming data does not cover any
            existing rows.

    Notes:
        In both modes:
            - Rows/columns outside ``df_new`` scope are preserved from ``df_old``.
            - Non-missing values in ``df_new`` add or overwrite values in ``df_old``.

        With ``nan_clears_existing=True``:
            - NaN values in ``df_new`` clear existing values in ``df_old``.

        With ``nan_clears_existing=False``:
            - NaN values in ``df_new`` are no-ops and preserve existing values.
    """
    df_new2, df_old2 = harmonize_keypoint_row_index(df_new, df_old)
    if df_new2.columns.nlevels != df_old2.columns.nlevels:
        df_new2 = harmonize_keypoint_column_index(df_new2)
        df_old2 = harmonize_keypoint_column_index(df_old2)

    if nan_clears_existing and len(df_new2.index) and len(df_old2.index):
        overlap = df_old2.index.intersection(df_new2.index)
        if overlap.empty:
            raise ValueError(
                "Cannot merge annotations because no annotation rows overlap between the "
                "destination file and the incoming data after harmonization. "
                "This usually means the annotations refer to different image paths/names "
                "(e.g., a labeled-data folder was moved/renamed, or you are saving to a different dataset). "
                f"Existing row example: {df_old2.index[0]!r}. "
                f"Incoming row example: {df_new2.index[0]!r}."
            )

    idx = df_old2.index.union(df_new2.index)
    cols = df_old2.columns.union(df_new2.columns)

    df_out = df_old2.reindex(index=idx, columns=cols)

    existing = df_out.loc[df_new2.index, df_new2.columns]
    values_to_write = df_new2
    if not nan_clears_existing:
        # Keep existing values where the new df contains NaN
        values_to_write = df_new2.where(df_new2.notna(), existing)
    df_out.loc[df_new2.index, df_new2.columns] = values_to_write
    return df_out


def _keypoint_group_levels(columns: pd.Index | pd.MultiIndex) -> list[str] | None:
    """
    For internal DLC comparisons, columns are expected to be normalized to:
        scorer / individuals / bodyparts / coords
    Conflict reporting ignores scorer and coords, grouping by:
        individuals / bodyparts
    or just:
        bodyparts
    for single-animal data.
    """
    if not isinstance(columns, pd.MultiIndex):
        return None

    col_names = list(columns.names or [])
    has_inds = "individuals" in col_names
    has_body = "bodyparts" in col_names
    has_coords = "coords" in col_names

    if not (has_body and has_coords):
        return None

    key_levels: list[str] = []
    if has_inds:
        key_levels.append("individuals")
    key_levels.append("bodyparts")

    return key_levels


def keypoint_deletions(df_old: pd.DataFrame, df_new: pd.DataFrame) -> pd.DataFrame:
    """
    Return a keypoint-level boolean table for destructive deletions.

    True means:
        old keypoint has at least one stored value,
        new save-scope keypoint has no stored value.
    """
    scoped_new = harmonize_keypoint_column_index(df_new.copy())
    guarantee_multiindex_rows(scoped_new)

    new_scope, old_scope = harmonize_keypoint_row_index(scoped_new, df_old)

    new_scope = harmonize_keypoint_column_index(new_scope)
    old_scope = harmonize_keypoint_column_index(old_scope)

    scope_index = new_scope.index
    scope_columns = new_scope.columns

    old_scoped = old_scope.reindex(index=scope_index, columns=scope_columns)
    new_scoped = new_scope.reindex(index=scope_index, columns=scope_columns)

    key_levels = _keypoint_group_levels(old_scoped.columns)

    if key_levels is None:
        return (old_scoped.notna().any(axis=1) & ~new_scoped.notna().any(axis=1)).to_frame(name="deleted")

    old_key_has = old_scoped.notna().T.groupby(level=key_levels).any().T
    new_key_has = new_scoped.notna().T.groupby(level=key_levels).any().T

    return old_key_has & ~new_key_has


def keypoint_conflicts(
    df_old: pd.DataFrame,
    df_new: pd.DataFrame,
    *,
    include_deletions: bool = False,
) -> pd.DataFrame:
    """
    Return a boolean DataFrame indexed by image, with columns as keypoints.

    True means saving df_new would destructively affect an existing value in df_old.

    By default this reports overwrites only:

        old finite, new finite, values differ

    If include_deletions=True, this also reports keypoint deletions:

        old keypoint has any stored value,
        new keypoint has no stored value

    Deletion detection only applies within df_new's own save scope.
    Callers should pass a df_new that has already been expanded with
    complete_df_for_save().
    """
    old, new = align_old_new(df_old, df_new)

    old_has = old.notna()
    new_has = new.notna()

    # Cell-level overwrite conflicts:
    # old and new both have values, but they differ.
    cell_conflict = (old != new) & old_has & new_has

    key_levels = _keypoint_group_levels(old.columns)

    if key_levels is None:
        overwrite_conflict = cell_conflict.any(axis=1).to_frame(name="conflict")
    else:
        overwrite_conflict = cell_conflict.T.groupby(level=key_levels).any().T

    if not include_deletions:
        return overwrite_conflict

    deletion_conflict = keypoint_deletions(df_old, df_new)

    # Align both key-level tables and combine for legacy/simple callers.
    idx = overwrite_conflict.index.union(deletion_conflict.index)
    cols = overwrite_conflict.columns.union(deletion_conflict.columns)

    overwrite_conflict = overwrite_conflict.reindex(index=idx, columns=cols, fill_value=False)
    deletion_conflict = deletion_conflict.reindex(index=idx, columns=cols, fill_value=False)

    return overwrite_conflict | deletion_conflict


def _format_image_id(img_id) -> str:
    """Format a row index value into a user-friendly frame/image identifier."""
    if isinstance(img_id, tuple):
        # e.g. ('labeled-data', 'test', 'img000.png')
        return "/".join(map(str, img_id))
    return str(img_id)


def _format_keypoint_id(kp) -> str:
    """Format a keypoint column label into a user-friendly identifier."""
    # kp can be:
    # - scalar bodypart: "nose"
    # - tuple(individual, bodypart): ("animal1", "nose")
    # - larger tuple if upstream grouping shape changes
    if isinstance(kp, tuple):
        if len(kp) == 2:
            ind, bp = kp
            return f"{bp} (id: {ind})" if ind else str(bp)
        return " / ".join(str(x) for x in kp if x not in (None, ""))
    return str(kp)


def build_overwrite_conflict_report(
    key_conflict: pd.DataFrame,
    *,
    deletion_conflict: pd.DataFrame | None = None,
    max_entries: int = 50,
    layer_name: str | None = None,
    destination_path: str | None = None,
) -> OverwriteConflictReport:
    """
    Convert pandas key-conflict tables into a UI-facing overwrite report.

    Parameters
    ----------
    key_conflict:
        Boolean DataFrame indexed by frame/image identifier, with columns
        representing keypoints.
        Truthy cells indicate an existing keypoint value
        will be overwritten by another finite value.

    deletion_conflict:
        Optional boolean DataFrame with the same shape convention.
        Truthy cells indicate an existing keypoint value will be cleared/deleted,
        i.e. written as missing values.

    Returns
    -------
    OverwriteConflictReport
    """
    if deletion_conflict is None:
        deletion_conflict = pd.DataFrame(
            False,
            index=key_conflict.index,
            columns=key_conflict.columns,
        )

    idx = key_conflict.index.union(deletion_conflict.index)
    cols = key_conflict.columns.union(deletion_conflict.columns)

    key_conflict = key_conflict.reindex(index=idx, columns=cols, fill_value=False)
    deletion_conflict = deletion_conflict.reindex(index=idx, columns=cols, fill_value=False)

    # Prefer showing a keypoint as deleted if both flags somehow appear.
    # This avoids duplicated UI entries like "Modified" and "Deleted" for the same keypoint.
    key_conflict = key_conflict & ~deletion_conflict

    n_overwrites = int(key_conflict.to_numpy().sum())
    n_deletions = int(deletion_conflict.to_numpy().sum())

    affected = key_conflict | deletion_conflict
    n_frames = int(affected.any(axis=1).to_numpy().sum())

    entries: list[ConflictEntry] = []

    for img in idx:
        modified: list[str] = []
        deleted: list[str] = []

        for kp, flag in key_conflict.loc[img].items():
            if bool(flag):
                modified.append(_format_keypoint_id(kp))

        for kp, flag in deletion_conflict.loc[img].items():
            if bool(flag):
                deleted.append(_format_keypoint_id(kp))

        if modified or deleted:
            entries.append(
                ConflictEntry(
                    frame_label=_format_image_id(img),
                    keypoints=tuple(modified),
                    deleted_keypoints=tuple(deleted),
                )
            )

    shown = tuple(entries[:max_entries])
    truncated = max(0, len(entries) - len(shown))

    return OverwriteConflictReport(
        n_overwrites=n_overwrites,
        n_deletions=n_deletions,
        n_frames=n_frames,
        entries=shown,
        truncated_entries=truncated,
        layer_name=layer_name,
        destination_path=destination_path,
    )
