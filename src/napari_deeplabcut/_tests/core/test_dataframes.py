"""The overwrite report: keypoint tables as UI entries. Merging itself is tested in test_label_merge."""

from __future__ import annotations

import pandas as pd

from napari_deeplabcut.core.dataframes import build_overwrite_conflict_report

# -----------------------------------------------------------------------------
# 11) build_overwrite_conflict_report: separate modified vs deleted entries
# -----------------------------------------------------------------------------


def test_build_overwrite_conflict_report_counts_deletions_separately():
    idx = pd.MultiIndex.from_tuples([("labeled-data", "test", "img000.png")])
    cols = pd.MultiIndex.from_tuples(
        [
            ("", "nose"),
            ("", "tail"),
        ],
        names=["individuals", "bodyparts"],
    )

    key_conflict = pd.DataFrame(
        [[True, False]],
        index=idx,
        columns=cols,
    )
    deletion_conflict = pd.DataFrame(
        [[False, True]],
        index=idx,
        columns=cols,
    )

    report = build_overwrite_conflict_report(
        key_conflict,
        deletion_conflict=deletion_conflict,
        layer_name="CollectedData_S",
        destination_path="/tmp/CollectedData_S.h5",
    )

    assert report.has_conflicts
    assert report.n_overwrites == 1
    assert report.n_deletions == 1
    assert report.n_frames == 1
    assert len(report.entries) == 1

    entry = report.entries[0]
    assert entry.frame_label == "labeled-data/test/img000.png"
    assert entry.keypoints == ("nose",)
    assert entry.deleted_keypoints == ("tail",)


def test_build_overwrite_conflict_report_prefers_deleted_when_same_key_is_both_modified_and_deleted():
    idx = pd.MultiIndex.from_tuples([("img000.png",)])
    cols = pd.MultiIndex.from_tuples(
        [("", "nose")],
        names=["individuals", "bodyparts"],
    )

    key_conflict = pd.DataFrame([[True]], index=idx, columns=cols)
    deletion_conflict = pd.DataFrame([[True]], index=idx, columns=cols)

    report = build_overwrite_conflict_report(
        key_conflict,
        deletion_conflict=deletion_conflict,
    )

    assert report.n_overwrites == 0
    assert report.n_deletions == 1
    assert report.entries[0].keypoints == ()
    assert report.entries[0].deleted_keypoints == ("nose",)
