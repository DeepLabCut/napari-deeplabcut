# src/napari_deeplabcut/_tests/config/test_models.py

from __future__ import annotations

import pytest

from napari_deeplabcut.core.layer_keypoints import descriptor_from_config


@pytest.mark.parametrize(
    "config",
    [
        {"multianimalproject": False, "scorer": 123, "bodyparts": [1, "tail", 3.5]},
        {
            "multianimalproject": True,
            "scorer": 123,
            "bodyparts": "MULTI!",
            "individuals": [1, 2],
            "multianimalbodyparts": [10, "tail"],
            "uniquebodyparts": [99],
        },
    ],
    ids=["single_animal", "multi_animal"],
)
def test_config_with_numeric_names_is_refused(config: dict) -> None:
    """DeepLabCut's config schema, through dlccore, refuses names that are not text."""
    with pytest.raises(ValueError, match="valid string"):
        descriptor_from_config(config)
