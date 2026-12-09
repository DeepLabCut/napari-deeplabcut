# src/napari_deeplabcut/core/schemas.py
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PointsLayerAttributesModel(BaseModel):
    """NPE2 writer attributes bundle for a Points layer."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    properties: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ensure_metadata_dict(self):
        if not isinstance(self.metadata, dict):
            raise TypeError("attributes['metadata'] must be a dict")
        if not isinstance(self.properties, dict):
            raise TypeError("attributes['properties'] must be a dict")
        return self
