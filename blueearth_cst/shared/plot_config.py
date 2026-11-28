"""Resolve project-wide presentation settings."""

from collections.abc import Mapping
from typing import Any


def resolve_annotation(config: Mapping[str, Any]) -> str:
    """Validate project plotting settings and return the annotation mode."""
    plotting_config = config.get("plotting", {})
    if not isinstance(plotting_config, Mapping):
        raise ValueError("plotting must be a mapping")
    unknown = set(plotting_config) - {"annotation", "river_hydrography"}
    if unknown:
        raise ValueError(f"Unknown plotting settings: {sorted(unknown)}")
    annotation = plotting_config.get("annotation", "none")
    if not isinstance(annotation, str) or annotation not in {
        "none",
        "caption",
        "title",
    }:
        raise ValueError("plotting.annotation must be none, caption, or title")
    river_hydrography = plotting_config.get("river_hydrography")
    if river_hydrography is not None and (
        not isinstance(river_hydrography, str) or not river_hydrography.strip()
    ):
        raise ValueError(
            "plotting.river_hydrography must be a catalog source name or null"
        )
    return annotation
