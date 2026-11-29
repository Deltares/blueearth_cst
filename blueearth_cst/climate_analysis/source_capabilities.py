"""Scientific variable ownership, independent of figure declarations."""

from blueearth_cst.shared.forcing_sources import (
    PRECIP_ONLY_SOURCES as PRECIP_ONLY_SOURCES,
)
from blueearth_cst.shared.forcing_sources import SOURCE_VARIABLES, is_precip_only
from blueearth_cst.shared.variable_registry import CLIMATE_VARS


def source_climate_vars(clim_source: str) -> tuple[str, ...]:
    """Return only variables belonging to this source, excluding borrowed fields."""
    if is_precip_only(clim_source):
        return ("precip",)
    if clim_source == "eobs":
        return tuple(
            name
            for name in CLIMATE_VARS
            if name in SOURCE_VARIABLES[clim_source] or name == "pet"
        )
    return tuple(CLIMATE_VARS)
