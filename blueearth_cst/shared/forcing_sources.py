"""Variable ownership for admitted historical climate datasets."""

SOURCE_VARIABLES = {
    "era5": ("precip", "temp", "temp_min", "temp_max", "press_msl", "kin", "kout"),
    "chirps": ("precip",),
    "chirps_global": ("precip",),
    "eobs": ("precip", "temp", "temp_min", "temp_max", "press_msl", "kin"),
}

EOBS_VERSION = "31.0e"
EOBS_ADAPTER_RENAMES = {
    "rr": "precip",
    "tg": "temp",
    "tn": "temp_min",
    "tx": "temp_max",
    "pp": "press_msl",
    "qq": "kin",
}
EOBS_EXTENT = (-25.0, 25.0, 45.5, 71.5)
EOBS_RADIATION_EXTENT = (-25.0, 25.0, 45.0, 71.0)

SUPPORTED_CLIMATE_SOURCES = tuple(SOURCE_VARIABLES)
PRECIP_ONLY_SOURCES = tuple(
    source for source, variables in SOURCE_VARIABLES.items() if variables == ("precip",)
)


def is_catalog_source(name: str) -> bool:
    """Whether ``name`` is a project-catalog entry rather than a built-in dataset.

    Composition admits such an entry as a precipitation source only when the
    project catalog declares it (``config_composition.catalog_sources``), so a
    name reaching any later reader without a built-in profile is one of them.
    """
    return name not in SOURCE_VARIABLES


def source_variables(name: str) -> tuple[str, ...]:
    """Variables a historical source supplies; a catalog entry supplies precipitation."""
    return SOURCE_VARIABLES.get(name, ("precip",))


def is_precip_only(name: str) -> bool:
    """Whether a source needs companion fields for temperature and PET."""
    return source_variables(name) == ("precip",)
