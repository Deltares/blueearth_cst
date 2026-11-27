"""Variable ownership for admitted historical climate datasets."""

SOURCE_VARIABLES = {
    "era5": ("precip", "temp", "temp_min", "temp_max", "press_msl", "kin", "kout"),
    "chirps": ("precip",),
    "chirps_global": ("precip",),
}

SUPPORTED_CLIMATE_SOURCES = tuple(SOURCE_VARIABLES)
PRECIP_ONLY_SOURCES = tuple(
    source for source, variables in SOURCE_VARIABLES.items() if variables == ("precip",)
)
