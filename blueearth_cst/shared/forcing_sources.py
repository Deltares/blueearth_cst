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
