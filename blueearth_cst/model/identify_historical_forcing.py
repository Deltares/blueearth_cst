"""Record the climate and orography contents consumed by WF1 forcing preparation."""

import json
from pathlib import Path

from blueearth_cst.experiment.content_identity import (
    HISTORICAL_CONTENT_SCHEME,
    netcdf_content_sha256,
)


def forcing_store_content(
    climate_nc: Path, oro_nc: Path | None = None
) -> dict[str, str]:
    """Identify scientific content independently of NetCDF storage and region labels."""
    content = {"climate": netcdf_content_sha256(climate_nc, HISTORICAL_CONTENT_SCHEME)}
    if oro_nc is not None:
        content["orography"] = netcdf_content_sha256(oro_nc, HISTORICAL_CONTENT_SCHEME)
    return content


if __name__ == "__main__" and "snakemake" in globals():
    from blueearth_cst.shared.snake_utils import tee_to_log

    sm = globals()["snakemake"]
    with tee_to_log(sm.log[0]):
        content = forcing_store_content(
            Path(sm.input.climate_nc),
            Path(sm.input.oro_nc) if sm.input.oro_nc else None,
        )
        Path(sm.output.content).write_text(
            json.dumps(content, sort_keys=True) + "\n", encoding="utf-8"
        )
