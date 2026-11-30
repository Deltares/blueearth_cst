"""Generate synthetic rain-gauge metadata and daily rainfall for comparison checks. Test fixtures only; not a stochastic generator."""

from pathlib import Path

import numpy as np
import pandas as pd
from synthetic_observation_fixtures import (
    correlated_noise,
    observation_dates,
    observation_parser,
    read_locations,
    read_reference,
    scale_to_means,
    slow_anomaly,
    storm_depths,
    wet_season,
    write_bundle,
)


def gauge_stations(locations: pd.DataFrame) -> pd.DataFrame:
    if not {"original_x", "original_y"} <= set(locations.columns):
        raise ValueError(
            "Rain gauges require original_x and original_y in the location registry"
        )
    x = pd.to_numeric(locations.original_x, errors="raise")
    y = pd.to_numeric(locations.original_y, errors="raise")
    if not (x.between(-180, 180) & y.between(-90, 90)).all():
        raise ValueError(
            "Original coordinates must be finite WGS84 longitude and latitude"
        )
    names = locations.get("station_name", locations.index.to_series()).fillna(
        locations.index.to_series()
    )
    return pd.DataFrame(
        {
            "id": locations.index,
            "name": "SYNTHETIC " + names.astype(str),
            "x": x,
            "y": y,
        }
    )


def listed_stations(path: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Read gauges at chosen coordinates and their optional annual-total targets."""
    frame = pd.read_csv(
        path, dtype={"id": str, "name": str}, float_precision="round_trip"
    )
    if not {"id", "x", "y"} <= set(frame.columns) or frame.empty:
        raise ValueError(f"{path}: station list requires id, x, y and at least one row")
    ids = frame.id.str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{path}: station IDs must be nonempty and unique")
    frame["id"] = ids
    for key, lower, upper in (("x", -180, 180), ("y", -90, 90)):
        values = pd.to_numeric(frame[key], errors="raise")
        if not values.between(lower, upper).all():
            raise ValueError(f"{path}: {key} must be finite WGS84 degrees")
    names = frame.get("name", frame.id).fillna(frame.id)
    stations = frame.assign(name="SYNTHETIC " + names.astype(str))
    columns = ["id", "name", "x", "y"] + (["elevtn"] if "elevtn" in frame else [])
    targets = {}
    if "target_mm" in frame:
        totals = pd.to_numeric(frame.target_mm, errors="raise")
        if not (totals.dropna() > 0).all() or np.isinf(totals).any():
            raise ValueError(f"{path}: target_mm must be positive or blank")
        targets = {
            sid: total / 365.25 for sid, total in zip(frame.id, totals) if total > 0
        }
    return stations[columns], targets


def synthetic_precipitation(
    dates: pd.DatetimeIndex,
    ids: list[str],
    rng: np.random.Generator,
    wet_month: int,
    reference: pd.DataFrame | None,
) -> pd.DataFrame:
    season = wet_season(dates, wet_month, rng, phase_sd_days=20)
    base = (
        storm_depths(rng, season) if reference is None else reference.precip.to_numpy()
    )
    precipitation = pd.DataFrame(index=dates)
    for gauge_id in ids:
        local_storms = storm_depths(rng, season)
        error = correlated_noise(rng, len(dates), persistence=0.45)
        rain = (
            rng.uniform(0.8, 1.2) * base * np.exp(0.48 * error - 0.48**2 / 2)
            + 0.35 * local_storms
        ) * slow_anomaly(rng, dates, year_sd=0.1, drift=0.2)
        rain[(rain < 2) & (rng.random(len(dates)) < 0.35)] = 0
        precipitation[gauge_id] = rain.round(3)
    if not np.isfinite(precipitation.to_numpy()).all():
        raise ValueError("Synthetic rainfall exceeds the supported numeric range")
    return precipitation.reset_index()


def main() -> None:
    parser = observation_parser(
        __doc__, "optional daily_basin.csv (date and precip columns, mm/day)"
    )
    parser.add_argument(
        "--stations",
        type=Path,
        help="place gauges from a CSV (id, x, y; optional name, elevtn, target_mm "
        "annual total) instead of at the registry locations",
    )
    args = parser.parse_args()
    if (args.locations is None) == (args.stations is None):
        parser.error("give exactly one of --locations or --stations")
    try:
        dates = observation_dates(args.start, args.end)
        if args.stations:
            stations, daily_means = listed_stations(args.stations)
        else:
            stations, daily_means = gauge_stations(read_locations(args.locations)), {}
        reference = (
            read_reference(args.reference, "date", ["precip"], dates)
            if args.reference
            else None
        )
        rain = synthetic_precipitation(
            dates,
            stations.id.to_list(),
            np.random.default_rng(args.seed),
            args.wet_month,
            reference,
        )
        if daily_means:
            ids = list(daily_means)
            rain[ids] = scale_to_means(rain[ids].copy(), daily_means).round(3)
        write_bundle(
            args,
            "rain-gauges",
            {
                "synthetic-rain-gauge-stations.csv": stations,
                "synthetic-rain-gauge-precip.csv": rain,
            },
            settings={
                "target_annual_mm": {
                    sid: round(mean * 365.25, 6) for sid, mean in daily_means.items()
                }
            }
            if daily_means
            else None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(
        f"Wrote {len(stations)} synthetic rain gauges and {len(dates)} days to {args.out}"
    )


if __name__ == "__main__":
    main()
