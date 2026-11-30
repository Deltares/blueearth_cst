"""Generate synthetic daily discharge for testing model evaluation plots and tables. Test fixtures only; not a stochastic generator."""

import argparse

import numpy as np
import pandas as pd
from scipy.signal import lfilter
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
    year_index,
)


def synthetic_discharge(
    dates: pd.DatetimeIndex,
    ids: list[str],
    rng: np.random.Generator,
    wet_month: int,
    reference: pd.DataFrame | None,
) -> pd.DataFrame:
    season = wet_season(dates, wet_month, rng, phase_sd_days=20)
    shared_storms = storm_depths(rng, season)
    shared_error = correlated_noise(rng, len(dates), persistence=0.8)
    shared_years = slow_anomaly(rng, dates, year_sd=0.12, drift=0.0)
    days = np.arange(len(dates))
    years = year_index(dates)
    dayofyear = dates.dayofyear.to_numpy()
    discharge = pd.DataFrame(index=dates)
    for location_id in ids:
        rain = 0.7 * shared_storms + 0.5 * storm_depths(rng, season)
        fast = lfilter([0.62], [1, -0.38], rain)
        slow = lfilter([0.035], [1, -0.965], rain)
        runoff = 0.1 + 0.7 * fast + 0.3 * slow
        runoff /= runoff.mean()
        # Wet/dry years (partly shared between sites) and a slow drift in the record.
        anomaly = shared_years * slow_anomaly(rng, dates, year_sd=0.1, drift=0.2)
        # A site-specific seasonal bias so the flow regime differs from the reference.
        anomaly *= np.exp(
            rng.uniform(0.15, 0.35)
            * np.cos(2 * np.pi * (dayofyear - rng.uniform(0, 365.25)) / 365.25)
        )
        if reference is None:
            discharge[location_id] = rng.uniform(6, 20) * runoff * anomaly
            continue

        flow = reference[location_id].to_numpy()
        scale = flow.mean()
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError(
                f"Reference discharge for {location_id} needs positive mean flow"
            )
        # Peak timing error that changes from year to year.
        lag = rng.integers(-3, 4, years.max() + 1)[years]
        shifted = flow[np.clip(days - lag, 0, len(days) - 1)]
        peak_weight = shifted / (shifted + scale)
        error = 0.55 * shared_error + 0.84 * correlated_noise(
            rng, len(dates), persistence=0.65
        )
        # Event-dependent spread, persistent residuals and a distinct low-flow floor.
        spread = 0.22 + 0.43 * peak_weight
        gain = rng.uniform(0.75, 1.3) * np.exp(
            0.35 * (season - 0.5) + spread * error - spread**2 / 2
        )
        discharge[location_id] = (
            shifted * gain + scale * (0.015 + 0.16 * runoff)
        ) * anomaly
    if not np.isfinite(discharge.to_numpy()).all():
        raise ValueError("Synthetic discharge exceeds the supported numeric range")
    return discharge.reset_index()


def target_mean(text: str) -> tuple[str, float]:
    location_id, separator, value = text.partition("=")
    try:
        mean = float(value)
    except ValueError:
        mean = float("nan")
    if not separator or not location_id.strip() or not (np.isfinite(mean) and mean > 0):
        raise argparse.ArgumentTypeError(
            f"expected WFLOW_ID=MEAN with a positive mean in m3/s, got {text!r}"
        )
    return location_id.strip(), mean


def target_means(pairs: list[tuple[str, float]], ids: list[str]) -> dict[str, float]:
    targets = dict(pairs)
    if len(targets) != len(pairs):
        raise ValueError("--target-mean names a wflow_id more than once")
    unknown = sorted(set(targets) - set(ids))
    if unknown:
        raise ValueError(f"--target-mean wflow_id not in the registry: {unknown}")
    return targets


def main() -> None:
    parser = observation_parser(
        __doc__, "optional Wflow output_q.csv (time and wflow_id columns)"
    )
    parser.add_argument(
        "--target-mean",
        type=target_mean,
        action="append",
        default=[],
        metavar="WFLOW_ID=MEAN",
        help="rescale a location to this long-term mean discharge in m3/s; repeatable",
    )
    args = parser.parse_args()
    if args.locations is None:
        parser.error("--locations is required")
    try:
        dates = observation_dates(args.start, args.end)
        ids = read_locations(args.locations).index.to_list()
        targets = target_means(args.target_mean, ids)
        reference = (
            read_reference(args.reference, "time", ids, dates)
            if args.reference
            else None
        )
        discharge = synthetic_discharge(
            dates, ids, np.random.default_rng(args.seed), args.wet_month, reference
        )
        scale_to_means(discharge, targets)
        write_bundle(
            args,
            "discharge",
            {"synthetic-observed-discharge.csv": discharge},
            separator=";",
            settings={"target_mean_m3s": targets} if targets else None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(
        f"Wrote synthetic discharge for {len(ids)} locations and {len(dates)} days to {args.out}"
    )


if __name__ == "__main__":
    main()
