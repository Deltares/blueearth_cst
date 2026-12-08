"""CMIP6 Atlas crossings and historical seasonal cycles on shared observation years."""

from pathlib import Path

import numpy as np
import pandas as pd

from blueearth_cst.shared.layout_paths import ANALYSIS_DIR

ATLAS = Path(__file__).with_name("CMIP6_Atlas_WarmingLevels.csv")
LEVELS = (1.5, 2, 3, 4)


def warming_levels(annual, atlas_path=ATLAS):
    """Keep an audit row for every local member/scenario/level, including omissions."""
    atlas = pd.read_csv(atlas_path).set_index("model_run")
    keys = ["model", "source_id", "member", "scenario"]
    columns = [*keys, "level", "first", "last", "temp", "precip", "status"]
    rows = []
    for identity, group in annual.groupby(keys):
        _, source, member, scenario = identity
        run = f"{source}_{member}"
        values = (
            group.loc[group.variable.isin(["temp", "precip"])]
            .pivot(index="year", columns="variable", values="anomaly")
            .reindex(columns=["temp", "precip"])
        )
        for level in LEVELS:
            column = f"{level:g}_{scenario}"
            first = last = temp = precip = np.nan
            if run not in atlas.index or column not in atlas:
                status = "no matching Atlas series"
            elif pd.isna(center := atlas.at[run, column]):
                status = "level not reached"
            elif center == 9999:
                status = "scenario unavailable in Atlas"
            else:
                first, last = int(center) - 9, int(center) + 10
                window = values.reindex(range(first, last + 1))
                status = "incomplete local window"
                if np.isfinite(window).all().all():
                    temp, precip = window.mean()
                    status = "used"
            rows.append([*identity, level, first, last, temp, precip, status])
    return pd.DataFrame(rows, columns=columns)


def observation_paths(project_dir):
    return sorted((Path(project_dir) / ANALYSIS_DIR).glob("eobs*/tables/monthly.csv"))


def historical_months(dataset, model, member):
    """Retain the model calendar's monthly rates on common year/month keys."""
    if not {"precip", "temp"} <= set(dataset.data_vars):
        return pd.DataFrame()
    data = dataset[["temp", "precip"]]
    data = data.squeeze(dim=[dim for dim in data.dims if dim != "time"], drop=True)
    return pd.DataFrame(
        dict(
            model=model,
            member=member,
            year=data.time.dt.year.values,
            month=data.time.dt.month.values,
            temp=data.temp.values,
            precip=data.precip.values,
        )
    )


def historical_cycle(histories, paths):
    """Use complete common years, picking the E-OBS extract with longest overlap."""
    columns = [
        "source",
        "model",
        "month",
        "temp",
        "precip",
        "years",
        "observation_extract",
    ]
    empty = pd.DataFrame(columns=columns)
    parts = [h for h in histories if not h.empty]
    if not parts or not paths:
        return empty
    data = pd.concat(parts, ignore_index=True)
    data = data.loc[np.isfinite(data[["temp", "precip"]]).all(axis=1)]
    keys = ["model", "member"]
    counts = data.groupby([*keys, "year"]).month.nunique()
    complete = counts[counts.eq(12)].reset_index()
    if complete.empty:
        return empty
    candidates = []
    for path in sorted(paths):
        obs = pd.read_csv(path, parse_dates=["date"])
        obs = obs.loc[
            obs.source.eq("eobs") & obs.usable_precip & obs.usable_temp
        ].copy()
        obs["precip"] = obs.total / obs.date.dt.days_in_month
        obs["temp"] = obs.temp_mean
        obs = obs.loc[np.isfinite(obs[["temp", "precip"]]).all(axis=1)]
        obs["year"], obs["month"] = obs.date.dt.year, obs.date.dt.month
        if obs.duplicated(["year", "month"]).any():
            raise ValueError(f"duplicate E-OBS months in {path}")
        n = obs.groupby("year").month.nunique()
        observed_years = set(n[n.eq(12)].index)
        overlaps = {
            tuple(sorted(observed_years.intersection(group.year)))
            for _, group in complete.groupby(keys)
        }
        for years in sorted(overlaps):
            if years:
                supported = complete.loc[complete.year.isin(years)].groupby(keys).size()
                candidates.append(
                    (
                        len(years),
                        int(supported.eq(len(years)).sum()),
                        str(path),
                        years,
                        obs,
                    )
                )
    if not candidates:
        return empty
    _, _, path, years, obs = max(candidates, key=lambda x: x[:4])
    eligible = complete.loc[complete.year.isin(years)].groupby(keys).size()
    eligible = eligible[eligible.eq(len(years))].reset_index()[keys]
    if eligible.empty:
        return empty
    data = data.loc[data.year.isin(years)].merge(eligible, on=keys)
    variables = ["temp", "precip"]
    member = data.groupby([*keys, "month"])[variables].mean()
    model = (
        member.groupby(["model", "month"]).mean().reset_index().assign(source="CMIP6")
    )
    observed = (
        obs.loc[obs.year.isin(years)]
        .groupby("month")[variables]
        .mean()
        .reset_index()
        .assign(source="E-OBS", model="E-OBS")
    )
    return pd.concat([model, observed], ignore_index=True).assign(
        years=",".join(map(str, years)), observation_extract=Path(path).parents[1].name
    )[columns]
