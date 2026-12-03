"""Equal-model summaries of retained WF2 annual basin data."""

import json

import numpy as np
import pandas as pd

PRODUCTS = {
    "horizon-summary.png": (
        "horizon_summary",
        "no common models across two or more horizons",
    ),
    "spread-partition.png": (
        "spread_partition",
        "no balanced panel with two models, two scenarios and positive spread",
    ),
    "water-balance.png": ("water_balance", "no eligible calculated PET changes"),
    "running-mean.png": (
        "running_mean",
        "no member with twenty consecutive annual anomalies",
    ),
}


def annual_changes(frame):
    rows = frame.loc[
        frame.period.eq("annual")
        & frame.statistic.eq("mean")
        & (
            (frame.variable.eq("temp") & frame.quantity.eq("change"))
            | (frame.variable.eq("precip") & frame.quantity.eq("change_pct"))
        )
    ]
    return rows.loc[np.isfinite(rows.value)]


def horizon_summary(models, windows):
    columns = ["variable", "scenario", "window_id", "model", "value"]
    parts = []
    if len(windows) >= 2:
        selected = annual_changes(models)
        for _, group in selected.loc[selected.window_id.isin(windows)].groupby(
            ["variable", "scenario"]
        ):
            common = group.groupby("model").window_id.nunique().eq(len(windows))
            parts.append(group.loc[group.model.isin(common.index[common]), columns])
    return (
        pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    )


def spread_partition(models, changes, scenarios):
    """Balanced two-way sums of squares and a separate pooled within-cell SD."""
    rows = []
    columns = [
        "variable",
        "window_id",
        "model_pct",
        "scenario_pct",
        "interaction_pct",
        "n_models",
        "n_scenarios",
        "models",
        "scenarios",
        "within_sd",
        "replicated_cells",
        "within_df",
    ]
    members = annual_changes(changes.loc[changes.mean_change_eligible])
    for (variable, window), group in annual_changes(models).groupby(
        ["variable", "window_id"]
    ):
        panel = (
            group.pivot(index="model", columns="scenario", values="value")
            .reindex(columns=scenarios)
            .dropna()
        )
        if min(panel.shape) < 2:
            continue
        values = panel.to_numpy()
        if values.min() == values.max():
            continue
        centered = values - values.mean()
        total = np.square(centered).mean()
        model = centered.mean(axis=1, keepdims=True)
        scenario = centered.mean(axis=0, keepdims=True)
        interaction = centered - model - scenario
        sample = members.loc[
            members.variable.eq(variable)
            & members.window_id.eq(window)
            & members.model.isin(panel.index)
            & members.scenario.isin(panel.columns)
        ]
        # A different physics, forcing or initialization method can shift the
        # response. Pool only realization replicates within each such setup.
        setup = sample.member.astype(str).str.extract(
            r"^r\d+(i\d+p\d+f\d+)$", expand=False
        )
        cells = (
            sample.groupby(["model", "scenario", setup])
            .value.agg(["count", "var"])
            .dropna()
        )
        df = cells["count"] - 1
        within_sd = np.sqrt((cells["var"] * df).sum() / df.sum()) if len(df) else np.nan
        rows.append(
            [
                variable,
                window,
                *[
                    100 * np.square(x).mean() / total
                    for x in (model, scenario, interaction)
                ],
                *panel.shape,
                json.dumps(list(panel.index)),
                json.dumps(list(panel.columns)),
                within_sd,
                len(df),
                df.sum(),
            ]
        )
    return pd.DataFrame(rows, columns=columns)


def water_balance(changes):
    """Difference of mean annual integrals on member-specific paired years."""
    keys = ["model", "scenario", "window_id", "member"]
    rows = changes.loc[
        changes.period.eq("annual")
        & changes.statistic.eq("mean")
        & changes.quantity.eq("change")
        & changes.mean_change_eligible
    ]
    pet = rows.loc[rows.variable.eq("pet") & rows.units.isin(["mm", "mm/year"])]
    parts = [pet[[*keys, "variable", "value"]]]
    paired = pet.merge(
        rows.loc[rows.variable.eq("precip")],
        on=keys,
        suffixes=("_pet", "_p"),
        validate="one_to_one",
    )
    balances = []
    for row in paired.to_dict("records"):
        means = []
        for period in ("reference", "future"):
            totals = [
                pd.Series(
                    json.loads(row[f"{period}_integrals_{v}"]),
                    index=json.loads(row[f"{period}_years_{v}"]),
                    dtype=float,
                )
                for v in ("p", "pet")
            ]
            means.append((totals[0] - totals[1]).mean())
        balances.append(means[1] - means[0])
    if balances:
        parts.append(paired[keys].assign(variable="p_minus_pet", value=balances))
    data = pd.concat(parts).dropna(subset=["value"])
    return data.groupby(
        ["model", "scenario", "window_id", "variable"], as_index=False
    ).value.mean()


def running_mean(anomalies):
    keys = ["model", "scenario", "variable"]
    columns = [*keys, "year", "value"]
    parts = []
    rows = anomalies.loc[anomalies.variable.isin(["precip", "temp"])]
    for _, group in rows.groupby([*keys, "member"]):
        group = group.sort_values("year")
        complete = group.year.diff(19).eq(19)
        means = group.anomaly.rolling(20, min_periods=20).mean().where(complete)
        parts.append(group.assign(value=means)[columns].dropna(subset=["value"]))
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts).groupby([*keys, "year"], as_index=False).value.mean()


def prepare(tables, windows):
    models, changes = tables["model_changes"], tables["changes"]
    scenarios = sorted(set(tables["coverage"].scenario.dropna()) - {"historical"})
    return {
        "horizon_summary": horizon_summary(models, windows),
        "spread_partition": spread_partition(models, changes, scenarios),
        "water_balance": water_balance(changes),
        "running_mean": running_mean(tables["member_anomalies"]),
    }
