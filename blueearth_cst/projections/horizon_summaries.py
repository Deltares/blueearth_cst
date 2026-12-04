"""Equal-model summaries of retained WF2 annual basin data."""

import json

import numpy as np
import pandas as pd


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


def prepare(tables):
    scenarios = sorted(set(tables["coverage"].scenario.dropna()) - {"historical"})
    return spread_partition(tables["model_changes"], tables["changes"], scenarios)
