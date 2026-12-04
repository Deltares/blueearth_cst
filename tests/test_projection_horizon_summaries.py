import numpy as np
import pandas as pd
import pytest

from blueearth_cst.projections import horizon_summaries as summaries


def test_partition_balances_models_and_separates_member_sd():
    rows = []
    for model, scenario, value in [
        ("A", "low", 1),
        ("B", "low", 3),
        ("A", "high", 5),
        ("B", "high", 7),
        ("C", "high", 90),
    ]:
        rows.append(
            dict(
                model=model,
                scenario=scenario,
                window_id="near",
                variable="temp",
                value=value,
                period="annual",
                statistic="mean",
                quantity="change",
            )
        )
    models = pd.DataFrame(rows)
    members = pd.concat(
        [
            models.assign(
                value=models.value + d, member=f"r{i}i1p1f1", mean_change_eligible=True
            )
            for i, d in enumerate([-1, 1], start=1)
        ]
    )
    result = summaries.spread_partition(models, members, ["low", "high"]).iloc[0]
    np.testing.assert_allclose(
        [result.model_pct, result.scenario_pct, result.interaction_pct], [20, 80, 0]
    )
    assert result.within_sd == pytest.approx(np.sqrt(2))
    assert result.n_models == 2 and result.replicated_cells == 4
    changing_physics = members.replace({"r2i1p1f1": "r1i1p2f1"})
    assert (
        summaries.spread_partition(models, changing_physics, ["low", "high"])
        .within_sd.isna()
        .all()
    )
