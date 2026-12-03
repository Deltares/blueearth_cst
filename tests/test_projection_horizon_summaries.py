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
    far = models.loc[models.model.eq("A")].assign(window_id="far")
    common = summaries.horizon_summary(pd.concat([models, far]), ["near", "far"])
    assert set(common.model) == {"A"}


def test_water_balance_matches_member_and_year_before_averaging():
    base = dict(
        model="A",
        scenario="ssp245",
        member="r1",
        window_id="near",
        period="annual",
        statistic="mean",
        quantity="change",
        mean_change_eligible=True,
    )
    pet = dict(
        base,
        variable="pet",
        value=20,
        units="mm",
        reference_years="[2000,2001]",
        reference_integrals="[100,100]",
        future_years="[2040,2041]",
        future_integrals="[110,130]",
    )
    precip = dict(
        base,
        variable="precip",
        value=0,
        units="mm/day",
        reference_years="[1999,2000]",
        reference_integrals="[900,150]",
        future_years="[2041,2042]",
        future_integrals="[210,800]",
    )
    changes = pd.DataFrame([pet, precip, dict(precip, member="r2")])
    result = summaries.water_balance(changes).set_index("variable")
    assert result.value.to_dict() == {"pet": 20, "p_minus_pet": 30}


def test_running_mean_requires_twenty_consecutive_years_per_member():
    years = np.arange(1980, 2022)
    member = pd.DataFrame(
        dict(
            year=years,
            anomaly=years - 1980,
            model="A",
            member="r1",
            variable="temp",
            scenario="ssp245",
        )
    )
    member = member.loc[member.year.ne(2000)]
    result = summaries.running_mean(member).set_index("year")
    assert result.value.to_dict() == {1999: 9.5, 2020: 30.5, 2021: 31.5}
