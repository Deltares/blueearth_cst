"""The one translation between ``interval_end`` stamps and calendar days."""

import numpy as np
import pandas as pd

from blueearth_cst.shared.interval_end import (
    described_days,
    run_time_bounds,
    window_stamps,
)


def test_a_stamp_describes_the_day_before_it_and_keeps_the_index_name():
    stamps = pd.DatetimeIndex(["2006-01-02", "2007-01-01"], name="time")
    days = described_days(stamps)
    assert list(days) == [pd.Timestamp("2006-01-01"), pd.Timestamp("2006-12-31")]
    assert days.name == "time"
    # The year a stamp is binned into is its day's year, not its own.
    assert list(days.year) == [2006, 2006]


def test_described_days_accepts_a_datetime64_array():
    values = np.array(["2022-01-01"], dtype="datetime64[ns]")
    assert described_days(values)[0] == pd.Timestamp("2021-12-31")


def test_a_window_of_days_is_read_through_the_stamp_after_its_last_day():
    """2006..2021 needs the stamp 2022-01-01, which ends 2021-12-31."""
    first, last = window_stamps("2006-01-01T00:00:00", "2021-12-31T00:00:00")
    assert (first, last) == (pd.Timestamp("2006-01-02"), pd.Timestamp("2022-01-01"))
    assert list(described_days([first, last])) == [
        pd.Timestamp("2006-01-01"),
        pd.Timestamp("2021-12-31"),
    ]


def test_a_run_starts_at_its_state_time_and_ends_at_its_last_days_stamp():
    """Wflow's first update (state time + 1 day) describes the first day, and
    the endtime stamp describes the last, so 2006..2021 is simulated whole."""
    assert run_time_bounds("2006-01-01", "2021-12-31T00:00:00") == (
        "2006-01-01T00:00:00",
        "2022-01-01T00:00:00",
    )
