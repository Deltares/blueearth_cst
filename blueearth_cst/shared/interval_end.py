"""Calendar days of ``interval_end`` daily stamps.

Every daily store, forcing file and model output of the toolbox labels a day at
the midnight that ENDS it (``time_label: interval_end``): the value stamped
2006-01-02 describes 2006-01-01. The stamp's own date is therefore the wrong key
for a month or a year, and a window of days needs the stamps one day later.

These two functions are the only translation between the two spaces. Binning
code calls :func:`described_days` on the stamps it reads; extraction calls
:func:`window_stamps` on the days it is asked for. Keeping the shift here, once,
is what lets one run report one effective period in every product.
"""

# NO `from __future__ import annotations`: imported by `script:` modules, whose
# Snakemake preamble displaces the first statement.
import pandas as pd

#: The length of one daily interval, and the offset between a stamp and its day.
ONE_DAY = pd.Timedelta(days=1)


def described_days(stamps) -> pd.DatetimeIndex:
    """The calendar day each ``interval_end`` daily stamp describes (stamp - 1 day).

    Accepts anything ``pandas.DatetimeIndex`` does (an index, a NumPy
    ``datetime64`` array, an xarray ``time`` coordinate's values) and keeps the
    index name.
    """
    index = pd.DatetimeIndex(stamps)
    return (index - ONE_DAY).rename(index.name)


def window_stamps(start, end) -> tuple:
    """The first and last ``interval_end`` stamps describing days ``start..end``.

    Both bounds are inclusive calendar days and are normalised to midnight; the
    result is ``(start + 1 day, end + 1 day)``. Reading a source over this range
    delivers every requested day, including the last one, whose stamp falls on
    the day after the window.
    """
    return (
        pd.Timestamp(start).normalize() + ONE_DAY,
        pd.Timestamp(end).normalize() + ONE_DAY,
    )


def run_time_bounds(start, end) -> tuple:
    """Wflow ``[time]`` ``starttime`` and ``endtime`` simulating days ``start..end``.

    ``starttime`` is the model STATE time: Wflow's first update is one step
    later and describes ``start``. ``endtime`` is the stamp of the last day,
    ``end + 1 day``, so the final day is simulated and its year is complete.
    HydroMT-Wflow's forcing steps read the same ``[time]`` window, so the forcing
    it writes runs to that stamp too. Returned as ISO strings for the TOML.
    """
    return (
        pd.Timestamp(start).normalize().isoformat(),
        window_stamps(start, end)[1].isoformat(),
    )
