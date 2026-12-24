# Baseline comparison for weathergenr 3.0.0

Compared on 2026-12-24: the manifest recorded on 2026-11-29 and a fresh all-five baseline run from commit `e1dd5107` with weathergenr 3.0.0. The run finished with exit 0 in 1:30 hours. `check_baseline.py check` reported five moved targets out of seven, reviewed here before the baseline was recorded again.

The old manifest was made with weathergenr 2.1.0. The indicator differences are therefore the sum of every update from 2.1.0 to 3.0.0, and of other changes on `main` since then. They do not measure the effect of 3.0.0 alone.

## Targets that do not depend on the generator

| Target | Finding | Cause |
|---|---|---|
| WF1 discharge | All 6209 shared days are identical (maximum difference 0). One day is added, 2017-01-01 | `a681de00` (2026-11-30) simulates the last day of the run period |
| WF1 and WF2 run records | One new key, `climate.forcing_name`, and a renamed copy of the observations file. All other differences are the path of the checkout | Changes to forcing sets and configuration capture on `main` after 2026-11-29 |
| WF2 change factors, annual and monthly | No difference | |

## Indicators

Mean over the 14 scenario runs, in m3/s, at the basin outlet (location 1010):

| Indicator | Old | New |
|---|---|---|
| Annual mean flow | 10.4 | 10.7 |
| Mean annual maximum | 47.5 | 52.6 |
| Wettest month mean | 23.0 | 22.3 |
| Driest month mean | 0.012 | 0.058 |
| Mean annual 7-day minimum | 0.0020 | 0.0052 |

The check reports relative moves of up to 36 times. They occur in the driest-month flow, where the values are close to zero.

## Generated weather

Unperturbed realizations over the full series, basin average:

| Statistic | Historical | 2.1.0 | 3.0.0 |
|---|---|---|---|
| Annual precipitation, mm | 2722 | 2665, 2670 | 2710, 2719 |
| Standard deviation between years, mm | 264 | 2.4, 1.8 | 273, 238 |
| Wettest day, mm | 117 | 75, 77 | 117, 79 |
| Longest dry spell, days | 43 | 27, 29 | 39, 32 |

The retained series of 2.1.0 had almost no variability between years. The current series are closer to the historical record; the second one still has a lower wettest day and a shorter longest dry spell.

## Not established

Whether the lower floods and low flows of 3.0.0 against 2.2.2 in the rapid comparison are only sampling. Two realizations cannot show it.
