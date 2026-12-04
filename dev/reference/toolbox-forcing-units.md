# Forcing unit admission

Last updated: 2026-12-01

Use this reference when changing historical climate catalogs or interpreting extracted forcing. The admission
rule is implemented by
[`resolved_unit_interpretation`](../../blueearth_cst/climate_analysis/prepare_climate_data_catalog.py)
and the shared [`forcing_data`](../../blueearth_cst/shared/forcing_data.py) admission functions.
Checks live in [`test_prepare_climate_data_catalog.py`](../../tests/test_prepare_climate_data_catalog.py)
and [`test_forcing_data.py`](../../tests/test_forcing_data.py).

## Reviewed variables

The daily conversion checks cover `precip`, `temp`, `temp_min`, `temp_max`, `press_msl`, `kin`, and `kout`
after renaming. They compare the catalog adapter's renames and conversions with the expected definitions.
They reject a missing or changed reviewed conversion, an extra conversion affecting a reviewed variable, or
another native variable renamed onto a reviewed name. Descriptions of unconsumed variables are allowed;
catalog shape alone does not establish scientific compatibility.

The conversions put temperature, pressure, and radiation into the units expected by historical extraction;
precipitation is not scaled. The owning code defines the exact arithmetic, renames, and binding revision.
Check that arithmetic when changing sources: source attributes alone do not establish the units of values
after extraction.

CHIRPS (`chirps` or `chirps_global`) uses an exact precipitation adapter check for the reviewed rename and
one-day time alignment, with an empty `unit_mult` map: precipitation must not be scaled. It takes six other
reviewed variables from the ERA5 extraction path, whose adapter must pass the daily binding check. The
general binding's allowance for surplus variables does not loosen the CHIRPS precipitation and time check.

## Configurable recipes

Non-default extraction records admission evidence per role (precipitation, companion and supplied PET),
including the source and consumed variables. Roles may share a catalog entry without overwriting evidence.
The reviewed ERA5 binding is recognized by its arithmetic, independently of the entry name. Its definition
is shared by historical and generation admission.

The other admitted profile is canonical daily input with no numerical conversion on the consumed variables.
It requires actual post-adapter `units`/`unit` attributes consistent with mm/day, degC, hPa and W/m2, as
applicable. Conflicting labels fail; values are never interpreted from their magnitudes. Catalog
`metadata.time_label: interval_end` explicitly declares daily intervals ending at their midnight timestamp.
Contiguous midnight timestamps alone cannot establish that meaning. This profile is a mechanism checked
with controlled fixtures, not qualification of a new public dataset or a new conversion profile.
Supplied PET may use HydroMT's native `mm` label for an interval-end daily total, numerically equivalent
to mm/day on the required one-day axis. Subdaily and multi-day accumulations fail the daily-axis check.

Recipe extraction intersects actual daily source coverage, rejects gaps and unsupported calendars, and
requires finite fields over the basin. Supplied PET must also be nonnegative; legitimate missing cells
outside the required domain are allowed. Its source must represent reference PET. Validation runs before
HydroMT's PET preparation can replace missing values with zero. The extraction fingerprint and role evidence
travel in the netCDF; preparation-only settings remain outside those bytes and the generator seed inputs.
See [configuration](../../docs/technical-manual/configuration.md) for the public recipe keys.

A project-catalog precipitation source used for forcing takes the recipe route even with default settings. A comparison-only WF0 store reads its native precipitation. The same canonical daily profile admits declared alternative precipitation, temperature and supplied PET inputs by the variables their role consumes. Reviewed companion profiles such as ERA5 retain their existing conversions. Composition checks comparison candidate declarations, and extraction checks the data and the active readers for all roles.

## Time labels

Daily stores, forcing and model outputs carry `interval_end` stamps: the value stamped 2006-01-02 describes 2006-01-01. [`interval_end.py`](../../blueearth_cst/shared/interval_end.py) is the only Python translation between stamps and calendar days; `described_days` in [`member_helpers.R`](../../blueearth_cst/weathergen/member_helpers.R) is its R counterpart. Extraction reads a window of days through `window_stamps`, from the day after its first day through the day after its last, so it reaches one source day past the window and every requested day is present; [`test_interval_end.py`](../../tests/test_interval_end.py) and the read-range cases in [`test_extract_historical_climate.py`](../../tests/test_extract_historical_climate.py) pin this. The minimum record length (`snake_utils.meets_min_historical_years`) counts inclusive days, and a store's stamps are compared as the days they describe.

Code that bins days into months or years applies `described_days` where it reads the stamps: WF0's `daily_series` and its subbasin, annual-anomaly, map-field and source-summary readers, the climate-index loader `qualified_source_data`, the station and rain-gauge comparisons, and WF1's forcing figures, evaluation figures (`plot_results`) and Budyko reduction. WF1 simulates every window day: `run_time_bounds` sets the Wflow state time to the first day and `endtime` to the stamp ending the last day. One run therefore reports one period in all of them, WF1 apart from its warm-up year. WF3's stochastic generator (`generate_weather.R`) maps the store's stamps to described days once, after the read, so weathergenr keeps every complete window year and `resampled_dates.csv` lists described days; the realizations keep their own date axis from `start_year`. [`test_weathergen_member_helpers.py`](../../tests/test_weathergen_member_helpers.py) pins the 16-year case. The delta-change path uses described days for coverage and monthly factors, retaining interval-end stamps in the published series. The WF4 indicator methods declare the opposite on purpose: they bin stamps directly (`indicator_registry._TEMPORAL`), and the WF1 historical indicators and historical comparison follow them so the two stay comparable.

## Store admission

Every historical climate store, extracted or sliced from a covering store, passes `admit_historical` in [`data_admission.py`](../../blueearth_cst/shared/data_admission.py) before it is published. It applies the checks above to the stored result: the forcing set's required variables, geographic 1-D monotonic axes, a contiguous daily midnight axis, each role's unit profile from the current catalog bindings with labels checked for identity-arithmetic profiles, coverage of the requested cells and window, finite values (and nonnegative supplied PET) over every cell the current basin touches, and `HISTORICAL_BOUNDS`. These bounds are plausibility guards: they lie outward of observed records and catch unconverted units, not unusual climate. A consistency check refuses any year in which `temp_min` exceeds `temp_max` on more than `TEMPERATURE_ORDER_TOLERANCE` (1 %) of the basin cell-days; years are those of the days the stamps describe. The refusal names the temperature source, the years with their shares and, when the catalog uri has a `{year}` field, the source files. Genuine daily extremes never invert, and extraction treats both variables alike; the tolerance absorbs float noise only. The check refuses swapped source years and never repairs them: the ERA5 P-drive file for 2022 swaps the two variables, so a window that reaches 2022 fails until the source is fixed. Comparison-only precipitation stores skip the completeness check. Since this check also covers the default ERA5 and CHIRPS routes, a store with missing values over the basin now fails instead of reaching the weather generator. [`test_data_admission.py`](../../tests/test_data_admission.py) names one failure per check.

## Provenance and verification

The bundled E-OBS v31.0e readers qualify rainfall and the Makkink companion by role. This adds the E-OBS variant deferred by [P3-2a, §5.2](../records/milestones/p32a/climate-analysis-design.md). The readers map daily rainfall, mean and extreme temperatures, sea-level pressure and incoming shortwave radiation into the extraction fields with identity value arithmetic. HydroMT shifts the decoded dates forward one day to the extraction's midnight interval-end labels. The store checks the input units and records the release-specific profile. The radiation grid is a colocated subset of the rainfall and temperature grid, so an E-OBS companion has a narrower domain than E-OBS rainfall.

The returned `UnitInterpretation` records the binding revision, interpreted units, selected precipitation
source, catalog paths and SHA-256 hashes, and extraction-module hash. Its evidence field also contains fixed
historical path strings; keep those serialized provenance values stable when moving documentation. The
current admission rule is the code linked above, not the historical label in that field.

Use the admission and rejection cases in the linked test file for catalog changes. For changes that can alter
forcing values, follow the [validation ladder](dev-validation.md).
