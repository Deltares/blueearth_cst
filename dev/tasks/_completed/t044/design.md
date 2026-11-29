# t044 design: permissive data reuse — admit data by checks, not hashes

Status: revision 2, 2026-11-29, after external review (GPT-6.2-astra, high; verdict "redesign"; findings integrated in §7). Owner documents once landed: [run identity](../../../reference/toolbox-run-identity.md) (policy and key tables), [data catalogs and caches](../../../reference/toolbox-data-catalogs-and-caches.md) (cache mechanics), [configuration manual](../../../../docs/technical-manual/configuration.md#data-reuse) (user contract), [forcing units](../../../reference/toolbox-forcing-units.md) and [weather-generator interface](../../../reference/toolbox-weather-generator-interface.md) where their handoffs are touched.

## 1. Problem

Prepared data are reused only when an exact record matches, and several match keys cannot change the produced values:

| Artifact | Key or trigger today | Consequence |
|---|---|---|
| Historical climate store (WF0/WF1/WF3) | `extraction_record.json`: raw import-closure hash (`code`), exact region-polygon hash; rule input `region.geojson`; outputs deleted before a rerun | A plumbing-only commit makes every existing store unreusable across trials; any region change (e.g. adding `bounds`) or a script edit re-reads the sources in full (≈3.5 h ERA5 from the P-drive for the Ruhr). |
| CMIP6 raw slices (WF2) | `cst_raw_digest` includes the polygon content fingerprint | A region change re-downloads every model × scenario × member slice although the slice is a native-grid box. |
| WF3 collection identity | `netcdf-content/1` of the store includes the region label attributes | Identical data and mask under a relabelled region give a new collection. |
| WF0 map reference | whole catalog file bytes | An unrelated catalog edit or a data-root move invalidates it. |
| External processed data | no route | Radar precipitation, bias-adjusted projections, change factors or a store of unknown lineage (t043) cannot be admitted. |

Correction to the first draft: `basin.resolution` is not a region-rule input (`spatial/config.py:251`, `wf3_science.py:351`); the region is delineated on the hydrography grid. A Wflow-resolution change inside a trial already re-extracts nothing. The t043/Ruhr polygon difference comes from t043's `bounds` entry.

## 2. Policy

1. **Keys are what can change values:** the resolved HydroMT bindings of the sources actually read (not raw YAML, which resolves differently under different roots), scientific settings, the producer's hand-bumped method revision, and named key numerical packages.
2. **Everything else is provenance:** code bytes, full lock files, catalog file bytes and roots, polygons, model resolution, trial paths, timestamps, label attributes.
3. **Coverage, not equality:** a cached artifact serves every request whose required input footprint it contains, in space (on the source's own native axes) and in time.
4. **Consumer selections are derived at use:** basin masks, cell weights, station mappings and region labels come from the current polygon whenever the artifact is used.
5. **Slice equals fresh:** every value a consumer reads from a slice equals a fresh extraction of the smaller request. Where an operation's result depends on the read box (DEM averaging), the footprint is defined per output cell so it cannot.
6. **Admission by data contract:** every gridded input passes the contract of its data class before use. A contract cannot certify method equivalence, so toolbox-made artifacts additionally carry a method revision; data of unknown lineage are admitted only as explicitly selected external data.
7. **Expensive producers validate their cache first:** when Snakemake reruns a store or slice producer (script edit, region change), the job checks its existing output and its reuse sources for coverage and returns after cheap local work (slice, re-stamp, mask) without opening remote or catalog sources. Snakemake's rerun triggers stay at their defaults.
8. **Exact where cheap and value-changing:** WF2 series area weights, basin masks and station mappings stay exact.

## 3. Historical climate store

**Output cells and footprints.** A request defines its output cells on the store grid (the precipitation source grid): the cells intersecting the region box plus `BUFFER_CELLS`. Each input is read over the footprint its operation needs for exactly those cells, computed from the output cells, not from the polygon:

| Path | Operation that depends on the read box | Footprint rule |
|---|---|---|
| Native ERA5 / E-OBS single source | none (cell lookup) | output cells |
| Default CHIRPS / CHIRPS-global (ERA5 temp/PET with lapse correction) | fine DEM `reproject_like(method="average")` onto the CHIRPS grid; ERA5 orography nearest-index | DEM over the union of whole output cells (snapped outward to the store grid); ERA5 and its orography over the cells nearest-index maps them to, plus one |
| Mixed recipes (`eobs_rain`, …) | same as above, companion orography currently `geom=companion.raster.box, buffer=2` | as above |
| Direct PET | nearest-index from the PET grid | PET cells mapped, plus one |

With footprints defined per output cell, a store extracted for a larger box holds, for every shared output cell, the same value as a fresh extraction of a smaller box; the orography sidecar is sliced with the store, not copied whole. This changes edge values of DEM-averaged paths today → method-revision bump.

**Reuse decision (inside the job).** Candidates: the project's own existing store (kept by `update()`), other stores of the project (other windows), and `reuse_data_from` sources. A candidate serves the request when: same source/recipe and resolved bindings, same `historical-extraction` method revision, contract pass on the current output cells (§5), stored native axes contain the output cells and footprint-derived extents, stored time axis contains the window under the source's start-label rule (ERA5 yearly first-label offset; existing shorter-actual-coverage policy kept). The job then slices, re-stamps region attributes, rewrites the sidecar slice and writes the mask. Otherwise it extracts. Replacements publish atomically.

**Rules.** The store outputs become `update()` (as WF2 raw and series already are), so Snakemake does not delete a store before the job decides. The region stays an input (needed on fresh projects and for genuine enlargements). The basin mask stays at its path; its writer is shared by `extract_historical_climate.py` and `extract_eobs_store.py`.

**Revision.** New producer `historical-extraction` in `method_revisions.json`, closure from both entry scripts. Revision 1 = current `main` closure; the footprint change is revision 2. `climate-store-record/3` records revision, bindings, stored box and window. `/2` records: no automatic revision (no commit reproduces some codes, e.g. t043's `18d24a1f…`); they can be admitted as external data (§6).

## 4. CMIP6

- Raw-slice acquisition identity drops the polygon fingerprint; containment is a separate check on the stored native axes using the existing cell selection (`fetch_gcm_raw.py:426`), which handles Gaussian latitudes, axis direction, longitude convention, calendar and per-variable grid/version pins. A slice whose stored cells contain the request's cells serves it, sliced in the reducer.
- Series keep the polygon (weights change values); reduction identity unchanged in this task except where it embeds the raw digest. Reducer, spatial diagnostics and `dev/scripts/staging/stage_cmip6.py` move to the new raw identity together.
- The fetch job validates existing local slices for containment before opening the remote store (rule 7).

## 5. Admission contracts

Shared checker module with one function per data class, used by toolbox writers, reuse and external admission. Each returns pass or a named list of failures.

| Check | Historical gridded daily | GCM projection | Change factors (delta) |
|---|---|---|---|
| Variables | recipe's required set | `variables` | requested variables |
| Units | canonical or declared convertible | same + change convention | ratio vs percent declared |
| Grid | geographic CRS, 1-D monotonic axes (regular not required for projections) | native axes incl. Gaussian | the WF2 grid of the matched model |
| Time | daily, continuous, declared label, calendar; source start-label rule | daily/monthly, calendar | 12 months, periods |
| Coverage | output cells + footprints; window | request cells; reference + future periods | models/members/scenarios/periods |
| Completeness | finite values over the current output cells for forcing (stricter than map limits) | per model/scenario/member | dry-reference policy honoured (permitted missing ratios) |
| Plausibility | precip ≥ 0, temp physical, PET ≥ 0 | same | finite, bounded |

A content fingerprint of an admitted external file is recorded for integrity and provenance; it never decides admission.

## 6. External data routes

| Consumer | Route |
|---|---|
| Historical forcing | Project catalog overlay entry selected as `precip_source` (or companion) with a declared `source_profile` (unit profile, time label, role); the historical allowlist (`forcing_recipe.py:369`) admits declared overlay entries. Same extraction path and contract. |
| Existing store of unknown lineage | `climate.forcings.<name>.prepared_store: <path>`: admitted by contract only, labelled external in records and reports, never given a toolbox revision. |
| Projections | `projections_catalog:` pointing at a user catalog, through the projection contract. |
| Delta change | `delta_change.factors_path:` adapter to the existing member/window reader, through the change-factor contract. |

Each route is demonstrated by an independently authored fixture.

## 7. Review integration

| # | Finding | Decision |
|---|---|---|
| 1 | DEM-averaging edge dependence also in default CHIRPS, mixed and direct-PET paths; sidecar copied whole | Accepted → per-output-cell footprints (§3), sliced sidecar, nested-box tests at a DEM gradient and source edge |
| 2 | Padding and an extent-file mtime cannot give stable freshness; resolution is not a region input | Accepted → dropped padding/extent rule; `update()` outputs + in-job coverage decision (§3, rule 7); premise corrected (§1) |
| 3 | External route does not reach WF2 or delta; dry-reference ratios may be missing legitimately | Accepted → per-consumer routes (§6), delta contract honours dry-reference policy |
| 4 | Contract cannot certify method equivalence; E-OBS writer bypasses reuse | Accepted → revision kept for toolbox stores, both writers share admission and pin, unknown lineage only as explicit external data |
| 5 | Regular-grid admission would reject Gaussian CMIP6 grids; digest-with-box changes on hits | Accepted → containment on native axes via existing selection; identity without box (§4) |
| 6 | Dropping `code` from rerun triggers is ineffective (script mtime check precedes it) and unsafe | Accepted → triggers unchanged; expensive producers validate cache first (rule 7) |
| 7 | WF3 content-hash change has wider effects (WF1 uses the same function, single-scheme reader) | Accepted → `netcdf-content/2` scoped to WF3 historical climate, dispatch by stored scheme, seed tests |
| 8 | Raw-YAML identity too broad; WF0 map identity gates reads; observations missing | Accepted → resolved bindings; map reference keyed on bindings, field checks kept; observations in acceptance tests (station identity, units, labels preserved; grid mappings recomputed) |

## 8. Phases and commits

| Phase | Lands | Acceptance |
|---|---|---|
| 0 | Policy and key tables in owner documents; this design | docs build/link check |
| 1a | `historical-extraction` revision pin over both writers; record `/3` with bindings | pin test; record round-trip |
| 1b | Shared admission checker (historical) | unit tests per failure |
| 1c | Per-output-cell footprints and sliced sidecar (revision 2) | nested-box equality per path |
| 1d | `update()` store outputs, in-job coverage reuse from own/sibling stores, shared mask writer | covered region change and script edit: zero source reads; uncovered enlargement: extraction |
| 2 | CMIP6 identity without polygon, native-axis containment, consumers and staging moved | covered region change: zero remote opens; Gaussian-grid fixture |
| 3 | `netcdf-content/2` for WF3 historical climate; WF0 map reference on bindings | seed unchanged across label-only change, changed on mask change |
| 4 | External routes: historical overlay with `source_profile`, `prepared_store`, user projections catalog, delta factors adapter + contracts | independently authored fixture per route; t043 store admitted as external |
| 5 | Observations acceptance cases; audit report of WF1 forcing preparation | tests; report in task folder |
