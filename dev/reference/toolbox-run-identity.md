# Run identity, reuse, reservations and batching

Last updated: 2026-12-01

Use this reference before changing what identifies a scenario collection, a WF4 simulation, an indicator set or a reusable historical climate store, before editing code inside a producer's pinned closure, and when changing experiment reservation or WF4 batch sizing. The [saved-results guide](../../docs/technical-manual/saved-results.md) explains saved products and reuse to users; the [architecture reference](toolbox-architecture.md) owns workflow boundaries. The modules named below own exact schemas and fields.

## Reuse policy

Prepared data are reused by what can change their values, not by what produced them. The historical climate store, CMIP6 raw slices, the WF3 historical-store content digest and the WF0 map fields follow this policy.

- **Keys** are the resolved HydroMT bindings of the sources actually read (not their raw YAML, which resolves to other data under another root), scientific settings, the producer's hand-bumped method revision and named key numerical packages.
- **Provenance only:** code bytes, full lock files, catalog file bytes and roots as text, region polygons, model resolution, trial paths, timestamps and label attributes are recorded but never decide reuse.
- **Coverage, not equality:** a cached artifact serves every request whose input footprint it contains, in space on the source's own axes and in time. Consumer selections (basin masks, cell weights, station mappings, region labels) are derived from the current polygon at each use.
- **Slice equals fresh:** every value a consumer reads from a slice equals a fresh extraction of the smaller request. Where an operation depends on the box read, such as DEM averaging, the footprint is defined per output cell so that it cannot.
- **Admission by contract:** gridded data pass their data class's contract in [`data_admission.py`](../../blueearth_cst/shared/data_admission.py) before use. A contract cannot show that two methods are equivalent, so toolbox-made artifacts also carry a method revision. Data of unknown lineage enter only through the [external routes](#external-data-routes), by contract alone.
- **Cache first:** an expensive producer that Snakemake reschedules validates its existing output and its reuse sources for coverage and returns after local slicing, without opening a source. Snakemake's rerun triggers keep their defaults.
- **Exact where cheap:** WF2 series area weights, basin masks and station mappings stay exact.
- **Line endings never key:** a digest of checkout text (code, catalogs, templates, plotting style) that decides identity, reuse, staleness or refusal hashes it through `provenance.text_sha256`, which folds CRLF and bare CR to LF; `lock_file_sha256` and the closure fold agree with it. Binary data and toolbox-written outputs keep `file_sha256`. Snakemake rule params that carry code or style digests use the same form, so they rerun on content, not on checkout. The WF4 forcing unit evidence (`forcing_data.extraction_evidence`) records normalized catalog content and the `historical-extraction` revision, never extraction code bytes, and the response-reader revision is normalized; reading saved responses also accepts the same reader code's pre-t058 raw-byte revisions (`response_inventory._readable_revisions`). t058 changed these once without a transition: every `simulation_id` re-keyed, and rules on CRLF checkouts reran once ([migration note](pre-release-migration.md#line-ending-neutral-digests-t058)). The climate-index digest lists earlier code's digests that give equal values (`climate_indices.EQUIVALENT_IMPLEMENTATIONS`). [`test_text_digests.py`](../../tests/test_text_digests.py) classifies every raw file hash and fails on an unlisted one.
- **Readable folders, record keys:** a historical store's folder is `<source>_<window>`, plus the forcing set's name for a changed extraction and `_external` for a prepared store ([`layout_paths.historical_store_key`](../../blueearth_cst/shared/layout_paths.py)). Lookup reads each store's record, never its name, so a store serves every project and forcing set whose record matches. One store occupies each name: a changed recipe, revision or coverage replaces it in place, with one log row; a reuse sibling replaced while it is read refuses the reading job's record (`write_store_record`), so the next run slices the new store under its new record.

| Artifact | Keys | Coverage | Provenance only |
|---|---|---|---|
| Historical climate store (`climate-store-record/3`) | `historical-extraction` revision, source, forcing requirement, extraction fingerprint and the resolved bindings of the sources read | output cells on the stored axes; window | region polygon, code bytes, catalog text |
| CMIP6 raw slice (`cst_raw_digest`, schema 7) | catalog entry, entry identity, members, store pins, acquisition window, `buffer_cells`, variable spec, schema | request's native cells inside the recorded cells (`cst_native_cells`) | region polygon and bounds |
| WF2 series (`cst_series_digest`) | raw components, region polygon by content, `kernel_hash` of the reducer | none: exact | catalog text |
| WF3 collection sources (`generation-sources-identity/4`) | basin cells by bytes; the historical store by `netcdf-content/2`: dimensions and every variable's dtype, raw values and attributes, and the global attributes except the region labels | none: exact | region labels (`region_bbox`, `region_geojson_sha256`, `region_source`), container bytes |
| WF0 map fields and reference (`annual_climatology.nc`, `map_reference.json`) | map `POLICIES` (the hand-bumped revision), settings, content of every input file (store, basin cells, sidecar, catalog DEM), root-free resolved bindings of the catalog entries read (temperature unit evidence, DEM), `KEY_PACKAGES` versions | none: exact | code bytes, qualified environment, catalog file bytes, data root |

`netcdf-content/2` is scoped to the WF3 historical store; WF1 model netCDFs keep `netcdf-content/1`, which hashes every attribute. Readers dispatch on the stored version, and `select_generation_plan` matches a ready `generation-sources-identity/3` collection under its own `/1` scheme (building that candidate only when the project holds one), as a bound reservation does under its plan's version, so existing collections stay reusable; new collections and automatic seeds change once. The map bindings omit the data root because every file read through a catalog is also hashed by content; the store's bindings keep the locator. Map code edits recompute the fields through the rule's declared `preparation_code` and `reference_code` inputs, not through the identity; bump `POLICIES` when a change alters prepared values.

## External data routes

Four routes admit independently processed data. Each runs a contract, labels the result external, and gives the external data no toolbox method revision.

| Route | Key | Contract | Record | Reuse |
|---|---|---|---|---|
| Historical precipitation from a project-catalog entry | `climate.forcings.<name>.precip_source` naming an entry with `metadata.time_label: interval_end` (`config_composition.catalog_sources`) | canonical daily profile in `forcing_data`, then `admit_historical` | `historical-extraction` record (the toolbox extracts and regrids companions) with `external.catalog_sources`; the entry's binding adds `external_files` (size, modification time) | as any store; an edited entry changes the parse-time binding; an edited file changes the job-time record only, so a rerun of the job, or a sibling, extracts again |
| Prepared store | `climate.forcings.<name>.prepared_store_dir` | `admit_prepared_store`: `admit_historical` without catalog entries, plus unit labels; a recorded `forcing_extraction` attribute must equal the set's extraction projection field by field (`recorded_recipe_failures`; `precip_source` only for a precipitation-only store), and a store without one is admitted with a notice row | `method = EXTERNAL_METHOD`, empty bindings, `external` with file checksums | never: method and bindings differ from every toolbox request; its store key ends in `_external` (after the set's name when the recipe changes the extraction), one per source in a case; WF0 compares it when only external sets supply the source; a failed job's store is cut again from `prepared_store_dir` |
| User projection catalog | `projections_catalog` whose text differs from the generated catalog (`fetch_gcm_raw.is_user_catalog`) | `admit_projection_raw` on every fresh slice, plus declared `metadata.calendar`, a monthly step and region containment | the usual raw-slice digest | as any raw slice |
| Change-factor file | `delta_change.factors_path` | `delta_factors.admit_change_factors`; the dry-reference policy in `member_factors` | `external_factors` (path, checksum, capped months) in place of `wf2` | as any delta set, keyed on the file's checksum |

A prepared store is detected by its key, not its contents: a store that carries a schema-2 record with unknown code (the t043 shape) is refused through reuse and admitted only as a prepared store. A user projection catalog is detected by content, not path: the runner stages every catalog as a byte copy, so the staged default stays the toolbox's, while staging and end-to-end local catalogs take the same admission. The contracts check data validity, not equivalence with a toolbox method.

## Four identities

Every producer identity hashes resolved setting values, input content, a hand-bumped **method revision**
and the producer's **key numerical packages**. Code bytes and the full stage environment are recorded with
each product as provenance but never decide reuse.

- **Stochastic collection** — `collection_id`, built in [`generation_plan.py`][generation] through
  `collection_id_v2` (`scenario-collection-intent/4`). Hashes the scenario spec and semantics, the
  `stochastic-collection` method revision, run-ID capacity, generation settings with the resolved seed,
  the scientific source inventory and `GENERATION_KEY_PACKAGES`.
- **Delta-change collection** — `collection_id`, built by `_publish_named` in
  [`delta_scenarios.py`][delta] (`delta-scenario-intent/4`). Hashes the intent without its `provenance`
  record: resolved settings, input file hashes, factor values, the `delta-collection` method revision and
  numerical package versions. The producer's bytes sit in `provenance` and check the retained
  `producer.py` copy.
- **WF4 simulation** — `simulation_id`, built by `_v2_simulation_id` in [`simulation_record.py`][record]
  (`simulation-intent/3`). Hashes the collection ID, revision and selected run IDs, model digest, Wflow
  revision, settings, response request, forcing preparation, the `wf4-simulation` method revision and
  `SIMULATION_KEY_PACKAGES`.
- **Indicator set** — `indicator_set_id`, built by `build_indicator_plan` in
  [`indicator_plan.py`][indicator-plan] (`indicator-request/6`, `indicator-set-identity/6`). Hashes the
  simulation ID, response identity, indicator definition (declarations and the `indicator-set` method
  revision), `INDICATOR_KEY_PACKAGES` with the return-level estimator, run groups, references, water-year
  anchor and return-level validation. One revision covers the engine and every installed set; each
  declaration's `implementation_revision` is that revision.

All digests are SHA-256 of canonical JSON (`collection-canon/1`) from
[`content_identity.py`](../../blueearth_cst/experiment/content_identity.py). The experiment name and the
collection's folder name are not identity inputs. The automatic WF3 seed derives from the method revision
(`generation-seed-material/3`), so it is stable across non-numerical edits.

Earlier schemas (`scenario-collection-intent/3`, `delta-scenario-intent/3`, `simulation-intent/2`,
`indicator-set-identity/5`) hashed code inventories and full environments. They stay readable and
consumable, but are never matched for reuse; continuing such an experiment is refused with the
`--new-experiment` advice.

## Method revisions and pins

The standard local and P-drive catalogs select E-OBS v31.0e by default. The legacy overlay files remain compatible. E-OBS extraction records the release-specific unit profile and retains its role and variable requirements through the recipe contract.

[`method_revisions.json`](../../blueearth_cst/experiment/method_revisions.json) stores, per producer, the
method revision with the code closure it was declared for: the file list, its digest and the last record
(`bump` or `no-numerical-change`, with a reason). `method_revision()` in
[`method_revisions.py`](../../blueearth_cst/experiment/method_revisions.py) is the only way an identity
builder obtains a revision. It recomputes the closure and raises `MethodPinMismatch` naming the changed
files, so WF3 and WF4 stop at start-up on unrecorded code. A run checks only the producers it computes:
indicators-only runs check `indicator-set` alone, so a simulation-code edit does not block them. WF3 and
WF4 also check `historical-extraction`, whose revision their forcing unit evidence records, even when the
store is reused.

After editing code in a closure, record the change in the same commit:

```powershell
python dev/scripts/record_method_pins.py --check
python dev/scripts/record_method_pins.py --producer wf4-simulation --no-numerical-change "log wording"
python dev/scripts/record_method_pins.py --producer wf4-simulation --bump "kinematic-wave option"
```

Bump only when produced values can change; a bump re-keys every identity of that producer in every
project. [`test_method_pins.py`](../../tests/test_method_pins.py) fails until every pin is current.

### Closures

`repository_code_inventory` hashes every file reached from declared entry paths through static
`blueearth_cst` imports, including imports inside functions and package `__init__.py` files. R and Julia
files enter only as explicit entries. CRLF is folded to LF before hashing, so a checkout's line endings
never trip a pin. The pin file is JSON and therefore in no closure.

Each producer owns its entries and an exclusion list of files outside its numerical method (logging,
archiving, configuration composition, the guard itself). Exclusions no longer affect identity; they keep
re-record churn down, so justify one by "not part of the method":

- **Stochastic:** `GENERATION_CODE_ENTRIES` and `GENERATION_INVENTORY_EXCLUDED` in
  [`generation_plan.py`][generation]. The delta producer is excluded; it has its own pin.
- **Delta:** `DELTA_CODE_ENTRIES` and `DELTA_INVENTORY_EXCLUDED` in `method_revisions.py`.
- **Simulation:** `SIMULATION_CODE_ENTRIES` and `SIMULATION_INVENTORY_EXCLUDED` in
  [`simulation_code.py`][simulation-code].
- **Indicators:** `_indicator_code_inventory` in [`indicator_plan.py`][indicator-plan] over every installed
  set.
- **Historical extraction:** `HISTORICAL_CODE_ENTRIES` (both store writers) and `HISTORICAL_INVENTORY_EXCLUDED` in `method_revisions.py`. The revision keys the store record (`climate-store-record/3`) instead of code bytes, so a no-numerical-change edit keeps every store reusable and a bump makes every store re-extract once. Schema-2 stores carry code bytes; only those listed in `HISTORICAL_EQUIVALENT_CODES` in `data_reuse.py`, for the routes a revision left unchanged, are admitted under a revision. Rule construction, console helpers and the identity helpers are excluded: the writers receive resolved settings as rule params.

[`test_module_import_direction.py`](../../tests/test_module_import_direction.py) keeps the console tier out
of all closures, and [`test_weather_plot_identity.py`](../../tests/test_weather_plot_identity.py) keeps
presentation files out of the generator closure. `record_method_pins.py --check` lists each closure's
added, removed and changed files. WF2 series caches carry a separate reducer hash that ignores comments; see
the [caches reference](toolbox-data-catalogs-and-caches.md#project-caches).

## What a changed identity does

- **Collection inputs** (method revision, generation settings, sources, key packages): the new
  `collection_id` finds no ready marker, so WF3 generates and publishes a new collection; a used name gets a
  `-2`, `-3` suffix ([`collection_index.py`][collection-index]). Nothing refuses. A WF4 experiment in
  project-generation mode also carries the generator method revision in its reservation request, so a
  bump refuses continuing that experiment (see [Reservations](#reservations)). Delta collections behave the
  same way.
- **Simulation inputs** (method revision, model, collection, settings, preparation, key packages):
  continuing a completed simulation is refused by `check_simulation_reuse` in
  [`simulation_reuse.py`][simulation-reuse] ("use a new experiment name"); a differing `simulation_id` is
  refused at freeze by `freeze_simulation_v2`. A differing code inventory or non-key package alone is
  provenance and does not refuse.
- **Indicator inputs** (method revision, declarations, key packages, references): a new immutable
  indicator set is published beside the old one; Wflow does not rerun.

A product continued under the same revision keeps its creator's recorded code inventory; the completing
invocation's publication record carries its own `toolbox_identity` (commit and dirty flag). An interrupted
create run resumed after a no-numerical-change edit continues in place; Snakemake may rerun steps whose
code changed. Retained products are never rewritten to match the current code.

## Reservations

[`reservation.py`][reservation] numbers experiments as `<base>_NN` families under
`experiments/_engine/allocation.json`. Writers must hold the project-execution lock for the whole
invocation; preview is advisory. Without a pin, admission continues the family's highest allocation;
`--new-experiment` allocates the next number, `--recover-reservation` completes an interrupted
publication, and indicators-only never allocates. Exact legacy names are admitted unchanged.

[`reservation_request.py`][reservation-request] captures the experiment request before producers run:
selection mode (`project-generation`, `explicit-manifest` or `delta-generation`), the resolved catalog readers relevant to those operations, the generation request and the simulation request. `experiment-request/3` compares ordered catalog inputs through the entries HydroMT selects and their effective dataset locators. Full YAML copies still carry integrity checks in the archive. Older requests are compared by projecting their retained catalog documents and original roots onto the current request's selected names. Once a reservation is bound, an invocation that does not rerun generation or model construction keeps the retained bindings for the sources only those producers read and compares the sources it uses itself. The retained records and their digests remain unchanged.

Delta-generation reservations capture the scenario-generation YAML. The stochastic generator template and basin input files apply to stochastic generation, and basin input files also apply when model construction is enabled.

`compare_request` refuses the first changed field and names it, suggesting the retained inputs or
`--new-experiment`. Unclassified `simulate_system`, `compute` and `build_model` fields are refused, so a new
key must be classified there; see [configuration changes](dev-configuration-changes.md).
[`reservation_context.py`][reservation-context], [`reservation_generation.py`][reservation-generation] and
[`reservation_freeze.py`][reservation-freeze] carry the admitted reservation through WF3 generation and the
WF4 freeze. Tests: [`test_reservation.py`](../../tests/test_reservation.py) and its `test_reservation_*`
siblings. [`allocate.py`](../../blueearth_cst/experiment/allocate.py) is a read-only naming compatibility
layer; it does not create experiments.

## Batching

WF4 runs selected runs in batches, one Julia session per batch, through rule 4.05 in
[`simulate_and_indicators.smk`][wf4-rules]. [`batch_sizing.py`][batch-sizing] decides at parse time:

1. `resolve_batch_plan` chooses Julia threads per batch and batches at once. Precedence is the project's
   `compute` keys, then numeric `advanced_settings.batching` values, then the small- or large-basin
   regime by active cell count. Batches at once is capped by cores per thread and by 80 % of available
   memory at the per-batch estimate.
2. `resolve_batch_size` takes the smallest applicable ceiling: parallelism, optional `batch_size_max`,
   and a disk ceiling that applies only when the whole sweep cannot fit the headroom. The per-run
   footprint is measured from WF1's retained historical forcing; an unavailable estimate removes the disk
   ceiling rather than failing. An explicit `compute.batch_size` wins unclamped, with a warning when its
   estimated peak exceeds the headroom.
3. `split_evenly` splits runs into `ceil(K/B)` consecutive batches whose sizes differ by at most one.

`batch_size_max`, an explicit `batch_size` or the disk ceiling can produce more batches than the plan's
width. Each batch rule therefore takes one unit of the `wflow_batches` resource, whose global limit the
Snakefile registers at parse time as the plan's batches at once (or a lower `--resources` value), so at
most that many batches run whatever `--cores` allows. The limit is saved with the batch decision.

Batch membership can change between attempts. [`batch_staging.py`][batch-staging] therefore stages each
finished run by run ID and reuses it on retry only when its TOML and frozen-simulation digests match.
`batch_sizing.py` is in the simulation closure, so editing it needs a `wf4-simulation` pin record.

[`scripts/calibrate_batching.py`](../../scripts/calibrate_batching.py) times thread and width settings on a
user's basin and prints `compute:` keys; it writes nothing to configuration. Its default widths are 1, 2,
then doubling up to the physical core count, less any above the batch plan's memory limit; width `w` runs
`w` batches of `--members` each.
[`dev/scripts/estimate_batch_makespan.py`](../../dev/scripts/estimate_batch_makespan.py) is the LPT
makespan estimator behind the batching design. Tests: [`test_batch_plan.py`](../../tests/test_batch_plan.py),
[`test_batch_sizing.py`](../../tests/test_batch_sizing.py),
[`test_batch_staging.py`](../../tests/test_batch_staging.py),
[`test_calibrate_batching.py`](../../tests/test_calibrate_batching.py) and
[`test_estimate_batch_makespan.py`](../../tests/test_estimate_batch_makespan.py).

## Verification

Identity and reuse changes are covered by [`test_method_pins.py`](../../tests/test_method_pins.py),
[`test_content_identity.py`](../../tests/test_content_identity.py),
[`test_scenario_collection_v2.py`](../../tests/test_scenario_collection_v2.py),
[`test_simulation_reuse.py`](../../tests/test_simulation_reuse.py),
[`test_indicator_plan_v2.py`](../../tests/test_indicator_plan_v2.py) and
[`test_delta_scenarios.py`](../../tests/test_delta_scenarios.py). Use the
[validation ladder](dev-validation.md) to select checks. A method-revision bump invalidates reuse of
retained runs in every project; state it in the change's task or commit message.

[generation]: ../../blueearth_cst/experiment/generation_plan.py
[delta]: ../../blueearth_cst/experiment/delta_scenarios.py
[record]: ../../blueearth_cst/experiment/simulation_record.py
[simulation-code]: ../../blueearth_cst/experiment/simulation_code.py
[indicator-plan]: ../../blueearth_cst/experiment/indicator_plan.py
[collection-index]: ../../blueearth_cst/experiment/collection_index.py
[simulation-reuse]: ../../blueearth_cst/experiment/simulation_reuse.py
[reservation]: ../../blueearth_cst/experiment/reservation.py
[reservation-request]: ../../blueearth_cst/experiment/reservation_request.py
[reservation-context]: ../../blueearth_cst/experiment/reservation_context.py
[reservation-generation]: ../../blueearth_cst/experiment/reservation_generation.py
[reservation-freeze]: ../../blueearth_cst/experiment/reservation_freeze.py
[wf4-rules]: ../../blueearth_cst/experiment/rules/simulate_and_indicators.smk
[batch-sizing]: ../../blueearth_cst/experiment/batch_sizing.py
[batch-staging]: ../../blueearth_cst/experiment/batch_staging.py
