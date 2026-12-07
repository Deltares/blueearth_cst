# Data catalogs, staging and caches

Last updated: 2026-12-07

Use this reference when changing a tracked data catalog, the tools that generate or stage catalog data, or
the project caches that hold extracted historical climate and CMIP6 series. The
[data catalog guide](../../docs/technical-manual/data-catalogs-and-access.md) explains catalog selection to
users, and the [forcing-unit reference](toolbox-forcing-units.md) owns forcing admission. The local
staging recipe lives in
[environment maintenance](../../dev/scripts/environment-notes.md#local-data-staging-p-drive-bypass).

## Tracked catalogs

Register every dataset in a catalog under [`config/catalogs/`](../../config/catalogs) and pass it to
HydroMT through `project.catalog` (`-d`); Snakefiles and modules do not hardcode data paths. The header of
each file states its origin. Later catalogs override same-named entries, so list order matters.

- **`deltares_data_pdrive.yml`:** HydroMT's `deltares_data` v1.2.0 catalog, vendored verbatim with the
  P-drive root; every tracked seed uses it, including the Linux seed. Change it only by re-vendoring.
- **`deltares_data.yml`:** the same datasets under a local archive root, for users with a local copy.
- **`deltares_data_linux.yml`:** an older-schema catalog with a Linux root; no tracked seed uses it.
- **`deltares_data_staged.yml`:** generated overlay of the staged entries; see [Staging](#staging).
- **`deltares_era5_daily_zarr.yml`:** ERA5 daily Zarr override loaded after the base catalog; a development
  aid outside the user-facing catalog inventory. The rapid seed lists the P-drive catalog, the staged
  overlay and this override, in that order.
- **`cmip6_data.yml`, `cmip6_store_index.json`:** generated together by
  [`generate_cmip6_catalog.py`](../../dev/scripts/generate_cmip6_catalog.py) from one live `gs://cmip6`
  crawl. The catalog has one entry per model and scenario with that model's existing members; the index
  records each source's grid label and version. Both carry the same `crawled_on`, which a consumer checks.
  Never hand-edit them; [`test_generate_cmip6_catalog.py`](../../tests/test_generate_cmip6_catalog.py)
  covers the generator.
- **`archive/`:** catalogs used only by archived configurations; not live.

The [CMIP6 source reference](wf2-cmip6-source-readability.md) owns CMIP6 grid and version handling.

Experiment reservations record each catalog's parsed YAML and resolved root
([`catalog_identity.py`](../../blueearth_cst/experiment/catalog_identity.py)): explicit `meta.root`, else the
first existing `meta.roots` candidate, else the catalog's directory. A newly available preferred root can
therefore refuse an existing experiment without any YAML change.

## Staging

Staging tools are developer commands under `dev/scripts/staging/`. Use them to prepare inputs before running a workflow.

- [`stage_data.py`](../../dev/scripts/staging/stage_data.py) mirrors a bounding-box subset of a remote HydroMT root
  to a local root with the same relative paths, configured by `stage_data.yml`. It skips files already
  present and removes a failed partial output. Each staged climate dataset (`zarr`, `netcdf`, `netcdf_glob`)
  carries a coverage record ([`stage_coverage.py`](../../blueearth_cst/shared/stage_coverage.py)): what was requested,
  each variable's staged span, the staged grid's outer cell edges, the upstream time extent when staging read it, and
  missing glob years. Staging marks the record `in_progress` before it changes the dataset and writes it complete
  last. `--record-only` writes records for data staged earlier from the staged files alone, without the source root.
  Every source read in source extraction checks the record of the dataset it opens: a dataset still `in_progress` is
  refused, and so is a request a restage would serve better (a variable, dates or cells upstream holds but staging
  left out), naming each deficit. Dates count only where the record knows the upstream extent, so a source that holds
  less than the window upstream is still narrowed with a warning. A dataset without a record reads as before.
- [`write_staged_catalog.py`](../../dev/scripts/staging/write_staged_catalog.py) regenerates
  `deltares_data_staged.yml` from the vendored catalog and `stage_data.yml`: staged entries, with the local
  mirror as the first root and the P drive as fallback. Run it after changing either input;
  [`test_staged_catalog.py`](../../tests/test_staged_catalog.py) fails when the committed overlay is stale.
- [`stage_cmip6.py`](../../dev/scripts/staging/stage_cmip6.py) writes CMIP6 slices for one region through WF2's own
  `fetch_gcm_raw.fetch_raw_slice`, stamped with the same raw digest and cell record. Placed in a project's WF2 `raw/`
  directory, or in a reuse source, they serve every region whose native cells lie inside the staged ones.

## Catalog stacking

Launches stage each project catalog as a content-addressed copy under `config/_engine/execution_configs/_shared/` (`workflow_archive_launch.stage_shared_dependency`, also used by WF3's generation plan). A catalog with relative `uri`s and no root is staged with `meta.root` set to its authored folder (`anchored_catalog_bytes`), so its locators and recorded bindings equal the authored file's. Catalogs that already resolve stage byte-identically, so their execution paths do not change, and a relative root is refused. A WF0–WF2 dry run stages nothing; it plans against the execution config an earlier launch staged for the same configuration and dependency bytes (`dry_run_execution_config`), so its catalog paths and rerun verdicts match a real run's, and against the authored config when there is none.

Each catalog entry resolves relative `uri`s against its own catalog's root, whatever the catalog order. `_align_chunks_to_store` in [`extract_historical_climate.py`](../../blueearth_cst/climate_analysis/extract_historical_climate.py) sets encoded-chunk reads on per-source copies, so it keeps those roots. A source stored one day per chunk, such as CHIRPS, is read again in 365-day time chunks with its encoded spatial chunks (`_group_day_chunks`). On the staged Gabon-Ntoum CHIRPS for 1981–2021 this cut extraction from 315–331 s to 3.6–3.9 s with identical decoded output. Remote reads of day-chunked sources take the same path but have not been benchmarked. Avoid `DataCatalog.to_dict()`/`from_dict()` for rebuilding a stack: the round trip resolves every relative `uri` against the last catalog's root.

## Project caches

Two caches persist inside a project and are reused across workflows and runs. Neither can silently feed
stale content into a product, so pruning them is disk hygiene and an explicit owner action.

**Historical climate store** — `models/hydrology/source_forcing/<source>_<start>_<end>[_<forcing set>][_external]/` (before t069, `data/climate/historical/`; [`layout_paths.historical_store_key`](../../blueearth_cst/shared/layout_paths.py)).
`historical_window_bounds` in [`wf3_science.py`](../../blueearth_cst/shared/wf3_science.py) parses the
climate window, and `snake_utils.validate_historical_window` enforces `constraints.min_historical_years`.
`climate_store_rule` in the same module is the single producer
contract, declared by WF1 and WF3, so whichever workflow runs first extracts and the others reuse the store.

**Analysis extract** — `data/climate/analysis/<source>_<start>_<end>/` (`analysis_store_rule`, t069). WF0 extracts each declared dataset there with the same job: the source's own variables on its native grid, with no recipe, companion source, prepared store or `MIN_HISTORICAL_YEARS` floor, so a CHIRPS analysis reads no ERA5. WF0 keeps its diagnostics and `source_comparison/` beside these extracts, and the shared `map_reference.json` sits in the root's `_engine/`. WF1 (rule 1.03b) and WF3 (rule 3.01b) declare the same extracts. Extracts keep the source's coordinate precision (`native_coordinates`, recorded as `coordinates: native`); forcing stores cast to `float32`. `run_store_job` searches only the job's own root, in the project and in reuse sources, so an analysis extract never serves forcing and the reverse.

**Forcing from extracts** — a forcing store on the default extraction route declares the source extracts it is prepared from as `extract_<source>` inputs (`source_extract_inputs`): the source itself and ERA5 for a precipitation-only source. The job points those catalog entries at the extract files with no adapter (`_read_from_extracts`), so renames, unit conversions and the CHIRPS time shift are not applied twice, and keeps each entry's `metadata`. Static fields (hydrography DEM, `era5_orography`) are still read from the catalog. The ERA5 extract must cover the precipitation cells, or the job names the shortfall. The result equals a dataset read; on Gabon-Ntoum a CHIRPS forcing store builds from its extracts in about 1 s. A changed recipe, an E-OBS recipe and a prepared store still read their datasets or `prepared_store_dir`. Extract coordinates must keep the source's precision: CHIRPS cell centres can lie exactly on ERA5 cell edges, where a `float32` grid picks a different ERA5 cell. Pre-t069 WF0 products under `historical/` are reported by `prune_climate_store.py`.

The forcing-store and analysis-extract jobs are the same. Each declaration flags the outputs `update()` (`rule_outputs`), so Snakemake keeps a store when it reschedules the job. Both writers run `run_store_job` in [`extract_historical_climate.py`](../../blueearth_cst/climate_analysis/extract_historical_climate.py): it slices a covering store (its own, the project's other stores of the source, then the reuse sources; a forcing store also searches the pre-t069 `data/climate/historical/` folder, so a retained project's store is sliced into place rather than read again) and extracts only when none serves, admitting either result through `admit_historical` ([forcing-unit admission](toolbox-forcing-units.md#store-admission)), writing replacements beside their targets and moving them into place. A script edit, or a region change inside the stored cells, therefore opens no catalog source. Snakemake 9.6.2 failed-job cleanup deletes `update()` outputs, so `data_reuse.candidate_stores` first hard-links the job's own store under `<store folder>/_engine/previous/<name>/`; the next job restores it when the readable store is missing or incomplete and the kept one is complete, and `write_store_record` drops the links once the new store is written. Without hard links (another volume, FAT, permissions) the store is unprotected and the job logs one row; nothing is copied. A prepared store's job has no such hook and is cut again from `prepared_store_dir` after a failure. Admission enforces finite forcing over every cell the basin touches on all routes, so a coastal CHIRPS forcing store with missing values over the basin fails instead of reaching the weather generator; this is an accepted limit too.

The output cells are the precipitation-grid cells HydroMT's clip of the region box plus `BUFFER_CELLS` keeps. Companion fields, supplied PET and the averaged hydrography DEM are read over the footprint of those whole cells rather than the region box, so every stored value is independent of the box read; the orography sidecar shares the cell grid and is sliced with the store. [`test_historical_footprints.py`](../../tests/test_historical_footprints.py) checks nested boxes on every extraction route, and [`test_historical_store_job.py`](../../tests/test_historical_store_job.py) counts source reads for covered and uncovered reruns. The directory name is a readable cache key from source, window and, for a changed extraction, the forcing set's name; changing the source or window creates a new store and strands the old one (reported by `prune_climate_store.py`), while changing a forcing set's extraction replaces its store in place and logs the replacement. Stores are found by their record's `clim_source`, never by folder name, and `write_store_record` removes the same forcing set's pre-t055 `<source>_<window>_<fingerprint[:12]>[_external]` folder once its readable store is written. Local-catalog freshness follows the resolved readers for the selected recipe and the shared region. Unused entries, YAML comments, key order and archive paths do not reschedule extraction. Replacing unversioned data behind an unchanged reader and locator is not detected, and `--forcerun` does not re-read it: the rescheduled job slices the store it kept. A [project-catalog precipitation source](toolbox-run-identity.md#external-data-routes) records the size and modification time of its files in the job-time record only, so an edited file still does not reschedule the job; when the job does run (`--forcerun`, or a sibling reusing the store), the kept store no longer matches and the job extracts again. To re-read such data, delete the affected store directories, including those in any reuse source. Snakemake may schedule a one-time refresh for an older store that lacks the new parameters in its recorded job metadata. [`test_climate_store_contract.py`](../../tests/test_climate_store_contract.py) and [`test_climate_store_freshness.py`](../../tests/test_climate_store_freshness.py) cover the shared rules.

**WF2 projection caches** — `data/climate/projections/<clim_project>/`. `raw/` holds remote slices from [`fetch_gcm_raw.py`](../../blueearth_cst/projections/fetch_gcm_raw.py), the only WF2 module that opens the remote store. A slice's `cst_raw_digest` (schema 7) is its acquisition identity: catalog entry, entry identity, members, store pins, acquisition window, `buffer_cells` and variable spec, without the region polygon or the reducer. The slice records its stored native cells in `cst_native_cells` (per axis the end centres and boundary edges: the full grid's midpoints on the irregular-grid clip, the extrapolated edges on a uniform regular read; any other axis is not cuttable) and the polygon it was cut for in `cst_region_fingerprint`.

The fetch rule's outputs are `update()`, and the job tries its own slice, the project's slices of the same series in other ensembles and then the reuse sources' slices before any remote open. A slice serves when its digest matches, it passes `admit_projection_raw` in [`data_admission.py`](../../blueearth_cst/shared/data_admission.py) (variables, unit labels, native 1-D monotonic axes with Gaussian latitudes allowed, time labels and declared calendar, acquisition window, completeness and plausibility over the request cells) and [`native_cells.request_selection`](../../blueearth_cst/projections/native_cells.py) places the request's cells inside the stored ones with the fetch's own selection arithmetic. It is then cut to those cells, re-stamped for the current region and written atomically, so the slice equals a fresh read; a region change inside the stored cells, or a sibling with another polygon, downloads nothing. An enlargement, an edge at a rounding tie and an axis that is not cuttable are fetched. A shrink discards the outer cells, so enlarging again fetches. Schema-6 slices are adopted, without a download, only for the polygon they were cut for, when `legacy_raw_digest` reproduces their digest from the current components; they are recorded as not cuttable. [`test_fetch_raw_reuse.py`](../../tests/test_fetch_raw_reuse.py) counts store opens against a local store read through HydroMT, and [`test_native_cells.py`](../../tests/test_native_cells.py) checks containment on a non-uniform axis.

The series files are reduced from those slices over every stored cell and carry a digest from [`series_identity.py`](../../blueearth_cst/projections/series_identity.py) that covers the raw components, the region polygon by content and the reducer by `kernel_hash`; they record the raw digest in `cst_raw_digest`. The reducer and the gridded diagnostics check the digest and that the slice was cut for the current polygon. `analyze_projections.smk` lists the reducer root functions; `kernel_hash` follows their calls into `blueearth_cst`, hashes behaviour rather than file bytes (comments and docstrings do not count) and folds in `pixi.lock`. The raw digest excludes the reducer, so a reduction change re-reads local slices without downloading. Consumers recompute expected digests and refuse a mismatch ([`test_series_identity.py`](../../tests/test_series_identity.py)).

**Reuse across projects** — [`data_reuse.py`](../../blueearth_cst/shared/data_reuse.py) lets a project take
both caches from sibling projects named by `project.reuse_data_from` or `CST_REUSE_DATA_FROM`; the
[configuration reference](../../docs/technical-manual/configuration.md#data-reuse) states the user contract.
Every historical store writes `_engine/extraction_record.json` (`climate-store-record/3`): the `historical-extraction` method revision, recipe, requested window, native-axis box and the resolved HydroMT bindings of the sources its route reads (`extraction_sources`). A candidate serves a request when its `MATCH_FIELDS` equal the request's, `output_cell_slices` finds the request's output cells on its stored axes (an edge on a cell centre is extracted instead, as HydroMT's rounding there depends on floating-point detail), its time axis covers the window, and the slice passes `admit_historical` over the current region. The region polygon is provenance: the slice is re-stamped with the current region's attributes and the basin mask is rewritten. Bindings include the resolved locator, so stores are shared between trials whose catalogs resolve to the same data location. A `climate-store-record/2` store is reused only through `HISTORICAL_EQUIVALENT_CODES` in `data_reuse.py`: its code must be listed (`a545f352…`, the writer on main `d2bf5835`), the route must be native ERA5 or E-OBS, and the root-free YAML identity it recorded for the source must equal the current catalogs', as the record holds no resolved bindings. Coverage and admission apply as usual, and the adopting job writes a `/3` record; every other `/2` store is extracted again. The listed code is equivalent to method revision 2, so since revision 3 (which reads the stamp ending the window's last day) no `/2` store serves. `write_reused_store` slices the request's `interval_end` stamps, from the day after its first day through the day after its last ([time labels](toolbox-forcing-units.md#time-labels)), as a fresh extraction reads them, with a fresh extraction's encoding, and [`test_data_reuse.py`](../../tests/test_data_reuse.py) pins equal `netcdf_content_sha256`. Keep the sources
out of rule `params` and the record out of the netCDF: either would change rerun decisions or the WF3 seed.
Both pruners report until `--delete` is given:
[`prune_climate_store.py`](../../dev/scripts/prune_climate_store.py) lists stores the current configuration
no longer selects, and [`prune_series_cache.py`](../../dev/scripts/prune_series_cache.py) lists WF2 series
it no longer resolves. The [repository layout](dev-repository-layout.md#task-temporary-material) describes
the other report-only cleanup helpers.
