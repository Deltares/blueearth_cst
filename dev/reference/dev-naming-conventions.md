# Naming conventions

Last updated: 2026-11-18

Naming rules for new identifiers, rules and files in `blueearth_cst`. `MUST`, `SHOULD` and `MAY` have
their usual normative weight.

Existing names may remain until a substantive change needs them. Do not rename only for style. A
contract-surface rename needs a migration note (§7).

Upstream and established BlueEarth contracts keep their prescribed spelling (§6).

## 1. Universal rules

- Use snake_case for variables, functions and modules (MUST). File naming depends on class (§8).
- Lowercase acronyms inside identifiers (MUST): `cmip6_models`, `era5_orography`, `csdms_name`.
- Use `UPPER_SNAKE_CASE` only for true constants: fixed, non-config-derived values or lookup tables
  never reassigned or mutated at runtime (MUST). Config-derived settings stay lowercase.
- Verbs for functions, nouns for variables and data (SHOULD).

## 2. Per language

**Python:** PEP 8 snake_case variables, functions and modules; PascalCase classes; uppercase true constants.

**R:** snake_case, not `dot.case`; verb-noun functions such as `read_climate_data`.

**Snakemake:** snake_case rule names (MUST); action rules use `verb_noun` (SHOULD). Non-action targets
such as `rule all` may use a noun. See [rule names](toolbox-workflow-map.md#rule-names).

**YAML:** follow the consuming contract, including for generated files:

- BlueEarth-owned config sections `project`, `basin`, `climate`, `model` and `workflows.<name>` use
  snake_case keys and lowercase booleans `true` / `false` for new keys. Existing uppercase booleans remain.
- YAML under an upstream schema preserves its spelling (MUST), including weathergenr
  (`warm.signif.level`), HydroMT and Wflow parameter names, and HydroMT data catalogs.

## 3. Path-identifier suffix (`_path` canonical)

Use `_path` for a file-path string: `region_path`, `forcing_path`, `csv_path` (MUST). Existing `_fn`,
`_fid` and `_file` names may remain; do not introduce them or rename them without a migration note.

## 4. Snakemake wildcards (stable vocabulary)

Cross-Snakefile wildcards MUST use this vocabulary. Update it when adding one.

| Wildcard | Status | Meaning |
| --- | --- | --- |
| `model` | active | climate model id (CMIP6 model name) |
| `scenario` | active | climate scenario (`historical`, `ssp245`, …) |
| `horizon` | active | future horizon name (`near`, `far`) |
| `rlz_num` | active | weather realization number (`1..rlz_count`) |
| `st_num` | active | stress-test combination: `1..stress_test_count` perturbed; `0` is the reserved unperturbed baseline (`st_0`), also run through Wflow |
| `member` | reserved (CMIP ensemble) | ensemble member id (`r1i1p1f1`, …). Config-only today; becomes a wildcard if per-member rules are added |

Filename and catalog-key member tokens use `st_`: `st_<m>.csv` and
`rlz_<n>_st_<m>.{nc,csv,toml,log}`. `st_0` is the baseline; `rlz_` remains the realization token.

Pad member indices from their own counts so lexical order matches run order: `st_01 … st_12` for
12 points, `st_001` above 99, and no padding below 10. `rlz_` and `st_` pad independently.
`snake_utils.index_width` defines width; `member_index_regex` builds `wildcard_constraints` so an
unpadded name raises `MissingRuleException`. Keep that regex anchor-free: Snakemake embeds it in the
whole path regex, where `$` would bind to the path end and void the condition.

WF3 generation rules key files on scenario `run_id`, not `rlz_` or `st_`.
`perturb_climate_realizations` constrains `run_id` to perturbed plan rows, preventing a second producer
of a root.

`cst` also appears in the package name and WF2 netCDF provenance attributes (`cst_calendar`,
`cst_raw_digest`, `cst_source_paths`). These attributes mean “written by CST”; they are not member tokens.

## 5. Suffix vocabulary — path vs. object

A suffix identifies either a filesystem path or a loaded object, never both.

**Paths:** `_dir` for a directory (`project_dir`); `_path` for a file (`region_path`).

**Loaded objects:** `_ds` for xarray Dataset, `_df` for pandas DataFrame, `_gdf` for GeoDataFrame,
and `_cfg` for a parsed config dict. Use `project_cfg`, `shared_cfg` and `my_cfg`; `my_cfg` denotes the
Snakefile's own `workflows.<name>` section. Do not invent a per-workflow variant.

**Extension suffixes** (`_nc`, `_csv`, `_yml`, `_png`) are for Snakemake `input:` and `output:`
labels mirroring a product (`climate_nc`, `st_csv`). New Python code uses `_path` for the string
or an object suffix for loaded data. Existing labels may remain.

**Deprecated path suffixes** (grandfathered; not for new code): `_fn`, `_fid`, `_file` → `_path`.

**`_rule` denotes a shared Snakemake rule definition.** The helper returns a frozen dataclass holding
`script`, `inputs`, `outputs` and `params`; `message`, `log` and `benchmark` stay workflow-local.
Name both function and dataclass accordingly: `region_rule` → `RegionRule`.

Do not spell this `_contract`: this repo reserves "contract" for interchange surfaces
(the engine-interface references and `SPATIAL_CONTRACT_VERSION`).

## 6. Domain identifiers — three tiers

Apply three tiers of domain identifiers. Do not normalize them casually.

**Tier 1 — opaque upstream identifiers. Preserve verbatim; no local rename path, not even a migration note.**

- Wflow/CSDMS names consumed by hydromt_wflow, such as
  `land_surface__evapotranspiration_volume_flux`.
- HydroMT data-catalog *schema* — adapter fields and structure.
- CMIP model IDs (`NOAA-GFDL/GFDL-ESM4`, `INM/INM-CM5-0` — keep hyphens, slashes, mixed case).
- weathergenr R function names.

**Tier 2 — established BlueEarth contracts. Grandfather; rename only with a migration note (§7).**

- User-facing table labels: `BFI`, return-period tokens such as `10yr` / `2yr` inside an indicator name.
- HydroMT catalog *source names* (`era5`, `merit_hydro`,
  `cmip6_<model>_<scenario>_<member>`): BlueEarth lookup keys, distinct from the tier-1 schema.
- User-facing Wflow output *labels* mapped to CSDMS names in `setup_gauges_and_outputs.py`, such as
  `actual evapotranspiration` and `groundwater recharge`.
- Cross-tool scientific variable stems `precip` and `temp`, used by every producer.

Preserve schema aliases at their adaptation seams: CMIP6 `tas`/`pr` are renamed by
`data_adapter.rename`; Wflow `[output.csv]` uses `Q`/`P`; `WFLOW_VARS` displays `precipitation`;
weathergenr uses `temp_delta`/`precip_mean_factor`.

**Tier 3 — new local identifiers.** Follow §1 unless an external schema dictates spelling.

## 7. Rename only with a migration note

Renaming any of these requires a migration note with an old → new mapping, affected consumers and
checks. Keep the note with the change's task or retained development record, following the
[record lifecycle](dev-record-lifecycle.md):

- `rule all` output filenames (baseline manifest contract).
- Snakemake rule identifiers: CLI targets (`snakemake <rule> -s …`, `--forcerun <rule>`) and
  references in docs and comments.
- `rule all` output-table columns: each header is its own tier-2 contract, independent of its filename.
- Checked-in example config keys (user-facing).
- HydroMT data-catalog source names in `config/catalogs/*.yml` (§6 tier 2).
- Test fixture paths read by `tests/conftest.py`, `dev/scripts/check_baseline.py`, or other scripts.

Tier-1 identifiers (§6) are not renameable at all, so they are omitted here.

An internal mapping records the contract change. A user guide is needed only if users must act:

| Class | Location | Required? | Audience |
| --- | --- | --- | --- |
| Internal rename record | With the task or retained development record | Required for every rename listed above | Old → new mapping, consumers and checks |
| User-facing migration guide | Relevant guide under `docs/` | Write when users must act | Existing installs and project folders |

Do not create a user-facing guide when no user action is needed.
Use a descriptive kebab-case name for a new standalone note, such as `migration-figure-names.md`.

Scientific abbreviations such as `T2`, `T10` and `BFI` remain valid in config keys and data labels.
This exception does not extend to generated filenames (§8).

## 8. File naming by class

Different file classes follow different conventions; this guide does not unify them.

| File class | Convention | Examples |
| --- | --- | --- |
| Python modules / R scripts | snake_case | `prepare_climate_data_catalog.py`, `generate_weather.R` |
| Snakemake entry points | `<verb>_<noun>.smk` | `build_model.smk`, `analyze_climate.smk` |
| Markdown planning docs under `dev/` | kebab-case | `naming-conventions-design.md` |
| Standard root-level files | upstream | `CLAUDE.md`, `README.md`, `LICENSE` |
| Config / data / catalog YAML | tool contract | `project_config_rapid.yml`, `deltares_data.yml` |
| Outputs in `project_dir/` | `snake_case`; exemptions below | `q_group_indicators.csv`, `inmaps_run_01.nc` |

Do not rename existing `dev/` docs.

### Generated outputs under `project_dir/`

Locally minted files and directories use lowercase `snake_case`: no hyphens, capitals or spaces.
The two exceptions below preserve upstream names and domain labels.

Adopt one `_engine/` per cohesive output unit, directly beneath that unit's root. A cohesive unit is
a set of products managed and consumed together, such as `data/climate/projections/cmip6/`.
Keep its internal settings, analysis records and machine plot manifests in that single `_engine/`;
do not create additional `_engine/` folders beneath its `analysis/` or `plots/` directories.
This rule does not imply one project-wide `_engine/`: independently managed output units retain
their own engine directory. Document the base directory used to resolve relative paths in each record.

**No digests in names outside `_engine/`.** Hashes, digests and fingerprints never appear in a file or
directory name outside an `_engine/` folder. Name a user-facing path by readable identity (source,
window, forcing set, station or location ID), reduced to `snake_case`, and keep any digest that
distinguishes or verifies it in the unit's `_engine/` record. When readable names would collide, raise
an error naming the colliding inputs, or count (`__2`, `-2`) where the names carry no identity; never
fall back to a digest. Content-addressed caches live under `_engine/`. Transient `_parts/` folders that
a log merge consumes are machine state too. Every new feature that mints output names applies this rule.

Three checks enforce it. `layout_paths.require_readable_name` refuses a minted name with a digest-like
token: eight or more hexadecimal characters mixing letters and digits, in any segment before `_engine/`
or `_parts/`, so dates, run numbers and CMIP names never match. Producers call it where they mint names
(historical store keys, orography copies, archived source names). `tests/test_output_names_contract.py`
parses every workflow's DAG for representative configurations and sweeps each declared output, log and
benchmark path. `test_layout_paths.py::test_no_declaration_outside_engine_names_a_digest` refuses any
new layout declaration outside `_engine/` with a digest field; its exception list holds read-only legacy
shapes and the bare-Snakemake WF3 logs, which no readable name identifies (the runner writes
`logs/<execution>/wf3.log`).

A historical store is `<source>_<window>`, plus the forcing set's name when the set changes the source's
extraction and `_external` for a prepared store. One store occupies each name: a changed store replaces
it in place ([run identity](toolbox-run-identity.md#reuse-policy)).

Generated graphics use `plots/`. Readable captions belong to `plots/figure_captions.md`, while
user-facing JSON data and provenance remain with their data products. The
[figure naming guide](../../blueearth_cst/plotting/docs/figure-naming.md) owns shared rules and workflow
profiles. WF2's current names remain in `projection_figures.FIGURE_FILENAMES` until its profile is added.

Machine figure inventories (`figure_titles.json`, `figure_captions.json`) live in the output unit's
`_engine/plots/`, mirroring any family subfolder: `<unit>/plots/locations/` pairs with
`<unit>/_engine/plots/locations/`. `plotting.figure_titles.figure_engine_dir` owns this mapping.
WF2 keeps `stage_b_settings.json` and `analysis_record.json` in `data/climate/projections/cmip6/_engine/`;
its manifest figure paths resolve relative to the sibling `plots/` directory.

1. **Upstream names pass through.** Preserve engine filenames (`wflow_sbm.toml`, `staticmaps.nc`,
   `instates.nc`, `hydromt_data.yml`) and path identifiers such as `NOAA-GFDL/GFDL-ESM4` verbatim.
2. **Config keys and data labels are outside this rule.** Labels such as `BFI` and `T10` keep their
   domain spelling (§7).

This rule applies only to generated output names under `project_dir/`. `dev/` Markdown stays
kebab-case, Python modules snake_case, and standard root files keep their established names.

### Spatial grouping in output paths

Name new spatial groupings by the feature each result represents. This lets readers tell a result for a polygon from a result reported at its outlet, even when both refer to the same part of the river network.

| Name | Use for |
| --- | --- |
| `subbasins` | Results for the delineated, non-overlapping subbasin polygons, keyed by `subbasin_id`. |
| `catchments` | Products representing the full upstream drainage polygons. |
| `locations` | Results indexed by reporting or sampling points, including model outlets and comparisons that include both model locations and gauges. |
| `stations` | Products specific to observation stations, such as a rain-gauge inventory. |

The historical climate analysis uses `plots/subbasins/` and `tables/subbasins/` under each source for polygon summaries. Under `source_comparison/`, `plots/locations/` and `tables/locations/` report point comparisons, including native-cell climate samples at declared locations and gauge-only sites. See the [historical climate outputs](../../docs/technical-manual/workflow-analyze-climate.md) and [spatial identities](toolbox-spatial-foundation.md#spatial-identities-and-controls).

In model evaluation, `plots/subbasins/` summarizes subbasin areas and `plots/locations/` reports discharge at model points. Historical hydrology comparisons write the reporting-location registry as `tables/locations.csv`. See the [migration notes](pre-release-migration.md#historical-model-evaluation-and-comparison) for earlier paths.

## 8b. Rule naming — `<verb>_<noun>`, verb first, always

Rule naming moved to the [workflow map](toolbox-workflow-map.md#rule-names).

## 9. Rule numbering (`W.NN` reference scheme)

Rule numbering moved to the [workflow map](toolbox-workflow-map.md#rule-numbers).

## 10. Examples

> Illustrative names only; existing identifiers do not need a style-only rename.

| Instead of | Use | Reason |
| --- | --- | --- |
| `config_fn` | `config_path` | Canonical path suffix |
| `stats_nc` (a path) | `stats_path` | Path / object distinction |
| `stats_nc` (a Dataset) | `stats_ds` | Path / object distinction |
| `ST_NUM` | `stress_test_count` | Config-derived setting, not a true constant |
| `RLZ_NUM` | `rlz_count` | Same |
| `st_num2` | `st_num` | Stable wildcard vocabulary |
| `cmip6Models` | `cmip6_models` | Lowercase acronym + snake_case |
| `TRUE` / `FALSE` (BlueEarth YAML) | `true` / `false` | Lowercase YAML booleans |
