# t043 brief: admit E-OBS as a precipitation and temperature/PET forcing source

Written 2026-11-27 on `main` at `4a5937b6`. Paths and line numbers were checked at that commit; treat them as starting points.

## Outcome

A project can select its rainfall dataset and its temperature/PET dataset independently through `climate.forcings`, and E-OBS is admitted in both roles. The resulting combinations are:

| Rainfall (`precip_source`) | Temperature/PET (`temp_source`) |
|---|---|
| `era5`, `chirps`, `chirps_global`, `eobs` | `era5`, `eobs` |

Each admitted combination runs end to end: WF0 comparison, WF1 forcing, WF3 generation, and WF4 simulation. A basin outside a dataset's coverage fails at config admission or extraction with a message that names the dataset and its extent. It never fails silently mid-run.

The purpose is European cases, starting with `cst-cases/germany-ruhr/default/`. There, a station-based gridded product (E-OBS, Cornes et al. 2018) is the scientifically preferred alternative to ERA5 for both rainfall and temperature. The user chose this full role-independent option over a rainfall-only E-OBS hybrid.

## Scope and constraints

**Explicit restrictions**

- AGENTS.md *Hard Constraints*: follow HydroMT and hydromt_wflow conventions and their PET implementations verbatim, and never patch a vendored package.
- Owner rule: a new package dependency needs the user's approval. None is expected.
- AGENTS.md *Validation*: numerical claims need independent value checks.
- Existing ERA5 and CHIRPS results must not change. This includes extraction fingerprints, existing v2 identities, generated reader metadata bytes, and method pins for unchanged producers.
- The P3-2a design (`dev/records/milestones/p32a/climate-analysis-design.md` §5.2, ext2-3) excluded E-OBS and deferred "a separate future scoping item". This task is that item. Follow `dev/reference/dev-record-lifecycle.md` to record the scope change; never edit a sealed record.

**Owning documents to read first and update when behaviour changes**

- `dev/reference/toolbox-forcing-units.md`: the admission rules. It already defines per-role admission and a "canonical daily input" profile.
- `dev/reference/toolbox-run-identity.md`: forcing recipe identity and method pins (`dev/scripts/record_method_pins.py`).
- `dev/reference/toolbox-weather-generator-interface.md`: the WF3 generation inputs.
- `dev/reference/dev-configuration-changes.md`: read only if a key is added or renamed. None is expected.
- `docs/technical-manual/configuration.md`: the public recipe keys. Also update the option comments in `config/templates/example-basin/project_config.yml` (`precip_source`, `temp_source`, `orography_source`, `pet.method`) in the same change.

**Inspected likely surfaces**

- `blueearth_cst/shared/forcing_recipe.py`:
  - `SUPPORTED_CLIMATE_SOURCES` (line 16);
  - `normalize_forcing_recipe` (line 347): it already accepts any `temp_pet_source`, requires `orography_source` when that source is not ERA5, and supports `pet.method` `debruin|makkink`;
  - `ForcingRecipe.companion_variables`: De Bruin requires `kout`.
- `blueearth_cst/climate_analysis/source_capabilities.py`: `PRECIP_ONLY_SOURCES`, the intended single owner of the rainfall-only list, which most callers bypass.
- The literal `{"chirps", "chirps_global"}` appears in about 20 places (found with `rg -n 'chirps_global' blueearth_cst *.smk`):
  - `climate_analysis/`: `extract_historical_climate.py`, `prepare_climate_data_catalog.py` (line 50, the default-recipe "hybrid" branch), `diagnostic_*.py` and `plot_*.py` labels;
  - `experiment/generation_sources.py` (line 32);
  - `model/add_climate_forcing.py`, `model/plot_results.py`;
  - `shared/forcing_data.py`, `shared/map_preparation.py`, `shared/map_reference.py`, `shared/map_frames.py`, `shared/plot_colors.py`, `plotting/fundamentals.py`;
  - `analyze_climate.smk` (line 234) and `build_model.smk` (line 481).
- Catalogs: `config/catalogs/deltares_data_pdrive.yml` and `config/catalogs/deltares_data.yml` both define `eobs` and `eobs_orography`. Keep them consistent.
- Tests:
  - `tests/test_cli.py::test_eobs_config_fails_wf1_dry_run_at_parse_time` asserts the rejection and must become an acceptance or coverage test;
  - `tests/test_prepare_climate_data_catalog.py` and `tests/test_forcing_data.py` hold the admission cases.

**Established facts**

- The current `eobs` adapter renames only `rr→precip`, `tg→temp`, `qq→kin` and `pp→press_msl`, with `unit_add: {time: 86400}`.
- It has no `tn`/`tx` → `temp_min`/`temp_max`. The companion needs both, and so does the weather generator.
- E-OBS has no top-of-atmosphere radiation (`kout`).
- The P-drive folder `meteo/eobs/` holds RR, TG, TN, TX, QQ, PP, HU and FG, plus precomputed PET, PETMK and PETPM.
- The catalog lists variants up to v29.0e (ending 2024-02-01). Files for v31.0e and v33.0e exist on disk but are not catalogued.
- Coverage is 25°N–71.5°N and 25°W–45.5°E, land only.

**Unknowns the executor must resolve**

- **Rain-day alignment.** E-OBS rain days run 06–06 UTC. Find out what `unit_add time: 86400` does to E-OBS timestamps, and how that aligns with the ERA5 daily convention the reviewed binding uses.
- **Version pin.** Choose v29.0e, or catalogue v31/v33 to reach later years. State which, and why.
- **Existing mixed combinations.** Find out whether any non-ERA5 rainfall with a non-ERA5 companion already works beyond the controlled fixtures in `recipe_unit_interpretation`. In particular, `era5` rainfall with an `eobs` companion bypasses the hybrid branch.
- **Missing and coastal cells.** Recipe extraction requires finite fields over the basin. Decide whether E-OBS station gaps and sea cells need an explicit failure message, or whether the existing check already gives one that names the dataset.

## Work

The hard part is the design change. "Hybrid" must be decided from the recipe, meaning the rainfall source differs from the temperature/PET source. It must not come from a list of rainfall-only dataset names. At present a rainfall-only `eobs` would take the default-recipe branch at `prepare_climate_data_catalog.py:50`, and `entries["eobs"]` would be checked against the ERA5 binding and rejected.

1. **Design checkpoint (stop).** Write a short design note beside this brief (`design.md`) covering the items below, then stop for the user's acceptance.
   - Hybrid detection derived from the recipe, and the single owner of each source's capabilities: variables provided, extent, orography entry, and PET methods possible.
   - The admission profile for each E-OBS role: rainfall, and companion with `tn`/`tx`.
   - Rain-day alignment.
   - The version pin.
   - The PET ruling for an E-OBS companion. E-OBS lacks `kout`, so De Bruin cannot be computed from E-OBS alone. Options:
     - **(a)** Makkink only, the default for an E-OBS companion. The old toolbox mapped eobs→makkink.
     - **(b)** Supplied E-OBS PET (`pet.mode: direct`). Note that WF3 and WF4 reject direct PET.
     - **(c)** A second companion that supplies `kout` from ERA5. This widens the recipe schema.

     Give a recommendation with reasons. The user's goal is free choice of the rainfall and temperature datasets.
   - Identity impact: which fingerprints and pins change and which must stay byte-identical.
   - The commit plan, with an expected duration for each step.

   Resume on the user's explicit acceptance of the design note.
2. **Refactor without numerical change.** Route every rainfall-only or hybrid decision through the single capability owner and the recipe. ERA5 and CHIRPS outputs and identities stay unchanged. `record_method_pins.py --producer <name>` re-records with no bump.
3. **Admit E-OBS.**
   - Make the catalog adapter changes in both catalogs.
   - Add the source to the supported set.
   - Add the admission profile and its tests, using controlled E-OBS-shaped synthetic catalogs as the forcing-units reference describes.
   - Add labels, colours and citations (`map_frames.py`, `plot_colors.py`, `forcing_recipe.climate_forcing_summary`).
   - Produce a clear out-of-coverage error.
4. **Carry it through WF3 and WF4.** Update generation-source admission (`generation_sources.py`) and the generator's input contract for an E-OBS companion. Record any method-pin bumps for producers whose numerical behaviour changes.
5. **Documentation.** Update the owning references, the configuration manual and the starter template, and add the P3-2a scope note.

Board updates stay on `main`, separate from implementation commits (AGENTS.md). Land locally through `task-land --verify` when the work is verified. Do not push.

## Acceptance and verification

- **Unit and admission tests.** For every admitted combination, test that it is accepted. Test rejection for:
  - an E-OBS adapter missing `tn`/`tx`;
  - a changed rainfall unit conversion;
  - De Bruin requested with an E-OBS companion, unless the design accepts (c);
  - a basin outside the extent.

  The current fixtures (Gabon, about 0.45°N) lie outside E-OBS coverage. Use them as the out-of-coverage negative case, and use synthetic catalogs for the positive cases.
- **No-change falsifier for the refactor.** Extraction fingerprints and v2 collection/simulation identities of the existing ERA5 and CHIRPS rapid fixtures are identical before and after step 2. `dev/scripts/check_baseline.py` remains green, but its coverage is limited, so it does not replace the identity comparison. Any difference disproves "refactor only".
- **Alignment falsifier.** On real data for the Ruhr basin, the lagged correlation between basin-mean daily E-OBS and ERA5 rainfall peaks at lag 0. A peak at ±1 day means the time shift is wrong. Report the correlations at lags −1, 0 and +1.
- **Value check.** Basin-mean annual rainfall and mean temperature, compared between E-OBS and ERA5 over the overlap years. Differences are expected; ERA5's low-intensity rain bias is known. The check asks only that both datasets give plausible values for the Ruhr (roughly 900–1,200 mm/a rainfall and 9–10 °C mean temperature). Units must not be off by factors such as ×1000, ×86400 or an offset of 273.15.
- **Real-case run.** Use `<workspace>/cst-cases/germany-ruhr/default/project_config.yml` (beside this repository's checkout), an untracked case in the separate `cst-cases` repository.
  - Add forcing sets for E-OBS rainfall with ERA5 temperature, and for E-OBS rainfall with E-OBS temperature.
  - Run WF0 and WF1 over a short `run_period` of a few years.
  - Run a WF3/WF4 pass with a few realizations only. State the run count and wall time before launching.
  - Launch runs with the primary runtime through `dev/scripts/session_runtime.py`, detached from the agent shell. Check `HC_TERMINAL_ID` first.
- **Gates.** Run `pixi run test-fast` on the final candidate (a broad branch lands with test-fast), plus the workflow-contract tests for the touched rules (`pytest -m workflow_contract` on the affected files), plus `--dry-run` on the rapid configs after Snakefile edits. Follow `dev/reference/dev-validation.md` for anything beyond these.
- **Deliverable.** Commits on the t043 session branch, landed locally on `main`. Results recorded in the task note's Progress and `## Work location`. The design note sits beside this brief.
