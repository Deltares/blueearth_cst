# t043 design checkpoint — E-OBS historical forcing

**Accepted 2026-11-27.** The owner approved E-OBS v31.0e after the mirror check found no v29.0e daily temperature extrema. [Task brief](brief.md)

## Recipe and PET

Today `climate.forcings` supports ERA5, CHIRPS and CHIRPS Global as rainfall sources. The alternate companion route has controlled-fixture coverage, but there is no admitted E-OBS combination. Qualify all eight pairings of those rainfall sources plus E-OBS with either ERA5 or E-OBS temperature/PET. Keep qualifying custom canonical catalog entries through the existing route.

In `project_config.yml`, a Ruhr comparison could add these forcing sets:

```yaml
climate:
  forcings:
    eobs_rain:
      precip_source: eobs
      temp_source: era5
      orography_source: era5_orography
    eobs_full:
      precip_source: eobs
      temp_source: eobs
      orography_source: eobs_orography
```

`eobs_rain` resolves to ERA5 temperature and de Bruin PET. `eobs_full` resolves to E-OBS temperature and computed Makkink PET. Explicit `pet.method: makkink` resolves identically. Keep explicit source orography for non-ERA5 companions so the user can see which topography supplies lapse correction. An omitted orography or explicit de Bruin with E-OBS temperature should fail configuration admission with the missing setting or `kout` named. ERA5 continues to support both computed methods, with de Bruin as its default.

Recommend Makkink for the E-OBS companion. Its inputs are temperature, pressure and incoming shortwave radiation, all available from E-OBS. Continue using HydroMT-Wflow for PET. Supplied PET covers historical workflows only under the existing direct-mode contract. Importing ERA5 `kout` would add a third source and new alignment and provenance obligations. Neither option is needed for independent rainfall and temperature selection. [HydroMT-Wflow PET API](https://deltares.github.io/hydromt_wflow/v1.1.0/api/_generated/hydromt_wflow.WflowSbmModel.setup_temp_pet_forcing.html)

## Admission and extraction

Put the named source capabilities in the shared forcing layer, accessible to config, extraction, preparation and plotting. Derive the precipitation-only set from the available variables. The capability entries own the variable sets, coverage and orography expectations and permitted computed PET methods. Use the resolved catalog version for actual bounds and file coverage. A recipe is mixed whenever `precip_source != temp_pet_source`. Both same-source E-OBS and E-OBS rainfall with the default companion require explicit E-OBS admission. Comparing a recipe to the default for its rainfall source cannot identify the reviewed ERA5/CHIRPS path. ERA5 rainfall with E-OBS temperature already differs from that default and reaches general admission, but the shipped E-OBS adapter cannot satisfy it.

Pin the 0.1° regional ensemble mean and elevation at v31.0e. The mirrored rainfall, temperature extrema, pressure and radiation files cover 1950-01-01 through 2024-12-31. Radiation cells form a colocated subset ending at 71°N and 45°E. Use equivalent overlays for the two catalog styles and retain the base catalogs for compatibility.

| E-OBS role | Required fields after adaptation |
|---|---|
| Rainfall | `rr → precip` in mm/day, with identity value arithmetic |
| Computed-PET companion | `tg/tn/tx → temp/temp_min/temp_max` in °C, `pp → press_msl` in hPa, `qq → kin` in W/m², with identity value arithmetic subject to source-file confirmation |

Review exact renames and transformations for the consumed roles and validate actual units, contiguous daily coverage and finite values. The rainfall grid remains the target. Mixed recipes use the existing companion reprojection and elevation corrections. Use the E-OBS regional bounding box (25–71.5°N, 25°W–45.5°E) to reject an out-of-extent basin before reads. Within the box, require finite fields for the required basin cells before and after alignment. The existing finiteness check labels inputs generically. Include the dataset, role, field and extent in no-coverage or missing-data errors. Offshore cells and masked values beyond the required basin are allowed.

### Rain-day labels

HydroMT adds 86,400 seconds to every decoded timestamp when the adapter sets `unit_add.time: 86400`. It offsets the source query in the reverse direction. The operation relabels daily values without changing their accumulation windows. E-OBS providers use different observing windows and ECA&D already shifts some station records before gridding to assign rain to its predominant date. The working proposal is to map decoded E-OBS date D to CST's midnight interval-end label D+1, applying the same label to that date's companion fields. Confirm this against the local v31.0e timestamps, time bounds where present, and reviewed ERA5 interval-end binding. The Ruhr test must report Pearson correlations for E-OBS(D) versus ERA5(D+k), k = −1, 0, +1. Accept the proposed labeling only if lag 0 peaks on the common dates. Investigate any displaced peak with the source metadata before changing the convention. Residual subdaily differences are inherent to the products. [E-OBS known issues](https://surfobs.climate.copernicus.eu/userguidance/known_issues_eobs.php) · [Copernicus product user guide](https://confluence.ecmwf.int/spaces/CKB/pages/247896275/E-OBS+daily+gridded+observations+for+Europe+from+1950+to+present+Product+user+guide) · [HydroMT raster adapter](https://deltares.github.io/hydromt/latest/_modules/hydromt/data_catalog/adapters/rasterdataset.html) · [HydroMT source-time query](https://deltares.github.io/hydromt/v1.1.0/_modules/hydromt/data_catalog/adapters/data_adapter_base.html)

## Generation and compatibility

WF3 needs the four generated variables plus the recipe's PET auxiliaries. Allow Makkink inputs and outputs to carry pressure and incoming radiation without `kout`; keep the complete seven-variable contract for de Bruin. Verify propagation through resampled dates, generated and perturbed series, retained descriptors, reader unit evidence and WF4 preparation. Exercise stochastic generation and check both delta routes for unconditional seven-variable assumptions. Pass the resolved method and elevation through WF1 and WF4. Branch on the companion for PET choice, including when rainfall is E-OBS and the companion is ERA5.

E-OBS introduces distinct recipe and extraction fingerprints by source roles and required fields. Record the resolved release and adapter in admission evidence and consumed data provenance. Preserve legacy extraction fingerprints, v2 collection and simulation IDs, default reader bytes and numerical method revisions. Re-record affected closure pins for a refactor or additive admission after proving existing outputs and IDs match. Keep untouched closure records byte-identical. A shared revision bump re-keys existing recipes, so return to the checkpoint if a producer must change its established numerical behavior.

There is a conflict in the brief's in-place edit plan. The legacy WF1 reader serializes whole-catalog and extraction-module hashes. Editing either input changes freshly emitted evidence bytes even if forcing values match. WF3 keeps the catalog snapshots as provenance and excludes them from its scientific identity projection, which uses the historical netCDF content, basin cells and interpreted units. Recommend preserving the legacy evidence inputs by keeping the named legacy extraction module and base catalogs byte-identical, routing new recipes through a shared recipe path and using paired v31.0e catalog overlays for recipes that select E-OBS. Keep the legacy entry point as a compatibility boundary for this task. This is a proposed exception to the brief's all-callers refactor and in-place catalog edits. If in-place edits are preferred, explicitly allow regenerated legacy evidence bytes to change and measure the impact on reuse before implementing. Preserve truthful provenance in either design.

## Commit and verification plan

Work inline with the current session runtime. Estimates are elapsed planning ranges and will be revised after the first actual runs.

| Commit | Work and evidence | Estimate |
|---|---|---|
| 1. Resolve forcing paths from recipes | Capture ERA5 and both CHIRPS baselines first. Refactor dispatch around source roles. Compare extraction fingerprints, reader bytes and v2 IDs, run the baseline check and re-record affected pins. | 2–3 h |
| 2. Admit E-OBS in WF0/WF1 | Add versioned catalog entries and coverage checks. Exercise all eight synthetic pairings, missing extrema, changed conversion, de Bruin refusal, coastal/masked fields and Gabon rejection. Check Ruhr lag and independent annual rainfall and mean temperature values. | 3–5 h |
| 3. Carry E-OBS through WF3/WF4 | Verify recipe-dependent generation and WF4 preparation. Run short Ruhr WF0/WF1 cases and a small WF3/WF4 pass, with exact run count and wall-time estimate before launch. | 3–6 h, plus data and model runtime |
| 4. Record the contract and results | Update the owning references, manual and starter. Record the P3-2a scope change alongside the accepted design. Run `pixi run test-fast`, affected `workflow_contract` tests and rapid dry runs. | 1–2 h, plus verification runtime |

Compare Ruhr annual rainfall and mean temperature over the same complete years, using the brief's approximate 900–1,200 mm/year and 9–10 °C as plausibility ranges. Report actual values and any departures. Both Ruhr checks still need the local data. Keep the completed commits on the task branch pending a separate landing request.

## Ruhr qualification evidence

On the delineated Ruhr basin over 2020–2022, E-OBS(D) versus ERA5(D+k) daily rainfall correlations were 0.2455, 0.8536 and 0.4452 at k = −1, 0 and +1. An independent native netCDF read for 2021–2022 reproduced the annual values and peaked at lag 0 (0.2410, 0.8482 and 0.4317). Retain the proposed D+1 labeling.

| Year | E-OBS rainfall (mm) | ERA5 rainfall (mm) | E-OBS mean temperature (°C) | ERA5 mean temperature (°C) |
|---|---:|---:|---:|---:|
| 2020 | 852.1 | 970.7 | 10.25 | 10.51 |
| 2021 | 987.0 | 1229.6 | 8.91 | 9.08 |
| 2022 | 885.6 | 1013.8 | 10.41 | 10.57 |

There were 89 E-OBS and 20 ERA5 grid cells intersecting the basin. The three-year means were 908.2 and 1071.4 mm/year and 9.86 and 10.05 °C. Some individual years fell outside the approximate plausibility bands. The independent native reads confirm the values and units.

## Progress

Implementation and Ruhr qualification finished on 2026-11-28. The Ruhr case and the commented starter now declare `eobs_rain` with E-OBS precipitation, `era5` temperature/PET inputs and `era5_orography`. The Ruhr case also declares `eobs_full` with an E-OBS companion and elevation and computes Makkink PET.

- WF0 finished over the available common comparison period (16 complete years). WF1 finished both named historical simulations over 2020–2022 and wrote separate model forcings and final states.
- WF3 generated five members (one realization, four perturbations and the unperturbed member) for 2038–2040. WF4 completed the five Wflow simulations with `eobs_full` in 19 minutes 51 seconds. The reopened response inventory verified five run tables and all 50 requested series. The qualification selected simulations only.
- The final fast suite passed 6251 tests with 39 skips and one expected failure. The final 72 focused checks, method pins, affected workflow contracts and rapid WF0/WF1 dry runs passed. Real Ruhr WF4 execution supplied coverage where the rapid dry run lacked a built model.
- ERA5 and both CHIRPS sources retained their extraction fingerprints and generated reader bytes. The retained rapid ERA5 and CHIRPS WF3 candidate IDs matched. Controlled legacy simulations rebuilt identical v2 preparation documents and IDs for all three sources when the pre-change adapter fingerprint was held fixed. The comparator used portable CHIRPS entries because the existing v2 reader rejects the native catalog version field. The archived numerical baseline was unavailable because the local fixture lacked a retained indicator plan.

## Work location

- Task branch `feat/t043`, commits `9560b855`, `2a4499e3`, `59ca35aa` and `179dfdb2`.
- Ruhr configuration at `cst-cases/germany-ruhr/default/project_config.yml`.
- Qualification outputs at `cst-cases/germany-ruhr/default/outputs/t043-qualification`. See `logs/2026-11-28_12-02-29Z__wf0-wf1/summary.md` and `logs/2026-11-28_12-38-58Z__wf3-wf4/summary.md`.
- Collection `1d6368f928f772c7f68af055884e4b782797bb61fac9fb5776d8a6192c325fc5`. Simulation `541ed16d346dcfa00c308e2d69852287b4e535ed2000dd1921daffd7a566c675`. Response inventory at `experiments/stress_test_01/_engine/response_inventory.json` within the qualification outputs.
- Task-local launch configs and verification logs under `.tmp/scratchpad/t043/` in the session worktree.
