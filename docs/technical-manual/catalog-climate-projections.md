---
title: "CMIP6 catalog"
format: html
---

Projection analysis uses its own catalog, selected by the optional `projections_catalog` in the projection settings file
(default `toolbox:config/catalogs/cmip6_data.yml`).
The current catalog, `toolbox:config/catalogs/cmip6_data.yml`, describes CMIP6 data in the
[Pangeo archive on Google Cloud](https://console.cloud.google.com/storage/browser/cmip6/CMIP6).
It is separate from the project catalog used for spatial data and historical meteorology.

## Read a projection entry

The beginning of an entry in [cmip6_data.yml](../../config/catalogs/cmip6_data.yml) identifies the
model, experiment and cloud location:

```yaml
cmip6_AS-RCEC/TaiESM1_historical_{member}: &cmip6_amon
  data_type: RasterDataset
  uri: gs://cmip6/CMIP6/CMIP/AS-RCEC/TaiESM1/historical/{member}/Amon/{variable}/*/*
  driver:
    name: raster_xarray
```

`{member}` and `{variable}` are filled from the selected ensemble member and climate variable.
`Amon` identifies monthly atmospheric output. The full entry provides the available members,
reader options and conversions, including precipitation to daily rates and temperature to degrees Celsius.

## Availability and updates

The catalog is generated together with
[cmip6_store_index.json](../../config/catalogs/cmip6_store_index.json), which records available members
and grid/version locations. Listed members have both monthly precipitation (`pr`) and near-surface
air temperature (`tas`); other variables are not guaranteed. Check coverage for the selected models
and periods rather than assuming every combination is available.

Both files must describe the same crawl of the archive; they are generated together, and neither is
edited by hand. See
[projection analysis](workflow-analyze-projections.md) for selection and calculation details.

## User projection catalogs {#user-projections}

`projections_catalog` can instead name your own HydroMT catalog of processed projections, such as
bias-adjusted or downscaled monthly data. Every basin slice read from it is checked before projection
analysis uses it, and a failed check stops the run and names it. The catalog needs:

- one entry per model and experiment, keyed `<ensemble>_<model>_<experiment>_{member}`, where
  `<ensemble>` is the projection settings' `ensemble`, `<experiment>` is `historical` or a scenario
  name, and `placeholders: {member: [...]}` lists the members;
- monthly mean values covering the basin, with each variable renamed to the configured source name
  (`precip`, `temp`, …) by `data_adapter.rename`;
- values in the configured units: either the file's `units` attribute already names them (for example
  `mm/day`, `mm d-1`, `degC`), or `data_adapter.unit_mult`/`unit_add` converts them, in which case the
  conversion is trusted;
- `metadata.calendar` naming the files' CF calendar (`standard`, `noleap`, `360_day`, …).

```yaml
isimip_MPI-M/MPI-ESM1-2-HR_ssp370_{member}:
  data_type: RasterDataset
  uri: /data/isimip3b/MPI-ESM1-2-HR_ssp370_{variable}.nc
  driver: {name: raster_xarray}
  data_adapter:
    rename: {pr: precip, tas: temp}
    unit_mult: {precip: 86400}      # kg m-2 s-1 to mm/day
    unit_add: {temp: -273.15}       # K to degC
  metadata: {crs: 4326, calendar: proleptic_gregorian}
  placeholders: {member: [r1i1p1f1]}
```

The checks require the requested variables, the units above, the declared calendar, monthly steps
inside the experiment's acquisition years, grid cells that contain the basin, a value for every month
in the basin's cells and plausible values. A precipitation flux left unconverted under a flux label
fails; one mislabelled as mm/day is not detected. A product shorter than the analysis periods passes
here and is reported unavailable for the affected periods by projection analysis. No
`cmip6_store_index.json` is needed beside a user catalog.

## Available models

Paste one of these lines into `project_config_analyze_projections.yml` and trim it as needed. Each list holds the catalog models that have `historical` plus every listed SSP (crawl of 2026-07-29); models missing a historical run or a listed SSP are left out, as is `THU/CIESM`, which [projection analysis excludes](workflow-analyze-projections.md). `tests/test_cmip6_model_list_doc.py` fails when a catalog regeneration changes these lists.

Models with `historical`, `ssp126`, `ssp245`, `ssp370` and `ssp585` (37):

<!-- cmip6-models: ssp126 ssp245 ssp370 ssp585 -->
```yaml
models: [AS-RCEC/TaiESM1, AWI/AWI-CM-1-1-MR, BCC/BCC-CSM2-MR, CAMS/CAMS-CSM1-0, CAS/CAS-ESM2-0, CAS/FGOALS-f3-L, CAS/FGOALS-g3, CCCR-IITM/IITM-ESM, CCCma/CanESM5, CCCma/CanESM5-CanOE, CMCC/CMCC-CM2-SR5, CMCC/CMCC-ESM2, CNRM-CERFACS/CNRM-CM6-1, CNRM-CERFACS/CNRM-CM6-1-HR, CNRM-CERFACS/CNRM-ESM2-1, CSIRO-ARCCSS/ACCESS-CM2, CSIRO/ACCESS-ESM1-5, EC-Earth-Consortium/EC-Earth3, EC-Earth-Consortium/EC-Earth3-Veg, EC-Earth-Consortium/EC-Earth3-Veg-LR, INM/INM-CM4-8, INM/INM-CM5-0, IPSL/IPSL-CM6A-LR, MIROC/MIROC-ES2L, MIROC/MIROC6, MOHC/UKESM1-0-LL, MPI-M/MPI-ESM1-2-LR, MRI/MRI-ESM2-0, NASA-GISS/GISS-E2-1-G, NASA-GISS/GISS-E2-1-H, NCAR/CESM2, NCAR/CESM2-WACCM, NCC/NorESM2-LM, NCC/NorESM2-MM, NIMS-KMA/KACE-1-0-G, NOAA-GFDL/GFDL-ESM4, UA/MCM-UA-1-0]
```

Models with `historical`, `ssp245` and `ssp585` (44):

<!-- cmip6-models: ssp245 ssp585 -->
```yaml
models: [AS-RCEC/TaiESM1, AWI/AWI-CM-1-1-MR, BCC/BCC-CSM2-MR, CAMS/CAMS-CSM1-0, CAS/CAS-ESM2-0, CAS/FGOALS-f3-L, CAS/FGOALS-g3, CCCR-IITM/IITM-ESM, CCCma/CanESM5, CCCma/CanESM5-CanOE, CMCC/CMCC-CM2-SR5, CMCC/CMCC-ESM2, CNRM-CERFACS/CNRM-CM6-1, CNRM-CERFACS/CNRM-CM6-1-HR, CNRM-CERFACS/CNRM-ESM2-1, CSIRO-ARCCSS/ACCESS-CM2, CSIRO/ACCESS-ESM1-5, E3SM-Project/E3SM-1-1, EC-Earth-Consortium/EC-Earth3, EC-Earth-Consortium/EC-Earth3-CC, EC-Earth-Consortium/EC-Earth3-Veg, EC-Earth-Consortium/EC-Earth3-Veg-LR, FIO-QLNM/FIO-ESM-2-0, INM/INM-CM4-8, INM/INM-CM5-0, IPSL/IPSL-CM6A-LR, KIOST/KIOST-ESM, MIROC/MIROC-ES2L, MIROC/MIROC6, MOHC/HadGEM3-GC31-LL, MOHC/UKESM1-0-LL, MPI-M/MPI-ESM1-2-LR, MRI/MRI-ESM2-0, NASA-GISS/GISS-E2-1-G, NASA-GISS/GISS-E2-1-H, NCAR/CESM2, NCAR/CESM2-WACCM, NCC/NorESM2-LM, NCC/NorESM2-MM, NIMS-KMA/KACE-1-0-G, NOAA-GFDL/GFDL-CM4, NOAA-GFDL/GFDL-ESM4, NUIST/NESM3, UA/MCM-UA-1-0]
```

Only `pr` and `tas` are guaranteed for these models; check other variables in the store index before selecting them.
