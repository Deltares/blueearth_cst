# Model construction and historical simulation

Last updated: 2026-11-30

Use this reference when changing WF1 model configuration, Wflow build order or consumers of the
mutable model directory. The [spatial foundation](toolbox-spatial-foundation.md) owns model-free
products; the [workflow map](toolbox-workflow-map.md) locates WF1 rules. The
[workflow guide](../../docs/site/toolbox-reference/workflow-build-model.qmd) covers execution.

## Configuration ownership

WF1 reads the shared `project`, `basin`, `climate` and `model.outvars` settings from the project YAML,
and its build and waterbody configs, observations and simulation window from `workflows.build_model`.
`climate.window` bounds the historical record; `climate.default_forcing` (or `historical_forcings`) selects
forcing. The simulation window
must fit that record; [`resolve_simulation_window`](../../blueearth_cst/shared/snake_utils.py) validates
it. Rule 1.09 renders it through `interval_end.run_time_bounds`: `starttime` is the state time (the window's
first day) and `endtime` the stamp ending its last day, and HydroMT-Wflow's forcing steps read the same
`[time]` window, so forcing and run both cover every day of the window ([time labels](toolbox-forcing-units.md#time-labels)). [`spatial/config.py`](../../blueearth_cst/spatial/config.py) parses the basin fields. Follow the
[configuration change procedure](dev-configuration-changes.md) to add or move a key; do not restore a
superseded `shared.*` section.

## Spatial and model construction

WF1 consumes the shared region and vector products, adds thematic land and soil rasters, and builds Wflow
under `models/hydrology/<model.name>` (default `wflow`). A model registered with `scripts/register_model.py`
(`origin: user_managed` in `_engine/model.json`) is never built or written: the build rules are not defined
for it, every recipe uses the staged forcing update and its own keyed TOML, and
`blueearth_cst/model/registered_model.py` refuses a changed model or missing output declarations. Region and
climate-extraction producers must remain independent of the model root. Use HydroMT, hydromt_wflow and Wflow
names, catalogs and `setup_*` methods directly.

The [build template](../../config/defaults/wflow_build_model.yml) owns constant-parameter values and
CSDMS spellings. `setup_constant_pars` writes these as `input.static.<name>.value` scalars in the
Wflow TOML; they are not maps in `staticmaps.nc`. Several explicit reference choices differ from
engine defaults, and template values do not imply local calibration. Check the resulting TOML and
the active upstream reader before changing a binding; preserve the scientific choice until its
effect is assessed. [`test_build_wflow_model.py`](../../tests/test_build_wflow_model.py) covers the
configured setup calls, but a new build still needs checks suited to the changed behavior.

## Mutable model-root ordering

Historical forcing preparation uses a content record of the climate store and optional orography sidecar. A checkpoint refreshes the record after the store job finishes, so forcing is rebuilt in the same invocation when the store contents change. Store timestamps, NetCDF storage layout and region labels alone do not invalidate forcing. The model completion markers still propagate changes to the model grid and configuration. The simulation and response export also depend on the checkpoint so Snakemake reevaluates them together. This preserves reuse after the temporary native simulation CSV has been removed.

Dependencies on files shipped in the toolbox `config/` directory use checkout-relative paths when the workflow runs from the toolbox root. Catalogs with an implicit or relative data root retain their absolute paths because moving the catalog can change which data it reads. Existing runs may refresh once when Snakemake first records the new inputs and parameters.

HydroMT build and update steps write into one model directory. A file produced by the initial build
does not prove later mutations finished. Readers that need the completed model must depend on the
terminal `_engine/markers/.model_final` sentinel from the last model-writing step (for a registered
model, rule 1.08c, which writes nothing else). Intermediate build and update
steps depend on their preceding stage; making them depend on the terminal sentinel would create a
cycle.

`ancient()` suppresses timestamp-triggered reruns but keeps the dependency edge. If a later rule
starts mutating the model root, move the terminal completion point and update affected readers.
Waterbody setup, output declaration and forcing preparation remain separate failure and retry
boundaries. Keep ordering distinct from the decision about whether an artifact should trigger a
rerun.

## Outputs and consumers

The spatial registry owns stable location identities. WF1 writes
`_engine/outlet_index.csv` to connect model outlet positions to primary registry locations.
Positional `wflow_1` labels are conveniences for model outputs, not substitutes for basin, subbasin
or location IDs. [`write_outlet_index.py`](../../blueearth_cst/model/write_outlet_index.py) owns the
crosswalk.

[`setup_gauges_and_outputs.py`](../../blueearth_cst/model/setup_gauges_and_outputs.py) checks that
registry `wflow_id` values match the model gauge map and declares output columns. The shared
[`wflow_outputs.py`](../../blueearth_cst/shared/wflow_outputs.py) owns variable mappings; the
[indicator glossary](toolbox-indicator-glossary.md) connects semantic names, CSDMS names, CSV codes
and tokens. Do not maintain another translation table here.

When observations are configured,
[`observation_validation.py`](../../blueearth_cst/model/observation_validation.py) checks station
headers against the registry before HydroMT reads the table. User control and observation locations
need one series each; automatic outlets may have a series but do not require one. Duplicate or
unrecognized IDs fail; [`test_observation_validation.py`](../../tests/test_observation_validation.py)
covers these checks. [`plot_results.py`](../../blueearth_cst/model/plot_results.py) reads observations with
`sep=";"` for evaluation. The baseline discharge reader uses the outlet index to select a deterministic
outlet when the model has multiple discharge columns.

WF1 converts temporary `historical/default/run/output.csv` into per-variable rounded response tables and
`historical/default/run/_engine/response_tables.json`, then removes the native CSV. Rule 1.14b consumes the response record and tables for each recipe and writes `historical/<recipe>/tables/indicator_sets/`. The rule owns that directory so a successful rerun replaces the prior selection. Model evaluation reads these
responses and optional observations; historical climate diagnostics use the shared model-free
producers. Do not add a second subcatchment climate-plotting path under model evaluation. WF4
consumes the validated model through its own runner and retained-response contract.

## Verification entry points

Use [`test_spatial_units_rule.py`](../../tests/test_spatial_units_rule.py) and
[`test_cross_workflow_inputs.py`](../../tests/test_cross_workflow_inputs.py) for dependency boundaries;
[`test_check_baseline_discharge.py`](../../tests/test_check_baseline_discharge.py) for outlet selection;
and the model, observation and configuration tests for the changed contract. The
[validation ladder](dev-validation.md) selects DAG, consumer and numerical checks when behavior
changes. A passing build alone does not establish local calibration or predictive skill.
