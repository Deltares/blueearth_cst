# -*- coding: utf-8 -*-
"""
Created on Tue Feb  1 14:34:58 2022

@author: bouaziz
"""

import json
import os

# gcsfs >= 2026.4 enables an experimental Extended filesystem by default that
# probes the bucket storage layout via an authenticated control-plane API. For
# public CMIP6 reads we have no credentials, so the probe fails and spams a
# warning per call before falling back. Disable the probe; reads still work.
os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")

# geopandas, hydromt and xarray are DEFERRED, and to two DIFFERENT places,
# because the module's heavy uses are split between them:
#
#   * `get_stats_clim_projections` uses `xr.merge`, and nothing else heavy, so
#     xarray alone is imported at the top of that function;
#   * the `__main__` entry point uses `gpd.read_file`, `xr.open_dataset`, a
#     second `xr.merge` and `.raster.vars`, so geopandas, xarray AND hydromt are
#     imported there -- INSIDE the `tee_to_log` block, never above it.
#     `tee_to_log` repoints library handlers bound before entry, so an import
#     landing after entry has to keep landing after entry or hydromt's
#     StreamHandler binds to the real stdout and bypasses the log file. Same
#     reasoning, same placement, as `fetch_gcm_raw.py`.
#
# xarray is therefore imported in BOTH scopes, which is correct rather than
# redundant: `sys.modules` makes the second one free, and neither scope may
# depend on the other having run.
#
# `analyze_projections.smk` imports this module at PARSE time so
# `REDUCER_KERNEL` can hold the FUNCTION OBJECT -- the enumeration is what stops
# a changed weighting from being silently reused across the series cache -- and
# the object is required, but the heavy stack is not. hydromt alone costs ~16s
# of a WF2 dry-run, entirely for the `.raster` accessor registration one line
# uses.
#
# Each deferral sits at the TOP of its scope rather than beside the first use:
# hydromt is imported for its SIDE EFFECT (it registers xarray's `.raster`
# accessor), so what has to be guaranteed is that it runs before any `.raster`
# access, not merely somewhere inside the call.

from blueearth_cst.projections import series_identity
from blueearth_cst.projections.grid_weights import (
    WEIGHTING_SCHEME,
    geometry_check_label,
    weighted_spatial_mean,
)
from blueearth_cst.shared.snake_utils import log_row, plural

# %%


#: Candidate spatial coordinate names, in preference order. Module scope since
#: step 5a: the snakemake body needs them too, to record the geometry check
#: against the dataset the reduction saw.
XDIMS = ("x", "longitude", "lon", "long")
YDIMS = ("y", "latitude", "lat")


def _spatial_dim(ds, candidates):
    """The coordinate this reduction treats as an axis, or raise naming both.

    **LAST match wins, not first.** The inline loops this replaces had no
    ``break``, so a dataset carrying both ``x`` and ``lon`` resolved to ``lon``.
    Returning the first match instead would be a silent behaviour change smuggled
    into a step whose entire gate is "values must not move" — so the traversal
    order is preserved deliberately, not inherited by accident.

    The one intentional difference: those loops left the name UNBOUND when nothing
    matched, failing later with a NameError far from the cause. This names the
    dataset's actual coordinates instead.
    """
    found = [name for name in candidates if name in ds.coords]
    if not found:
        raise KeyError(
            f"none of {candidates} present; coordinates are {tuple(ds.coords)}"
        )
    return found[-1]


def get_stats_clim_projections(
    data,
    name_clim_project,
    name_model,
    name_scenario,
    name_member,
    variable_spec=None,
):
    """
    Parameters
    ----------
    data: dataset
        dataset for all available variables after opening data catalog
    name_clim_project : str
        name of the climate project (e.g. cmip5, cmip6, isimip3).
        should link to the name in the yml catalog.
    name_model : str
        model name of the climate model (e.g. ipsl, gfdl).
    name_scenario : str
        scenario name of the climate model (e.g. rcp4.5, rcp8.5).
    name_member : str
        member name of the climate model (e.g. r1i1p1f1).
    variable_spec : mapping, optional
        Parsed output specifications. Calculated PET is derived on the selected
        buffered grid before reduction, and only requested outputs are retained.
        Supplied-variable configurations retain the existing reduction behavior.

    Returns
    -------
    xarray.Dataset
        Monthly series reduced with spherical cell-area weights over the selected
        buffered bounding box, carrying model, scenario, and member coordinates.
    """

    import xarray as xr

    if variable_spec:
        from blueearth_cst.projections.derived_pet import calculate_pet
        from blueearth_cst.projections.derived_states import calculate_state
        from blueearth_cst.projections.variable_spec import VariableSpec

        spec = {
            k: v if isinstance(v, VariableSpec) else VariableSpec(*v)
            for k, v in variable_spec.items()
        }
        if any(value.method for value in spec.values()):
            outputs = {}
            for name, value in spec.items():
                outputs[name] = (
                    calculate_state(
                        data,
                        name,
                        value.method,
                        source=f"{name_model} {name_member} {name_scenario}",
                    )
                    if name in {"tdew", "wind"} and value.method
                    else calculate_pet(
                        data,
                        value.method,
                        source=f"{name_model} {name_member} {name_scenario}",
                    )
                    if value.method
                    else data[value.source].rename(name)
                )
            data = xr.Dataset(outputs, attrs=data.attrs)

    # get lat lon name of data
    x_dim = _spatial_dim(data, XDIMS)
    y_dim = _spatial_dim(data, YDIMS)

    ds_scalar = []
    # filter variables for precip and temp
    # data_vars = list(data.data_vars)
    # var_list = [str for str in data_vars if any(sub in str for sub in variables)]
    # The monthly aggregator is dispatched by variable NAME -- the LAST place in
    # stage A that reads one. "precip" resamples with .sum("time"), everything
    # else with .mean("time").
    #
    # INERT under v2.0, and inert by design rather than by luck: the only source
    # frequency is `Amon`, which is already monthly, so each `MS` group holds
    # exactly one element and sum and mean return that same element. See
    # `variable_spec`'s module docstring -- converting a source's native frequency
    # to the canonical quantity is a property of the SOURCE, and in v2.0 it is the
    # identity.
    #
    # It would bite the day a sub-monthly source is added, at which point the
    # dispatch must move to `canonical_kind(variable_spec, var)` like the annual
    # aggregation already has (5e-iii). Logged as S8-08(b).
    #
    # (The comment that stood here told readers the required config was
    # `variables: [precip, temp]` -- the bare-list form `variable_spec.parse` has
    # raised on since 5e.)
    for var in data.data_vars:  # var_list:
        if var == "precip":
            var_m = data[var].resample(time="MS").sum("time")
        else:  # for temp
            # elif "temp" in var: #for temp
            var_m = data[var].resample(time="MS").mean("time")

        # get scalar average over grid for each month
        # Step 5a / D10: area-weighted, not `.mean([x_dim, y_dim])`. The old form
        # gave a cell at 60 degrees the same weight as one at the equator. On a
        # grid whose cells happen to be equal in area -- an equatorial,
        # latitude-symmetric bbox, which is this repo's fixture -- the two agree
        # exactly, so this change is invisible there by construction, not by luck.
        # Step 5c: the `.round(decimals=2)` that used to end this expression is
        # GONE. On a mm/day precipitation rate two decimals is a 0.005 mm/day
        # floor -- about 0.15 mm/month -- quantising the series that every change
        # factor is built from. Dropping it moves each value by at most 0.005,
        # which is the exact bound the step's falsifier checks (H2).
        # NOT changed here, deliberately: the float32 dtype. Promoting precision
        # and removing quantisation in one commit would leave the diff
        # attributable to neither.
        var_m_scalar = weighted_spatial_mean(
            var_m, x_dim, y_dim, source=f"{name_model} {name_scenario}"
        )
        var_m_scalar.attrs.update(data[var].attrs)
        ds_scalar.append(var_m_scalar.to_dataset())

    # mean stats over grid and time
    mean_stats_time = xr.merge(ds_scalar)
    # add coordinate on project, model, scenario, realization to later merge all files
    mean_stats_time = mean_stats_time.assign_coords(
        {
            "clim_project": f"{name_clim_project}",
            "model": f"{name_model}",
            "scenario": f"{name_scenario}",
            "member": f"{name_member}",
        }
    ).expand_dims(["clim_project", "model", "scenario", "member"])

    return mean_stats_time


def merge_member_series(member_series, variable_units):
    """Merge the per-member reductions and stamp each variable's stored units.

    A function rather than inline in the Snakemake branch so ``REDUCER_KERNEL``
    can root it: code in the ``__main__`` block is never hashed, so an edit there
    re-queued the job on script mtime and then cache-hit on the old digest
    (t2608071218).
    """
    import xarray as xr

    merged = xr.merge(member_series)
    for name, units in variable_units.items():
        if name in merged:
            merged[name].attrs["units"] = units
    return merged


if __name__ == "__main__":
    if "snakemake" in globals():
        sm = globals()["snakemake"]
        from blueearth_cst.shared.snake_utils import tee_to_log

        with tee_to_log(sm.log[0]):
            import geopandas as gpd
            import hydromt  # noqa: F401 -- registers the xarray .raster accessor used below
            import xarray as xr

            # Snakemake options
            project_dir = sm.params.project_dir
            region_path = sm.input.region_path
            # Kept as a param read for provenance only: since revision 6 this
            # stage never opens the catalog. fetch_gcm_raw.py owns that.
            catalog_path = sm.params.catalog_path  # noqa: F841
            name_scenario = sm.params.name_scenario
            name_members = sm.params.name_members
            name_model = sm.params.name_model
            name_clim_project = sm.params.name_clim_project
            variables = sm.params.variables
            # S8-08(a): units of the STORED values, keyed by post-rename source
            # name. The catalog's data_adapter converts on read (unit_mult
            # precip 86400, unit_add temp -273.15) but does NOT rewrite the
            # `units` attribute, so every array claimed `kg m-2 s-1` / `K` over
            # values that were mm/day / degC. The spec is the only place that
            # knows what the stored quantity is, so it is what gets stamped.
            variable_units = dict(sm.params.variable_units)

            # step 2b identity params (design §5.3, D9, D12). Read BEFORE the time
            # tuple below, which consumes acquisition_window.
            digest_components = dict(sm.params.digest_components)
            acquisition_window = tuple(sm.params.acquisition_window)
            store_index = sm.params.store_index
            buffer = int(sm.params.buffer_cells)

            # Time tuple for timeseries.
            # cmip6 now comes from the DECLARED acquisition contract in params
            # (design §5.3) rather than from this branch: it is a digest component,
            # and it must be identical to what the Snakefile hashed. The values are
            # byte-identical to the cmip6 literals this branch used to carry, so
            # this is behaviour-preserving. cmip5/isimip3 keep their local branches
            # — WF2 v2.0 targets cmip6 and those spans have no declared contract.
            if name_clim_project == "cmip6":
                time_tuple_all = acquisition_window
            elif name_clim_project == "cmip5":
                if name_scenario == "historical":
                    # cmip5 historical 1850-2005
                    time_tuple_all = ("1950-01-01", "2005-12-31")
                else:
                    # cmip5 future 2006-2100
                    time_tuple_all = ("2006-01-01", "2100-12-31")
            else:  # isimip3
                if name_scenario == "historical":
                    # isimip3 historical 1850-2014
                    time_tuple_all = ("1991-01-01", "2014-12-31")
                else:
                    # isimip3 future 2015-2100 / p drive has gaps in between 2014-2021
                    time_tuple_all = ("2021-01-01", "2100-12-31")

            # additional folder structure info
            # R9 P2 commits 1-2: the model root and the projections overlay
            # both moved. Spelled here rather than passed because this branch is
            # a standalone/legacy path with no rule to ask; the live WF2 rules
            # build their paths from `clim_project_dir`.
            folder_model = os.path.join(project_dir, "models", "hydrology", "wflow")
            folder_out = os.path.join(
                project_dir, "data", "climate", "projections", name_clim_project
            )

            # makedirs, not mkdir-if-absent: the guarded mkdir raced whenever two
            # reduce jobs started together, which is almost certainly why rule 2.02
            # carried an ordering edge on 2.02's output that it never read. The edge
            # is gone (step 2b), so this must be race-free.
            os.makedirs(folder_out, exist_ok=True)

            # initialize model and region properties
            geom = gpd.read_file(region_path)
            bbox = list(geom.geometry.bounds.values[0])

            # --- D9 revalidation: decide BEFORE touching the network -----------
            # The polygon fingerprint cannot be a parse-time param (it does not
            # exist on a fresh project), so the digest is completed here from the
            # polygon just read. When every declared output already carries this
            # digest, the job is a no-op: the polygon was rewritten byte-identically
            # (a WF1 rerun), or a param changed that does not affect what was read.
            # This is what preserves the property ancient() used to buy, while
            # checking content instead of assuming it.
            region_fp = series_identity.region_fingerprint(region_path)
            expected_digest = series_identity.series_digest(
                digest_components, region_fp
            )
            declared_outputs = [str(p) for p in sm.output]

            if series_identity.cache_hit(declared_outputs, expected_digest):
                log_row(
                    f"Reusing basin averages: {name_model} · {name_scenario} "
                    f"({plural(len(declared_outputs), 'current output')})",
                    module="stats",
                )
                for path in declared_outputs:
                    os.utime(path, None)  # refresh mtime so Snakemake sees it done
                raise SystemExit(0)

            # --- revision 6: the reduce stage reads LOCAL raw slices only -------
            # No DataCatalog, no get_rasterdataset, no network. Measured on
            # 2026-07-30: opening one remote source costs ~1142 s against ~19 s to
            # transfer its data and ~0.2 s to reduce it, so a cache that still asked
            # the catalog anything would save nothing
            # (dev/records/milestones/r08/2026-07-30_wf2-fetch-reduce-benchmark.md). What used to be
            # here -- catalog construction, the entry-presence check, the
            # get_rasterdataset call and its per-variable fallback -- now lives in
            # fetch_gcm_raw.py, which is the only module that opens the store.
            #
            # The identity checks below are what replace "we just read it ourselves":
            # a raw slice is trusted only if it carries the raw digest this
            # configuration implies, a schema version this code knows, the expected
            # variables, a duplicate-free time axis (D8 on the cached path) and the
            # acquisition window the reduction assumes.
            raw_paths = (
                [str(p) for p in sm.input.raw_nc]
                if isinstance(sm.input.raw_nc, (list, tuple))
                else [str(sm.input.raw_nc)]
            )
            # The raw digest names what was acquired; the polygon the slice was
            # cut for is checked beside it, because this reduction averages
            # every stored cell.
            expected_raw_digest = series_identity.raw_digest(digest_components)

            ds_members_mean_stats_time = []

            for name_member, raw_path in zip(name_members, raw_paths):
                entry = (
                    f"{name_clim_project}_{name_model}_{name_scenario}_{name_member}"
                )
                raw_label = f"{entry} ({os.path.basename(raw_path)})"

                # Announced BEFORE the identity check and the eager load, not
                # after: on a production slice that load is the long part, and a
                # row printed once it finishes says the job is alive only after
                # the wait it was needed for. Identity, not digests, because
                # several reduce jobs interleave on the console under `-c 3` and
                # a row has to say which (model, scenario, member) it belongs to;
                # the digest and region fingerprint say nothing a reader can act
                # on and are stamped on the series file itself.
                #
                # ONE row, where there were three. `<model> <scenario> deriving`
                # used to precede this one, and with `name_members` a
                # single-element list per job (analyze_projections.smk, "ONE
                # member per job") the pair was strictly 1:1 -- the opener said
                # nothing this row does not, minus the member and the file.
                # `writing series to <file>` used to follow it, naming the SAME
                # basename a third time (raw and series differ only by
                # directory) immediately above a labelled bar that is the write.
                #
                # The filename is gone too. It IS the series key, which the RUN
                # and DONE lines both carry in brackets, so on a four-line job
                # the forty-character key was printed four times. What is left
                # is the human identity -- which is what tells two interleaved
                # reduce jobs apart -- and the two artifacts by name.
                log_row(
                    f"Computing basin averages: {name_model} · {name_scenario} · {name_member}",
                    module="stats",
                )
                series_identity.assert_raw_identity(
                    raw_path, expected_raw_digest, raw_label, region_fp=region_fp
                )
                # Eager: a lazy read feeding the merge + to_netcdf below deadlocks
                # dask's thread pool on the HDF5 lock (measured, commit bf1f4a5).
                data = xr.open_dataset(raw_path).load()
                series_identity.assert_raw_coverage(
                    data, acquisition_window, variables, raw_label
                )
                # Captured HERE, from the dataset the reduction actually saw,
                # rather than re-derived at the attrs site: `data` there would be
                # whichever member the loop ended on, which is true today only
                # because every member shares one bbox. Recording it explicitly
                # keeps the attribute honest if that ever stops holding.
                # The model's true calendar, put on the raw slice by fetch (A3).
                # Propagated because STAGE B reads the series, not the raw slice,
                # and step 5b weights months by their length in this calendar --
                # which cannot be recovered from the series' own time axis, since
                # harmonise_dims converted it to datetime64 upstream of here.
                raw_calendar = str(
                    data.attrs.get("cst_calendar", series_identity.CALENDAR_UNKNOWN)
                    or series_identity.CALENDAR_UNKNOWN
                )

                geometry_check = geometry_check_label(
                    data[_spatial_dim(data, YDIMS)].values,
                    data[_spatial_dim(data, XDIMS)].values,
                    source=raw_label,
                )

                # calculate statistics
                mean_stats_time = get_stats_clim_projections(
                    data,
                    name_clim_project,
                    name_model,
                    name_scenario,
                    name_member,
                    variable_spec=dict(sm.params.variable_spec),
                )
                data.close()

                # merge members results
                ds_members_mean_stats_time.append(mean_stats_time)

            nc_mean_stats_time = merge_member_series(
                ds_members_mean_stats_time, variable_units
            )

            # write netcdf:

            # use hydromt function instead to write to netcdf?
            dvars = nc_mean_stats_time.raster.vars

            # Step 3: the series path comes from the rule, not from a filename
            # convention rebuilt here. One stage-A rule fans out over {series_key},
            # so the job is told where to write rather than inferring it from
            # (model, scenario) -- which is what forced two rules before.
            series_nc_out = sm.params.series_nc_out

            # --- step 2b: stamp the identity onto the product -------------------
            # These attributes are what make the persistent series self-describing
            # and what the consumer asserts against (design §5.3 schema table).
            # Without them a file on disk is indistinguishable from one derived
            # against a different polygon, catalog entry or reducer.
            entry_meta = digest_components.get("entry_identity", {})
            nc_mean_stats_time.attrs.update(
                {
                    "cst_schema_version": series_identity.SCHEMA_VERSION,
                    "cst_series_digest": expected_digest,
                    "cst_catalog_entry": digest_components.get("catalog_entry", ""),
                    "cst_acquisition_window": " / ".join(acquisition_window),
                    "cst_region_bounds": ", ".join(f"{b:.9g}" for b in bbox),
                    "cst_region_fingerprint": region_fp,
                    "cst_buffer_cells": buffer,
                    "cst_reducer_module_hash": digest_components.get(
                        "reducer_module_hash", ""
                    ),
                    # revision 6: which raw slice this was reduced from, so the two
                    # cache layers are checkable against each other offline.
                    "cst_raw_digest": expected_raw_digest,
                    "cst_members": ", ".join(digest_components.get("members", [])),
                    # D12: the physical stores this series actually read, per
                    # member -- the identity the entry name alone cannot carry
                    # because {variable}/*/* globs grid label and version.
                    "cst_source_paths": json.dumps(
                        digest_components.get("pins", {}), sort_keys=True
                    ),
                    "cst_crs": str(
                        (
                            entry_meta.get(
                                digest_components.get("members", [""])[0], {}
                            )
                            if entry_meta
                            else {}
                        )
                        .get("metadata", {})
                        .get("crs", "")
                    ),
                    # Step 5a (D10): spherical cell-area weighting from midpoint
                    # edges, replacing "unweighted_mean_pre_5a". A series always
                    # says which scheme produced it, and the geometry check that
                    # admitted its grid -- neither is recoverable from the numbers
                    # afterwards.
                    "cst_weighting_scheme": WEIGHTING_SCHEME,
                    "cst_geometry_check": geometry_check,
                    "cst_calendar": raw_calendar,
                    "cst_selected_source_paths": data.attrs.get(
                        "cst_selected_source_paths", ""
                    ),
                    "cst_spatial_support": "selected buffered bounding box; spherical midpoint-edge cell areas; no polygon mask",
                }
            )
            # The series inherits the raw slice's global attrs, so it inherits
            # the same single-source CMIP6 provenance a merge cannot own. Drop
            # it here too: a series written from a pre-fix raw slice would
            # otherwise carry it forward (R9 P2 F4).
            series_identity.drop_inherited_single_source_attrs(nc_mean_stats_time)

            os.makedirs(os.path.dirname(series_nc_out), exist_ok=True)
            # No progress bar: the series is already reduced in memory, so the
            # write takes well under a second and a bar only ever read
            # `0:00:00 elapsed` -- beside the fetch rows, as if it timed the
            # fetch. The rule's DONE row carries the real duration.
            nc_mean_stats_time.to_netcdf(
                series_nc_out,
                encoding={k: {"zlib": True} for k in dvars},
            )

    else:
        raise RuntimeError("get_stats_climate_proj.py runs only as a Snakemake script:")
