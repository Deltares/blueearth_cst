"""Assemble the hydromt forcing recipe and apply it — rules 1.06 + 1.08, merged.

`pre-board record 45e3a564` `[R10-1]`. Rule 1.06 wrote a `steps:` YAML whose **only**
consumer was rule 1.07, which ran `hydromt update wflow_sbm -i` against it. Two
rules, one job — and a recipe that never leaves the pair needs no rule name of
its own, which is why 1.07's R10 rename was withdrawn rather than replaced.

**Why a `script:` and not a `shell:`.** Snakemake allows one of the two per rule,
and the halves were one of each. Driving hydromt's CLI from Python keeps the
command byte-identical to what rule 1.07 issued, which is what makes this merge
behaviour-preserving; calling hydromt's Python API instead would have been a
second change wearing the same commit.

**Why the output is streamed rather than inherited.** `tee_to_log` redirects
``sys.stdout``/``sys.stderr`` at the Python level — it does not touch a child
process's file descriptors. A bare ``subprocess.run`` inheriting stdout would
therefore write hydromt's ``-vv`` output to the console and leave the rule's log
part empty, silently losing what the `shell:` rule used to capture through
``run_logged``. Reading the pipe and re-printing puts it back inside the tee, and
line-by-line so a long update stays visible while it runs. The pipe is decoded
with ``newline=""`` and re-emitted one ``sys.stdout.write`` per line, both
load-bearing: universal newlines would explode hydromt's carriage-return
progress bar into a row per frame, and ``print`` splits text from newline into
two writes, which is a partial chunk the tee's console mute refuses to match.

The recipe builder itself is untouched and still lives in
`blueearth_cst/shared/setup_time_horizon.py`, with `tests/test_setup_time_horizon.py`
covering it directly — the merge moves the *invocation*, not the logic.
"""

# NO `from __future__ import annotations` here: Snakemake's `script:` directive
# prepends its own preamble, so a future import is no longer the first statement
# and raises at rule run time. Every `script:` module in this repo omits it.
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence, Union

import pandas as pd
import xarray as xr
from hydromt_wflow import WflowSbmModel

from blueearth_cst.climate_analysis.prepare_climate_data_catalog import (
    prepare_clim_data_catalog,
)
from blueearth_cst.shared.climate_window import require_min_years, store_time_bounds
from blueearth_cst.shared.forcing_data import validate_daily_fields
from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe
from blueearth_cst.shared.forcing_sources import is_catalog_source, is_precip_only
from blueearth_cst.shared.progress import DaskFrameRelay
from blueearth_cst.shared.setup_time_horizon import prep_hydromt_update_forcing_config


def _forcing_set_label(sm) -> str:
    """The forcing SET a row reports: ``eobs_rain``, not its rainfall source.

    A named recipe writes under ``historical/<set>/``; the single-recipe
    layout (``historical/default/``) keeps the source name.
    """
    parts = Path(str(getattr(sm.params, "path_forcing", ""))).parts
    if len(parts) > 2 and parts[0] == "historical" and parts[1] != "default":
        return parts[1]
    return str(sm.params.clim_source)


def _last_described_day(endtime) -> str:
    """The last DAY a run covers: the day before its interval_end ``endtime``."""
    from datetime import date, timedelta

    return (date.fromisoformat(str(endtime)[:10]) - timedelta(days=1)).isoformat()


def _as_list(data_catalog):
    """The catalogs as a plain list, whether one path or several came in."""
    if isinstance(data_catalog, (list, tuple)):
        return [os.fspath(item) for item in data_catalog]
    return [os.fspath(data_catalog)]


def _catalog_flags(data_catalog):
    """Render one or several catalogs as repeated ``-d`` flags.

    The shell rule this replaces interpolated ``-d "{DATA_SOURCES}"`` once, which
    is correct for the single-path case every shipped config uses and would have
    passed a Python list repr for anything else. Repeating the flag is what
    hydromt actually accepts, so a list now works rather than failing obscurely.
    """
    if isinstance(data_catalog, (list, tuple)):
        catalogs = [os.fspath(item) for item in data_catalog]
    else:
        catalogs = [os.fspath(data_catalog)]
    flags = []
    for catalog in catalogs:
        flags += ["-d", catalog]
    return flags


def _run_streaming(command: Sequence[str], progress_label: str = "") -> None:
    """Run a command, re-printing its output so ``tee_to_log`` captures it."""
    print(f"$ {' '.join(command)}", flush=True)
    process = subprocess.Popen(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    # Decoded HERE rather than with `Popen(text=True)`, which cannot pass
    # `newline` and so applies UNIVERSAL NEWLINES: every `\r` becomes a `\n`,
    # turning one in-place progress bar into ~15 console rows. `newline=""`
    # keeps the terminator untranslated, which is all the tee needs -- `_Tee`
    # drops the redraw frames from the console and collapses them for the log.
    stream = io.TextIOWrapper(
        process.stdout, encoding="utf-8", errors="replace", newline=""
    )
    # hydromt draws dask's bar inside the CHILD, where `hydromt_progress` cannot
    # reach. The relay re-renders those frames in the same style wf0 and wf2
    # use, so every workflow's long write animates one labelled line.
    relay = DaskFrameRelay(progress_label)
    with stream:
        for line in stream:
            line = line.replace("\r\n", "\n")
            if relay.feed(line):
                continue
            if relay.active:
                if not line.strip():
                    # The bar's own closing newline. The relay ends its line
                    # itself, so passing this through would add a blank row.
                    continue
                relay.close()
            # ONE write per line, not `print`, which emits the text and the
            # newline separately. `_muted_on_console` refuses a chunk that is
            # not exactly one newline-terminated line — by design, so a partial
            # write can never be silenced — so re-printing with `print` here
            # made every muted hydromt row reappear on the console from this
            # rule alone (measured 2026-08-17 on a WF1 rapid build).
            sys.stdout.write(line)
            sys.stdout.flush()
    relay.close()
    code = process.wait()
    if code != 0:
        raise RuntimeError(
            f"hydromt update failed with exit code {code}: {' '.join(command)}"
        )


def check_store_window(climate_nc, starttime, endtime, clim_source):
    """Refuse a store this run cannot honestly be forced from.

    Two checks against the store's OWN time axis, both of which only became
    reachable when ``shared.historical_window`` stopped being a demand on every
    source (2026-08-16, ``shared/climate_window.py``):

    * **Below ``MIN_HISTORICAL_YEARS``** (``require_min_years``). The extraction
      enforces this floor for ``shared.clim_historical`` and relaxes it for wf0's
      extra ``candidate_sources``. Unreachable for a store WF1 itself extracted —
      the producer applies the same arithmetic to the same bounds and fails
      first. It fires on the one case the relaxation opens: a candidate store
      promoted to primary without re-extraction, which wf0 writes into the same
      ``data/climate/historical/<source>_<window>/`` family deliberately, so a
      winning candidate costs no re-extraction. That reuse is the point; an
      unchecked reuse is the R3 defect (a short record failing twenty rules
      later, inside weathergenr).
    * **The simulation window sits outside the delivered record.**
      ``resolve_simulation_window`` can only compare it against the CONFIGURED
      ``historical_window``. If the source fell short, wflow would otherwise be
      forced over years the store has no data for — hydromt slices what exists
      and the run proceeds on a truncated forcing.

    Skips silently when the time axis cannot be read, the same
    skip-rather-than-guess stance the extraction takes.
    """
    bounds = store_time_bounds(climate_nc)
    if bounds is None:
        return None

    require_min_years(
        bounds,
        clim_source,
        climate_nc,
        where="This is the store WF1 forces the model from",
    )

    # DAY resolution on both sides. The store's stamps are daily midnights,
    # while `resolve_simulation_window` accepts any ISO datetime -- it does not
    # reject a sub-day component the way `slugify_window` does for the
    # historical window. So a perfectly good `endtime: ...T23:59:59` exceeds the
    # last stamp of the very day it names, and a timestamp comparison would
    # refuse a configuration that is fine.
    sim_start = pd.Timestamp(pd.to_datetime(starttime)).normalize()
    sim_end = pd.Timestamp(pd.to_datetime(endtime)).normalize()
    # Wflow starttime is the initial STATE time, not a forcing update. Daily
    # forcing is right-labelled; the first update is starttime + timestepsecs.
    # See docs/references/wflow-user-guide/03-toml-file.md, Time settings.
    first_update = sim_start + pd.Timedelta(days=1)
    if first_update < bounds[0].normalize() or sim_end > bounds[1].normalize():
        raise ValueError(
            f"simulation_window {sim_start.date()}..{sim_end.date()} is not "
            f"inside the {clim_source} record the store actually holds "
            f"({bounds[0].date()}..{bounds[1].date()}). The window is inside "
            f"shared.historical_window -- which is what parse time can check -- "
            f"but {clim_source} does not cover the required updates "
            f"{first_update.date()}..{sim_end.date()}, so the model would "
            f"run on truncated forcing. Move simulation_window onto the years "
            f"the source delivers, or force the model from a source that "
            f"covers them"
        )
    return bounds


def add_climate_forcing(
    starttime: str,
    endtime: str,
    clim_source: str,
    basin_dir: Union[str, os.PathLike],
    data_catalog,
    forcing_yml: Union[str, os.PathLike],
    climate_nc: Union[str, os.PathLike, None] = None,
    store_catalog: Union[str, os.PathLike, None] = None,
    oro_path: Union[str, os.PathLike, None] = None,
    forcing=None,
    staging_root: Union[str, os.PathLike, None] = None,
    toml_out: Union[str, os.PathLike, None] = None,
    path_forcing: str = "forcing/inmaps_historical.nc",
    dir_output: Union[str, None] = None,
) -> None:
    """Write the forcing recipe, then apply it to the model with hydromt.

    A named recipe passes ``staging_root``: hydromt then writes the updated
    model there (``-o``) and only this recipe's forcing and run configuration
    (``toml_out``) are copied back. The shared model root is never rewritten, so
    every recipe runs the same fixed model and one recipe's rerun cannot touch
    another's forcing or outputs.

    When ``climate_nc`` is given the forcing is built from the CLIMATE STORE --
    the extraction rule 1.03 already produced -- instead of re-reading the
    global dataset from the catalog. That read was the second full pass over the
    same source in one workflow, and the store is a basin-sized clip of it.

    The store is handed to hydromt the way every other source is: as a catalog
    entry, generated here from the real source's entry so units and renames are
    inherited rather than hand-written (``prepare_clim_data_catalog`` drops the
    unit adapters, which is correct -- the extraction already applied them, and
    keeping them would convert twice).

    ``oro_path`` is required for a CHIRPS store: its temperatures have already
    been lapse-corrected to the extraction sidecar's elevation. The model must
    use that same reference when correcting from the store to the model grid.
    """
    store_source = None
    bounds = None
    dem_forcing_fn = None
    recipe = (
        normalize_forcing_recipe(clim_source, forcing)
        if forcing is not None
        or clim_source == "eobs"
        or is_catalog_source(clim_source)
        else None
    )
    if recipe is not None and recipe.pet_mode == "direct":
        if climate_nc is None:
            raise ValueError(
                "direct PET requires the validated historical climate store"
            )
        model = WflowSbmModel(root=basin_dir, mode="r")
        with xr.open_dataset(climate_nc) as raw:
            validate_daily_fields(
                raw.sel(time=slice(starttime, endtime)),
                ("pet",),
                source="direct PET",
                domain=model.region,
            )
    if climate_nc is not None:
        # BEFORE the catalog is written and hydromt is invoked: a store that
        # cannot force this run should fail here, naming the store, rather than
        # inside a hydromt update whose message names neither.
        bounds = check_store_window(climate_nc, starttime, endtime, clim_source)
        prepare_clim_data_catalog(
            fns=[climate_nc],
            data_libs_like=data_catalog,
            source_like=clim_source,
            fn_out=store_catalog,
            oro_path=oro_path,
            **({"recipe": recipe} if recipe is not None else {}),
        )
        # `prepare_clim_data_catalog` keys each entry on the file stem.
        store_source = Path(climate_nc).stem
        if recipe.is_mixed if recipe is not None else is_precip_only(clim_source):
            dem_forcing_fn = f"{clim_source}_orography"
        data_catalog = [*_as_list(data_catalog), store_catalog]

    prep_hydromt_update_forcing_config(
        starttime=starttime,
        endtime=endtime,
        fn_yml=forcing_yml,
        precip_source=clim_source,
        wflow_root=basin_dir,
        store_source=store_source,
        dem_forcing_fn=dem_forcing_fn,
        **({"recipe": recipe} if recipe is not None else {}),
        path_forcing=path_forcing,
        dir_output=dir_output,
    )
    target_root = basin_dir
    if staging_root is not None:
        if toml_out is None:
            raise ValueError("a staged forcing update requires toml_out")
        shutil.rmtree(staging_root, ignore_errors=True)
        target_root = staging_root
    _run_streaming(
        [
            "hydromt",
            "update",
            "wflow_sbm",
            os.fspath(basin_dir),
            *(["-o", os.fspath(staging_root)] if staging_root is not None else []),
            "-i",
            os.fspath(forcing_yml),
            *_catalog_flags(data_catalog),
            "-vv",
        ],
        progress_label="forcing",
    )
    if (
        bounds is not None
        and pd.Timestamp(starttime).normalize() < bounds[0].normalize()
    ):
        # HydroMT-Wflow 1.0.2 clamps starttime onto the first forcing stamp
        # while writing forcing. Restore the requested STATE time through its
        # config component after that write; otherwise Jan2 forcing would make
        # the model's first update Jan3 and silently drop the Jan2 interval.
        model = WflowSbmModel(root=target_root, mode="r+")
        model.config.read()
        model.config.set("time.starttime", starttime)
        model.config.write()
    if staging_root is not None:
        forcing_target = Path(basin_dir) / path_forcing
        forcing_target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(Path(staging_root) / path_forcing, forcing_target)
        shutil.copyfile(Path(staging_root) / "wflow_sbm.toml", toml_out)
        shutil.rmtree(staging_root)


if __name__ == "__main__":
    if "snakemake" in globals():
        sm = globals()["snakemake"]
        from blueearth_cst.shared.snake_utils import log_row, tee_to_log

        # Declared as a list (empty for the single-recipe layout).
        toml_out = (getattr(sm.output, "wflow_toml", None) or [None])[0]
        with tee_to_log(sm.log[0]):
            add_climate_forcing(
                starttime=sm.params.starttime,
                endtime=sm.params.endtime,
                clim_source=sm.params.clim_source,
                basin_dir=sm.params.basin_dir,
                data_catalog=sm.params.data_catalog,
                forcing_yml=sm.output.forcing_yml,
                climate_nc=sm.input.climate_nc,
                store_catalog=sm.output.store_catalog,
                oro_path=sm.input.oro_nc or None,
                forcing=getattr(sm.params, "forcing", None),
                staging_root=getattr(sm.params, "staging_root", None),
                toml_out=toml_out,
                path_forcing=getattr(
                    sm.params, "path_forcing", "forcing/inmaps_historical.nc"
                ),
                dir_output=getattr(sm.params, "dir_output", None),
            )
            if getattr(sm.output, "forcing_record", []):
                from blueearth_cst.model.historical_runs import write_forcing_record

                write_forcing_record(
                    Path(toml_out or Path(sm.params.basin_dir) / "wflow_sbm.toml"),
                    Path(sm.output.forcing_record[0]),
                    sm.params.clim_source,
                    getattr(sm.params, "forcing", None),
                )
            log_row(
                # Dates only, as the DAYS described: `endtime` is the last
                # day's interval_end stamp, so the last day is the one before
                # it (2022-01-01 -> 2021-12-31), and `..` as on every other row.
                f"{_forcing_set_label(sm)} for {str(sm.params.starttime)[:10]}"
                f"..{_last_described_day(sm.params.endtime)} → "
                f"{sm.output.forcing_path}",
                module="forcing",
            )
