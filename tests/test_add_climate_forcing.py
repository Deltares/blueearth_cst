# -*- coding: utf-8 -*-
"""Unit tests for ``blueearth_cst/model/add_climate_forcing.py`` (rules 1.07+1.08).

The module had NO direct coverage until 2026-08-11
(`dev/records/reviews/2026-08-11_test-suite-bloat-assessment.md` §4). What existed pinned
only its RULE WIRING — ``test_model_rebuild_cascade`` proves re-firing the build
reschedules it, ``test_model_root_ordering`` proves it runs after its last
writer — and neither reads the command it issues.

That command is the whole point of the module. `[R10-1]` merged a `steps:`-YAML
writer and a `hydromt update` `shell:` body into one `script:`, and the merge's
correctness claim is that the CLI invocation stayed **byte-identical** to what
the shell rule issued. Nothing checked that claim. Three properties follow:

* the argv is exactly the old shell line, in order, ending in ``-vv``;
* several catalogs render as REPEATED ``-d`` flags — the shell rule interpolated
  ``-d "{DATA_SOURCES}"`` once and would have handed hydromt a Python list repr;
* the store branch appends a GENERATED catalog and passes the file stem as
  ``store_source``, because ``prepare_clim_data_catalog`` keys entries on it.

``_run_streaming`` is tested against a real child process: the reason it exists
is that ``tee_to_log`` redirects Python-level ``sys.stdout`` and cannot see a
child's file descriptors, so a bare ``subprocess.run`` would leave the rule's log
part empty. A mock cannot fail that way, so it would not be a test of it.

The recipe builder is NOT retested here — it lives in
``shared/setup_time_horizon.py`` with ``tests/test_setup_time_horizon.py`` on it.
What is asserted is that this module hands it the right arguments.
"""

from __future__ import annotations

import sys

import pytest

from blueearth_cst.model import add_climate_forcing as acf
from blueearth_cst.model.add_climate_forcing import (
    _as_list,
    _catalog_flags,
    _run_streaming,
    add_climate_forcing,
)

# ---------------------------------------------------------------------------
# catalog rendering
# ---------------------------------------------------------------------------


def test_a_single_catalog_becomes_a_one_element_list(tmp_path):
    assert _as_list("config/catalogs/deltares_data.yml") == [
        "config/catalogs/deltares_data.yml"
    ]
    assert _as_list(tmp_path / "a.yml") == [str(tmp_path / "a.yml")]


def test_several_catalogs_survive_as_several(tmp_path):
    assert _as_list(["a.yml", tmp_path / "b.yml"]) == ["a.yml", str(tmp_path / "b.yml")]
    assert _as_list(("a.yml", "b.yml")) == ["a.yml", "b.yml"]


def test_one_catalog_renders_as_one_d_flag():
    assert _catalog_flags("deltares_data.yml") == ["-d", "deltares_data.yml"]


def test_several_catalogs_render_as_REPEATED_d_flags():
    """The defect the merge fixed, stated directly.

    ``-d "{DATA_SOURCES}"`` interpolated a list as ``['a.yml', 'b.yml']`` — one
    flag carrying a Python repr, which hydromt would reject obscurely or read as
    a filename. Repeating the flag is what hydromt actually accepts.
    """
    assert _catalog_flags(["a.yml", "b.yml", "c.yml"]) == [
        "-d",
        "a.yml",
        "-d",
        "b.yml",
        "-d",
        "c.yml",
    ]


def test_a_path_object_reaches_the_flag_as_a_string(tmp_path):
    """argv entries must be strings; a ``Path`` in the list is a caller reality."""
    flags = _catalog_flags([tmp_path / "a.yml"])
    assert flags == ["-d", str(tmp_path / "a.yml")]
    assert all(isinstance(item, str) for item in flags)


# ---------------------------------------------------------------------------
# _run_streaming — against a real child process
# ---------------------------------------------------------------------------


def test_child_output_is_reprinted_so_the_tee_can_capture_it(capsys):
    """``tee_to_log`` redirects ``sys.stdout``, not the child's file descriptor.

    Inheriting stdout would put hydromt's ``-vv`` output on the console and leave
    the rule's log part empty — silently losing what ``run_logged`` used to
    capture. Re-printing is what puts it back inside the tee.
    """
    _run_streaming([sys.executable, "-c", "print('first line'); print('second line')"])

    out = capsys.readouterr().out
    assert "first line" in out
    assert "second line" in out


def test_the_command_itself_is_echoed_before_it_runs(capsys):
    """So a log part names the invocation, not just its output."""
    _run_streaming([sys.executable, "-c", "pass"])

    assert capsys.readouterr().out.splitlines()[0].startswith(f"$ {sys.executable} -c")


def test_stderr_is_folded_into_the_same_stream(capsys):
    """``stderr=STDOUT``: a hydromt warning belongs in the log part, in order."""
    _run_streaming(
        [sys.executable, "-c", "import sys; sys.stderr.write('a warning\\n')"]
    )

    assert "a warning" in capsys.readouterr().out


def test_a_nonzero_exit_raises_and_names_the_code_and_the_command():
    """A failed ``hydromt update`` must fail the RULE.

    Popen does not raise on its own, so without this check the rule would
    complete green having written no forcing.
    """
    with pytest.raises(RuntimeError) as excinfo:
        _run_streaming([sys.executable, "-c", "raise SystemExit(3)"])

    assert "exit code 3" in str(excinfo.value)
    assert sys.executable in str(excinfo.value)


def test_a_zero_exit_returns_quietly():
    assert _run_streaming([sys.executable, "-c", "pass"]) is None


def test_a_child_dask_bar_is_rerendered_in_the_house_style(capsys):
    """hydromt draws dask's bar in the CHILD, where no rebind can reach it.

    The frames still arrive on the pipe, so the parent re-renders them as the
    same labelled bar wf0 and wf2 draw. What must NOT survive is dask's own
    wording, and the row count must stay at one line per write rather than one
    per frame.
    """
    child = (
        "import sys\n"
        "for pct in (0, 39, 100):\n"
        "    sys.stdout.write('[%-40s] | %d%% Completed | 1.00 s\\r' % ('#' * (pct * 40 // 100), pct))\n"
        "sys.stdout.write('\\n')\n"
        "sys.stdout.write('done writing\\n')\n"
    )
    _run_streaming([sys.executable, "-c", child], progress_label="forcing")

    # Past the `$ ...` echo, which necessarily quotes the child's own source.
    out = capsys.readouterr().out.split(child)[-1]
    assert "forcing" in out  # our label, which dask's bar has no room for
    assert "Completed" not in out  # dask's wording is gone
    assert "done writing" in out  # ordinary rows still pass through
    assert "\033" not in out  # no escape codes, ever — the log sees this too


def test_a_child_bar_left_open_is_still_closed(capsys):
    """A child that exits mid-bar must not leave the line unterminated."""
    child = "import sys\nsys.stdout.write('[####    ] | 42% Completed | 1.00 s\\r')\n"
    _run_streaming([sys.executable, "-c", child], progress_label="forcing")

    assert capsys.readouterr().out.endswith("\n")


def test_a_row_that_merely_mentions_a_percentage_is_not_eaten(capsys):
    """The relay consumes bar frames, not any row carrying a number."""
    _run_streaming(
        [sys.executable, "-c", "print('reached 100% Completed of the quota')"],
        progress_label="forcing",
    )

    assert "reached 100% Completed of the quota" in capsys.readouterr().out


def test_no_label_still_streams_ordinary_output(capsys):
    """Every other caller passes no label; nothing about them may change."""
    _run_streaming([sys.executable, "-c", "print('plain row')"])

    assert "plain row" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# add_climate_forcing — the orchestration
# ---------------------------------------------------------------------------


@pytest.fixture
def spy(monkeypatch):
    """Capture the three collaborators without running hydromt.

    Each is a module-level binding imported by name, so patching the module's
    namespace is what the call site actually resolves.
    """
    calls: dict[str, list] = {"catalog": [], "recipe": [], "command": [], "window": []}

    # The store-window guard is a collaborator like the other three: these tests
    # pin the argv this module issues, and their `climate_nc` paths are names
    # rather than files. Its own behaviour is tested directly, below, against a
    # real netCDF -- a stub could not fail the way it is meant to.
    monkeypatch.setattr(
        acf, "check_store_window", lambda *a, **kw: calls["window"].append((a, kw))
    )
    monkeypatch.setattr(
        acf, "prepare_clim_data_catalog", lambda **kw: calls["catalog"].append(kw)
    )
    monkeypatch.setattr(
        acf,
        "prep_hydromt_update_forcing_config",
        lambda **kw: calls["recipe"].append(kw),
    )
    monkeypatch.setattr(
        acf, "_run_streaming", lambda cmd, **kw: calls["command"].append(cmd)
    )
    return calls


def _invoke(tmp_path, spy, **overrides):
    kwargs = dict(
        starttime="2000-01-01",
        endtime="2010-12-31",
        clim_source="era5",
        basin_dir=tmp_path / "hydrology_model",
        data_catalog="config/catalogs/deltares_data.yml",
        forcing_yml=tmp_path / "forcing.yml",
    )
    kwargs.update(overrides)
    add_climate_forcing(**kwargs)
    return spy


def test_the_argv_is_the_shell_rule_it_replaced(tmp_path, spy):
    """The merge's correctness claim: byte-identical to rule 1.08's command.

    Order matters — hydromt reads ``update <MODEL> <ROOT>`` positionally, and
    ``-vv`` is what makes the log part non-empty.
    """
    calls = _invoke(tmp_path, spy)

    (command,) = calls["command"]
    assert command == [
        "hydromt",
        "update",
        "wflow_sbm",
        str(tmp_path / "hydrology_model"),
        "-i",
        str(tmp_path / "forcing.yml"),
        "-d",
        "config/catalogs/deltares_data.yml",
        "-vv",
    ]


def test_the_recipe_is_written_before_the_command_that_reads_it(tmp_path, spy):
    """``-i <forcing_yml>`` is only meaningful if the recipe already exists."""
    calls = _invoke(tmp_path, spy)

    (recipe,) = calls["recipe"]
    assert recipe["fn_yml"] == tmp_path / "forcing.yml"
    assert recipe["starttime"] == "2000-01-01"
    assert recipe["endtime"] == "2010-12-31"
    assert recipe["precip_source"] == "era5"
    assert recipe["wflow_root"] == tmp_path / "hydrology_model"


def test_without_a_store_no_catalog_is_generated_and_no_store_source_is_named(
    tmp_path, spy
):
    """The catalog-only path: hydromt reads the global dataset directly."""
    calls = _invoke(tmp_path, spy)

    assert calls["catalog"] == []
    assert calls["recipe"][0]["store_source"] is None


def test_a_store_is_handed_over_as_a_generated_catalog_entry(tmp_path, spy):
    """Why the store is not passed as a path.

    Handing it over as a catalog entry generated FROM the real source's entry is
    what makes units and renames inherited rather than hand-written.
    """
    calls = _invoke(
        tmp_path,
        spy,
        climate_nc=tmp_path / "era5_20000101_20101231.nc",
        store_catalog=tmp_path / "store.yml",
    )

    (catalog,) = calls["catalog"]
    assert catalog["fns"] == [tmp_path / "era5_20000101_20101231.nc"]
    assert catalog["source_like"] == "era5"
    assert catalog["data_libs_like"] == "config/catalogs/deltares_data.yml"
    assert catalog["fn_out"] == tmp_path / "store.yml"


def test_the_store_source_is_the_file_STEM(tmp_path, spy):
    """``prepare_clim_data_catalog`` keys each entry on the stem.

    Passing the path, or the name with its suffix, would name an entry that does
    not exist and hydromt would fall back to the global source — a second full
    pass over the same data, silently.
    """
    calls = _invoke(
        tmp_path,
        spy,
        climate_nc=tmp_path / "era5_20000101_20101231.nc",
        store_catalog=tmp_path / "store.yml",
    )

    assert calls["recipe"][0]["store_source"] == "era5_20000101_20101231"


def test_the_generated_catalog_is_APPENDED_after_the_real_one(tmp_path, spy):
    """Order is the inheritance direction.

    The store entry is derived from the real source's entry, so the real catalog
    must be readable when hydromt resolves it.
    """
    calls = _invoke(
        tmp_path,
        spy,
        climate_nc=tmp_path / "era5_20000101_20101231.nc",
        store_catalog=tmp_path / "store.yml",
    )

    (command,) = calls["command"]
    assert command[command.index("-d") :] == [
        "-d",
        "config/catalogs/deltares_data.yml",
        "-d",
        str(tmp_path / "store.yml"),
        "-vv",
    ]


def test_several_catalogs_plus_a_store_all_reach_the_command(tmp_path, spy):
    """The list path and the store path compose rather than shadowing each other."""
    calls = _invoke(
        tmp_path,
        spy,
        data_catalog=["a.yml", "b.yml"],
        climate_nc=tmp_path / "era5_x.nc",
        store_catalog=tmp_path / "store.yml",
    )

    (command,) = calls["command"]
    assert command.count("-d") == 3
    assert command[command.index("-d") :] == [
        "-d",
        "a.yml",
        "-d",
        "b.yml",
        "-d",
        str(tmp_path / "store.yml"),
        "-vv",
    ]


def test_a_failing_update_propagates_rather_than_completing_green(
    tmp_path, monkeypatch
):
    """End to end through the real ``_run_streaming``: the rule must fail."""
    monkeypatch.setattr(acf, "prep_hydromt_update_forcing_config", lambda **kw: None)
    monkeypatch.setattr(
        acf,
        "_run_streaming",
        lambda cmd, **kw: _run_streaming([sys.executable, "-c", "raise SystemExit(1)"]),
    )

    with pytest.raises(RuntimeError, match="exit code 1"):
        add_climate_forcing(
            starttime="2000-01-01",
            endtime="2010-12-31",
            clim_source="era5",
            basin_dir=tmp_path,
            data_catalog="a.yml",
            forcing_yml=tmp_path / "forcing.yml",
        )


# The module's OTHER contract — that a `script:` target carries no
# `from __future__ import annotations`, because Snakemake's preamble displaces it
# and the rule then dies at RUN time — is a repo-wide rule rather than a property
# of this module, and one this module's header comment is merely the clearest
# statement of. It is enforced over every `script:` target at
# `tests/test_script_module_importability.py::test_no_script_target_carries_a_future_import`.


# ---------------------------------------------------------------------------
# check_store_window — the store this run is actually forced from
# ---------------------------------------------------------------------------
#
# `shared.historical_window` stopped being a demand on every source on
# 2026-08-16: wf0's extra `candidate_sources` are extracted over whatever they
# hold and the MIN_HISTORICAL_YEARS floor is relaxed for them. Those candidate
# stores land in the SAME `data/climate/historical/<source>_<window>/` family
# WF1 forces from -- deliberately, so a winning candidate needs no
# re-extraction. This guard is what makes that reuse safe.


def _store_nc(path, start, end):
    """A minimal store: one cell, a daily time axis, nothing else asserted."""
    import numpy as np
    import pandas as pd
    import xarray as xr

    time = pd.date_range(start, end, freq="D")
    ds = xr.Dataset(
        {"precip": (("time", "latitude", "longitude"), np.zeros((time.size, 1, 1)))},
        coords={"time": time, "latitude": [0.0], "longitude": [0.0]},
    )
    ds.to_netcdf(path)
    return path


def test_a_store_covering_the_run_passes(tmp_path):
    nc = _store_nc(tmp_path / "era5.nc", "1990-01-01", "2020-12-31")
    bounds = acf.check_store_window(nc, "2000-01-01", "2010-12-31", "era5")
    assert bounds is not None


@pytest.mark.parametrize("first_stamp", ["2000-01-02", "2000-01-03"])
def test_state_time_precedes_first_forcing_update(tmp_path, monkeypatch, first_stamp):
    """Right-labelled forcing must preserve Jan1 state time, or reject a gap."""
    import tomllib

    from hydromt_wflow import WflowSbmModel

    nc = _store_nc(tmp_path / "era5.nc", first_stamp, "2016-12-31")
    model = tmp_path / "model"
    model.mkdir()
    config = model / "wflow_sbm.toml"
    config.write_text(
        '[time]\nstarttime = "2000-01-02T00:00:00"\n'
        'endtime = "2016-12-31T00:00:00"\ntimestepsecs = 86400\n',
        encoding="utf-8",
    )
    # Reproduce HydroMT's real write-time clamp, without a global-data build.
    component = WflowSbmModel(root=model, mode="r").forcing
    import xarray as xr

    with xr.open_dataset(nc) as ds:
        component._data = ds
        clamped_start, _ = component._validate_timespan(
            "2000-01-01T00:00:00", "2016-12-31T00:00:00"
        )
    assert str(clamped_start)[:10] == first_stamp
    monkeypatch.setattr(acf, "prepare_clim_data_catalog", lambda **kw: None)
    monkeypatch.setattr(acf, "prep_hydromt_update_forcing_config", lambda **kw: None)
    monkeypatch.setattr(acf, "_run_streaming", lambda *a, **kw: None)
    kwargs = dict(
        starttime="2000-01-01T00:00:00",
        endtime="2016-12-31T00:00:00",
        clim_source="era5",
        basin_dir=model,
        data_catalog="catalog.yml",
        forcing_yml=tmp_path / "forcing.yml",
        climate_nc=nc,
        store_catalog=tmp_path / "store.yml",
    )
    if first_stamp == "2000-01-03":
        with pytest.raises(ValueError, match="simulation_window"):
            acf.add_climate_forcing(**kwargs)
    else:
        acf.add_climate_forcing(**kwargs)
        with config.open("rb") as stream:
            assert tomllib.load(stream)["time"]["starttime"] == kwargs["starttime"]


def test_a_store_below_the_floor_is_refused_here_not_inside_weathergenr(tmp_path):
    """The relaxed-candidate hole, closed at the consumer.

    A short store can exist on disk (wf0 wrote it as a comparison candidate);
    what must not happen is WF1 forcing a model from it in silence.
    """
    nc = _store_nc(tmp_path / "chirps.nc", "2005-01-01", "2012-12-31")
    with pytest.raises(ValueError) as excinfo:
        acf.check_store_window(nc, "2006-01-01", "2010-12-31", "chirps")
    message = str(excinfo.value)
    assert "forcing requirement" in message
    assert "comparison candidate" in message
    assert "chirps" in message


def test_a_sub_day_end_of_day_endtime_is_not_treated_as_overrun(tmp_path):
    """`resolve_simulation_window` accepts any ISO datetime -- it does NOT reject
    a sub-day component the way `slugify_window` does for the historical window.
    The store's stamps are daily midnights, so a timestamp comparison would
    refuse `...T23:59:59` on the very last day the store holds."""
    nc = _store_nc(tmp_path / "era5.nc", "1990-01-01", "2016-12-31")
    assert (
        acf.check_store_window(nc, "2010-01-01T00:00:00", "2016-12-31T23:59:59", "era5")
        is not None
    )


def test_a_simulation_window_outside_the_delivered_record_is_refused(tmp_path):
    """Parse time can only compare the run window against the CONFIGURED
    historical_window. If the source fell short of it, hydromt would slice what
    exists and wflow would run on truncated forcing."""
    nc = _store_nc(tmp_path / "era5.nc", "1990-01-01", "2012-06-30")
    with pytest.raises(ValueError) as excinfo:
        acf.check_store_window(nc, "2005-01-01", "2015-12-31", "era5")
    message = str(excinfo.value)
    assert "simulation_window 2005-01-01..2015-12-31" in message
    assert "2012-06-30" in message


def test_the_guard_runs_before_the_catalog_is_written(tmp_path, spy, monkeypatch):
    """Failing here names the store; failing inside `hydromt update` does not."""
    monkeypatch.setattr(
        acf,
        "check_store_window",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("store is too short")),
    )
    with pytest.raises(ValueError, match="store is too short"):
        _invoke(
            tmp_path,
            spy,
            climate_nc=tmp_path / "era5_20000101_20101231.nc",
            store_catalog=tmp_path / "store.yml",
        )
    assert spy["catalog"] == []
    assert spy["command"] == []


@pytest.mark.parametrize(
    "source,settings,expected_temperature,expected_pet",
    [
        ("era5", None, 17.4, None),
        ("chirps", None, 17.4, None),
        ("chirps_global", None, 17.4, None),
        (
            "era5",
            {
                "pet": {"method": "makkink"},
                "temp_correction": False,
                "press_correction": False,
            },
            20,
            3.1081310,
        ),
        ("era5", {"pet": {"mode": "direct", "source": "supplied_pet"}}, 17.4, 7),
    ],
)
def test_store_catalog_and_recipe_deliver_single_lapse_correction(
    tmp_path, source, settings, expected_temperature, expected_pet
):
    """Execute the real catalog/recipe/CLI seam on controlled elevation fields.

    Extraction moves 20 C at 100 m to 18.7 C at the 300 m CHIRPS sidecar;
    historical forcing must finish at 17.4 C at 500 m. Reusing ERA5 elevation
    would give 16.1 C. ERA5 goes directly from 100 to 500 m as a control.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr
    import yaml
    from hydromt.model.processes.meteo import temp as meteo_temp
    from hydromt_wflow import WflowSbmModel

    coords = {"latitude": [0.3, 0.2, 0.1], "longitude": [0.1, 0.2, 0.3]}

    def raster(value, name):
        da = xr.DataArray(
            np.full((3, 3), value, dtype="float32"),
            dims=("latitude", "longitude"),
            coords=coords,
            name=name,
        )
        da.raster.set_crs(4326)
        da.raster.set_nodata(-9999)
        return da

    era5_dem = raster(100, "elevtn")
    sidecar = raster(300, "elevtn")
    model_dem = raster(500, "elevtn")
    time = pd.date_range("2000-01-01", "2016-12-31")
    raw = raster(20, "temp").expand_dims(time=time)
    hybrid = source != "era5"
    temperature = (
        meteo_temp(raw, sidecar, dem_forcing=era5_dem, freq=None) if hybrid else raw
    )
    np.testing.assert_allclose(temperature, 18.7 if hybrid else 20, atol=1e-4)
    store = xr.Dataset(
        {
            "temp": temperature,
            "precip": raster(5, "precip").expand_dims(time=time),
            "press_msl": raster(1013.25, "press_msl").expand_dims(time=time),
            "kin": raster(200, "kin").expand_dims(time=time),
            "kout": raster(50, "kout").expand_dims(time=time),
        }
    )
    if settings and settings["pet"].get("mode") == "direct":
        store["pet"] = raster(7, "pet").expand_dims(time=time)
        store.pet.attrs["units"] = "mm/day"
    climate_nc = tmp_path / "extract_historical.nc"
    store.to_netcdf(climate_nc)
    oro_path = tmp_path / "orography.nc"
    sidecar.to_netcdf(oro_path)
    era5_path = tmp_path / "era5_orography.nc"
    era5_dem.to_netcdf(era5_path)
    entry = {
        "data_type": "RasterDataset",
        "driver": "raster_xarray",
        "metadata": {"crs": 4326},
    }
    catalog = tmp_path / "source.yml"
    catalog.write_text(
        yaml.safe_dump(
            {
                source: {
                    **entry,
                    "uri": str(climate_nc),
                    "data_adapter": {"unit_mult": {"precip": 1000}},
                },
                "era5_orography": {**entry, "uri": str(era5_path)},
            }
        ),
        encoding="utf-8",
    )
    model_root = tmp_path / "model"
    model = WflowSbmModel(root=model_root, mode="w")
    model.staticmaps.set(model_dem, name=model._MAPS["elevtn"])
    model.staticmaps.set(raster(1, "basins"), name=model._MAPS["basins"])
    model.geoms.set(model_dem.raster.box, name="region")
    model.staticmaps.write()
    model.geoms.write()
    model.config.write()
    recipe = tmp_path / "forcing.yml"
    store_catalog = tmp_path / "store.yml"
    add_climate_forcing(
        "2001-01-01",
        "2001-01-04",
        source,
        model_root,
        str(catalog),
        recipe,
        climate_nc=climate_nc,
        store_catalog=store_catalog,
        oro_path=oro_path if hybrid else None,
        forcing=settings,
    )
    written = yaml.safe_load(store_catalog.read_text())
    assert "data_adapter" not in written["extract_historical"]
    expected_dem = f"{source}_orography" if hybrid else "era5_orography"
    step = yaml.safe_load(recipe.read_text())["steps"][2]["setup_temp_pet_forcing"]
    assert step["dem_forcing_fn"] == expected_dem
    if hybrid:
        assert written[expected_dem]["uri"] == str(oro_path.resolve())
    with xr.open_dataset(model_root / "forcing/inmaps_historical.nc") as forcing:
        np.testing.assert_allclose(forcing["temp"], expected_temperature, atol=1e-4)
        np.testing.assert_allclose(forcing["precip"], 5, atol=1e-6)
        assert np.isfinite(forcing["pet"]).all()
        assert (forcing["pet"] >= 0).all()
        if expected_pet is not None:
            # HydroMT-Wflow's forcing writer quantizes to two decimal places.
            # The parity tests independently check the unrounded scalar oracle.
            np.testing.assert_allclose(
                forcing["pet"], round(expected_pet, 2), atol=1e-5
            )


@pytest.mark.parametrize(
    ("path_forcing", "expected"),
    [
        ("historical/eobs_rain/forcing/inmaps_historical.nc", "eobs_rain"),
        ("historical/default/forcing/inmaps_historical.nc", "eobs"),
        ("forcing/inmaps_historical.nc", "eobs"),
    ],
)
def test_forcing_row_names_the_set_and_its_last_day(path_forcing, expected):
    """The row names the forcing SET and the last day, not the end stamp."""
    from types import SimpleNamespace

    sm = SimpleNamespace(
        params=SimpleNamespace(clim_source="eobs", path_forcing=path_forcing)
    )
    assert acf._forcing_set_label(sm) == expected
    assert acf._last_described_day("2022-01-01T00:00:00") == "2021-12-31"
