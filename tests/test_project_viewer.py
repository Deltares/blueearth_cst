"""Saved-result browsing, integrity isolation and HTML publication contracts."""

import csv
import json
import re
from pathlib import Path

import pytest
import yaml

from blueearth_cst.experiment.content_identity import atomic_record
from blueearth_cst.experiment.delta_scenarios import generate_collection
from blueearth_cst.plotting import viewer_io
from blueearth_cst.plotting.annual_viewer import viewer_data
from blueearth_cst.plotting.catalogue_render import (
    catalogue_chapters,
    overview_facts,
    render_catalogue,
    validate_definitions,
)
from blueearth_cst.plotting.figure_titles import write_figure_titles
from blueearth_cst.plotting.project_viewer import collect_project_results
from blueearth_cst.projections.change_factor_table import TABLE_COLUMNS_ANNUAL
from blueearth_cst.shared import product_record
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.workflow_config_snapshot import file_reference
from scripts.view_results import main
from tests._v2_experiment import build_v2_experiment
from tests.test_delta_wf2 import _write_inputs, wf2_project, wf2_settings
from tests.test_named_export import _alias, _default, _live, _manifest, _publish


def _payload(path: Path, id_: str = "project-viewer-data") -> dict:
    """Read escaped inline data from a generated HTML page."""
    source = path.read_text(encoding="utf-8")
    match = re.search(rf'<script [^>]*id="{id_}"[^>]*>(.*?)</script>', source, re.S)
    assert match is not None
    return json.loads(match[1])


def _write(path: Path, text: str) -> Path:
    """Write a small retained product or corrupt fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _snapshot(root: Path) -> dict:
    """Digest every original file so refreshes can prove source preservation."""
    return {path: file_sha256(path) for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--project", "x", "--experiment", "y"],
        ["--project", "x", "--projections", "d.csv"],
        ["--experiment", "x", "--open"],
        ["--experiment", "x", "--text", "t.yml"],
    ],
)
def test_cli_usage(args: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_desktop_open_targets_selected_table(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import Mock

    from blueearth_cst.plotting import desktop_viewer

    root = tmp_path / "case"
    table = _write(
        root / "data/spatial/location_registry.csv", "id,value\n001,0.123456\n"
    )
    pagefile = tmp_path / "reports/catalogue.html"
    page = Mock(url=pagefile.as_uri() + "#basin-and-locations")
    opened = Mock()
    monkeypatch.setattr(desktop_viewer, "_open_file", opened)
    monkeypatch.setattr(
        desktop_viewer,
        "open_catalogue",
        lambda output, project, sections: desktop_viewer._bind_tables(
            page, output, project, sections
        ),
    )
    assert main(["--project", str(root), "--output", str(pagefile), "--open"]) == 0
    name, callback = page.expose_binding.call_args.args
    assert name == "openCatalogueTable"
    href = "../case/data/spatial/location_registry.csv"
    callback({"frame": page.main_frame}, href)
    opened.assert_called_once_with(table.resolve())
    for source, target in [
        ({"frame": object()}, href),
        ({"frame": page.main_frame}, "../another.csv"),
    ]:
        with pytest.raises(ValueError):
            callback(source, target)
    page.url = table.as_uri()
    with pytest.raises(ValueError):
        callback({"frame": page.main_frame}, href)
    opened.assert_called_once()


def test_missing_and_empty_project(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    root = tmp_path / "missing"
    with pytest.raises(SystemExit) as error:
        main(["--project", str(root)])
    assert error.value.code == 1
    assert "missing" in capsys.readouterr().err
    root.mkdir()
    assert main(["--project", str(root)]) == 0
    data = _payload(root / "interactive_viewer.html")
    sections = data["sections"]
    assert set(data["workflowStatuses"]) == set(sections) - {"basin-and-locations"}
    assert {item["state"] for item in data["workflowStatuses"].values()} == {
        "not-started"
    }
    assert len(sections) == 6
    assert all(not groups for groups in sections.values())


def test_workflow_progress_tracks_actual_attempts(tmp_path: Path) -> None:
    project = tmp_path / "outputs"
    history = project / "config/_engine/invocations"
    page = project / "interactive_viewer.html"
    figure = _write(project / "data/climate/historical/era/plots/map.svg", "<svg/>")

    def execution(day: int, workflow: str | None, **fields: object) -> None:
        stamp = f"2026-01-{day:02}T12:00:00+00:00"
        record = {
            "schema_version": "invocation/1",
            "workflow": workflow,
            "mode": "execute",
            "status": "succeeded",
            "targets": ["all"],
            "exit_code": 0,
            "started_at_utc": stamp,
            "ended_at_utc": stamp,
        }
        _write(history / f"run-{day}.json", json.dumps(record | fields))

    def progress() -> dict:
        assert main(["--project", str(project)]) == 0
        return _payload(page)["workflowStatuses"]

    assert progress()["historical-climate"]["state"] == "incomplete"
    execution(1, "analyze_climate")
    execution(2, "build_model", status="running", exit_code=None, ended_at_utc=None)
    execution(3, "simulate_system", indicator_set_outcomes=[{"status": "partial"}])
    execution(4, "analyze_climate", mode="dry_run", status="failed", exit_code=1)
    execution(
        5,
        None,
        requested_workflows=["analyze_projections", "generate_scenarios"],
        launch_failures=[{"workflow": "analyze_projections"}],
        status="failed",
        exit_code=1,
    )
    _write(history / "damaged.json", "{")
    statuses = progress()
    assert {key: value["state"] for key, value in statuses.items()} == {
        "historical-climate": "complete",
        "model-performance": "incomplete",
        "climate-projections": "incomplete",
        "scenario-sets": "not-started",
        "experiments": "incomplete",
    }
    assert "launch" in statuses["climate-projections"]["reason"]
    execution(6, "analyze_climate", status="failed", exit_code=1)
    execution(7, "simulate_system", targets=["simulations_only"])
    statuses = progress()
    assert "failed" in statuses["historical-climate"]["reason"]
    assert "target" in statuses["experiments"]["reason"]
    assert _payload(page)["sections"]["historical-climate"][0]["products"][0][
        "href"
    ].endswith(figure.name)
    execution(8, "analyze_climate", work_performed="no")
    execution(9, "simulate_system", indicator_set_outcomes=[{"status": "current"}])
    statuses = progress()
    assert (
        statuses["historical-climate"]["state"]
        == statuses["experiments"]["state"]
        == "complete"
    )


def _nested_page(html: str, name: str) -> str:
    """Return the Introduction or a page nested under it from its template."""
    return html.split(f'data-page="{name}"', 1)[1].split("</template>", 1)[0]


def test_rendered_catalogue_overview_precedes_browser_interaction(
    tmp_path: Path,
) -> None:
    root = tmp_path / "River & Coast"
    _write(root / "data/climate/historical/era5/plots/map.svg", "<svg/>")
    assert main(["--project", str(root)]) == 0
    output = root / "interactive_viewer.html"
    html = output.read_text(encoding="utf-8")
    overview = html.split('<article class="overview"', 1)[1].split("</article>", 1)[0]
    assert '<h1 id="page-title" tabindex="-1">River &amp; Coast</h1>' in overview
    assert overview.count('<li class="card') == 6
    assert overview.count('<a href="#introduction">') == 2  # button and card
    assert "Reporting locations appear once" not in overview
    assert "<strong>0 of 5 workflows complete</strong>" in overview
    climate = overview.split('data-id="historical-climate"', 1)[1].split("</li>", 1)[0]
    assert 'class="badge incomplete"' in climate
    assert overview.count('class="badge not-started"') == 4
    for section in _SECTIONS[1:]:
        assert overview.count(f'<a href="#{section}">') == 1  # card
        assert _nested_page(html, "workflows").count(f'<a href="#{section}">') == 1
    assert "Reporting locations appear once" in _nested_page(html, "data")
    assert '<p class="counts">1 figure, 0 tables</p>' in html
    contents = html.split('<nav class="sidebar"', 1)[1].split("</nav>", 1)[0]
    assert re.findall(r'href="#([^"]+)"', contents) == [
        "overview",
        "introduction",
        "data",
        "workflows",
        "models",
        *_SECTIONS[1:],
        "all-outputs",
    ]
    numbers = re.findall(r'class="number">([^<]+)<', contents)
    assert numbers == ["1.", "1.1", "1.2", "1.3", "2.", "3.", "4.", "5.", "6."]
    assert '<span class="number">1.1.1</span> Subbasins' in _nested_page(html, "data")
    assert '<a href="#introduction">Start with the introduction</a>' in overview
    models = _nested_page(html, "models")
    assert '<span class="number">1.3.1</span> Hydrological model' in models
    assert "No results available yet." in models
    first = html.split('data-chapter="historical-climate"', 1)[1].split("</nav>", 1)[0]
    assert '<a href="#introduction"><small>Previous chapter</small>' in first
    for name, number in (("historical-climate", "2."), ("experiments", "6.")):
        chapter = html.split(f'data-chapter="{name}"', 1)[1]
        heading = chapter.split("<h1", 1)[1].split("</h1>", 1)[0]
        assert f'class="number">{number}</span> ' in heading
    assert 'data-outputs="basin-and-locations"' in html
    assert 'data-chapter="basin-and-locations"' not in html
    assert not re.search(r"\bWF[0-9]", html)
    assert _payload(output)["project"] == root.name
    report = tmp_path / "report" / "assessment.html"
    report_data = collect_project_results(root, report)
    assert not report.exists()
    (group,) = report_data["sections"]["historical-climate"]
    assert group["products"][0]["href"].startswith("../River%20%26%20Coast/")


def test_case_text_replaces_only_the_overview_words(tmp_path: Path) -> None:
    root = tmp_path / "case"
    root.mkdir()
    text = tmp_path / "viewer_text.yml"

    def render(name: str, content: str | None) -> Path:
        output = tmp_path / f"{name}.html"
        args = ["--project", str(root), "--output", str(output)]
        if content is not None:
            args += ["--text", str(_write(text, content))]
        assert main(args) == 0
        return output

    plain = render("plain", None).read_text(encoding="utf-8")
    title = " ".join(["Ntoum <b>basin</b> & coast"] * 12)
    summary = "First line, *second* </script>."
    source = {
        "title": f" {title}\n",
        "summary": summary.replace(", ", ",\n\n"),
    }
    output = render("both", yaml.safe_dump(source))
    html = output.read_text(encoding="utf-8")
    heading = html.split('<h1 id="page-title" tabindex="-1">', 1)[1]
    assert heading.startswith("Ntoum &lt;b&gt;basin&lt;/b&gt; &amp; coast Ntoum")
    assert '<p class="lead">First line, *second* &lt;/script&gt;.</p>' in html
    assert '<span class="project">case</span>' in html
    assert "<title>Project results | BlueEarth CST</title>" in html
    data = _payload(output)
    assert (data["project"], data["title"], data["summary"]) == (
        "case",
        title,
        summary,
    )
    # A single key keeps the other default; no keys keep the whole page.
    html = render("one", "title: Only a title\n").read_text(encoding="utf-8")
    lead = re.search(r'<p class="lead">.*?</p>', plain)
    assert lead is not None
    assert ">Only a title</h1>" in html and lead[0] in html
    assert render("none", "{}").read_text(encoding="utf-8") == plain


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "expected a mapping"),
        ("- title", "expected a mapping"),
        ("subtitle: x", "unknown keys ['subtitle']"),
        ("1: x", "unknown keys ['1']"),
        ("title: 5", "title must be nonempty text"),
        ("summary:", "summary must be nonempty text"),
        ('title: "  "', "title must be nonempty text"),
        ("title: a\ntitle: b", "duplicate YAML key"),
        ("? [title]\n: a", "not valid YAML"),
        ("title: [", "not valid YAML"),
    ],
)
def test_invalid_case_text_is_refused_before_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture, content: str, message: str
) -> None:
    root = tmp_path / "case"
    root.mkdir()
    text = _write(tmp_path / "viewer_text.yml", content)
    with pytest.raises(SystemExit) as error:
        main(["--project", str(root), "--text", str(text)])
    assert error.value.code == 1
    reported = capsys.readouterr().err
    assert message in reported and "viewer_text.yml" in reported
    assert not list(root.iterdir())


def test_historical_only_links_are_escaped_and_portable(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    unit = root / "data/climate/historical/era5_19910101_20201231"
    figure = _write(
        unit / "plots/map #%.svg", '<svg xmlns="http://www.w3.org/2000/svg"/>'
    )
    title = "ERA5 </script><script>literal</script>"
    write_figure_titles(unit / "plots", {figure.name: {"title": title}})
    _write(root / "data/climate/historical/forcing-only/climate.nc", "shared forcing")
    before = _snapshot(root)
    output = tmp_path / "pages/overview.html"
    assert main(["--project", str(root), "--output", str(output)]) == 0
    sections = _payload(output)["sections"]
    (group,) = sections.pop("historical-climate")
    (item,) = group["products"]
    assert (
        item["href"]
        == "../outputs/data/climate/historical/era5_19910101_20201231/plots/map%20%23%25.svg"
    )
    assert item["label"] == title and item["preview"]
    assert title not in output.read_text(encoding="utf-8")
    assert all(not groups for groups in sections.values())
    assert _snapshot(root) == before


def test_historical_subsections_pair_figures_with_their_own_subbasin(
    tmp_path: Path,
) -> None:
    root = tmp_path / "outputs"
    unit = root / "data/climate/historical/era5"
    for basin in ("101", "102"):
        _write(
            unit / f"plots/subbasins/era5_precip_monthly_cycle_sub{basin}.png", "figure"
        )
        _write(
            unit / f"tables/subbasins/subbasin_{basin}/precip_climatology.csv", "table"
        )

    assert main(["--project", str(root)]) == 0
    (group,) = _payload(root / "interactive_viewer.html")["sections"][
        "historical-climate"
    ]
    paths = {item["href"]: item["subsection"] for item in group["products"]}
    for basin in ("101", "102"):
        expected = f"Subbasin {basin}"
        assert (
            paths[
                f"data/climate/historical/era5/plots/subbasins/era5_precip_monthly_cycle_sub{basin}.png"
            ]
            == expected
        )
        assert (
            paths[
                f"data/climate/historical/era5/tables/subbasins/subbasin_{basin}/precip_climatology.csv"
            ]
            == expected
        )


def test_basin_catalogue_and_projection_table_previews(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _write(root / "data/spatial/plots/soil_clay_basin.png", "figure")
    _write(root / "data/spatial/location_registry.csv", "id,name\n01,East\n")
    ensemble = root / "data/climate/projections/ensemble"
    table = _write(
        ensemble / "analysis/variability_summary.csv", "x,site\n" + '01,"A,B"\n' * 8
    )
    broken = _write(ensemble / "analysis/coverage.csv", "coverage\nvalid\n")
    inventory = product_record.inventory(ensemble)
    (ensemble / "_engine/execution").mkdir(parents=True)
    atomic_record(
        ensemble / "_engine/execution/production.json",
        {"schema_version": product_record.SCHEMA_VERSION, "files": inventory},
    )
    broken.write_text("other data", encoding="utf-8")
    page = tmp_path / "reports/case.html"
    assert main(["--project", str(root), "--output", str(page)]) == 0
    sections = _payload(page)["sections"]
    (basin,) = sections["basin-and-locations"]
    assert {item["subsection"] for item in basin["products"]} == {
        "Subbasins and reporting locations"
    }
    (maps,) = sections["model-performance"]
    assert maps["label"] == "Land cover and soils"
    assert {item["subsection"] for item in maps["products"]} == {"Soils"}
    assert _payload(page)["locations"] == []  # an unusable registry stays a file
    (group,) = sections["climate-projections"]
    invalid, valid = group["products"]
    assert "href" not in invalid and "tablePreview" not in invalid
    assert valid["href"].endswith(table.name)
    assert valid["subsection"] == "Climate variability"
    assert valid["tablePreview"] == [["x", "site"], *([["01", "A,B"]] * 5)]


def test_climate_source_table_on_the_data_page(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    _write(root / "data/spatial/plots/subbasins.png", "figure")
    page = tmp_path / "page.html"
    assert main(["--project", str(root), "--output", str(page)]) == 0
    assert "Climate sources" not in _nested_page(page.read_text("utf-8"), "data")
    _write(
        root / "data/climate/historical/source_comparison/dataset_comparison.csv",
        "source,temporal_resolution,time_window,spatial_resolution,reference,"
        "remarks,wg1_status,wg1_diffs\n"
        "era5,daily,1991 → 2020,0.25°,Ref <A>,from CDS,ready,\n"
        "chirps,daily,1991 → 2020,0.05°,Ref B,precipitation only,not ready,x\n",
    )
    assert main(["--project", str(root), "--output", str(page)]) == 0
    section = _nested_page(page.read_text("utf-8"), "data").split(
        '<section class="sources">', 1
    )[1]
    assert '<span class="number">1.1.2</span> Climate sources' in section
    headers = re.findall(r"<th[^>]*>([^<]*)</th>", section)
    assert headers == [
        "Dataset",
        "Time step",
        "Time window",
        "Grid size",
        "Reference",
        "Remarks",
    ]
    rows = section.split("<tbody>", 1)[1].split("</tr>")
    assert re.findall(r"<td>([^<]*)</td>", rows[0]) == [
        "era5",
        "daily",
        "1991 → 2020",
        "0.25°",
        "Ref &lt;A&gt;",
        "from CDS",
    ]
    assert "ready" not in section.split("<tbody>", 1)[1]


def test_basin_maps_and_simplified_locations_have_their_pages(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    for name in ("elevation_basin", "subbasins", "land_cover_basin", "soil_ph_basin"):
        _write(root / f"data/spatial/plots/{name}.png", "figure")
    rows = "".join(
        f"{101 + n},S<{n}>,{1010 + n},automatic_outlet,9.66249999,-0.44583333,x\n"
        for n in range(7)
    )
    _write(
        root / "data/spatial/location_registry.csv",
        "subbasin_id,station_name,wflow_id,location_role,snapped_x,snapped_y,extra\n"
        + rows,
    )
    page = tmp_path / "page.html"
    assert main(["--project", str(root), "--output", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    overview = html.split('<article class="overview"', 1)[1].split("</article>", 1)[0]
    page_data = _nested_page(html, "data")
    assert "<table>" not in overview
    assert page_data.count("<tr>") == 8  # every location, beyond the preview limit
    first = page_data.split("<tbody>", 1)[1].split("</tr>", 1)[0]
    assert re.findall(r"<td[^>]*>([^<]*)</td>", first) == [
        "S&lt;0&gt;",
        "1010",
        "101",
        "Automatic outlet",
        "9.6625",
        "-0.4458",
    ]
    button = re.compile(r'data-figure="(\d)"[^>]*aria-label="([^"]+)"')
    assert button.findall(overview) == [("0", "Enlarge figure: Elevation and drainage")]
    assert button.findall(page_data) == [("1", "Enlarge figure: Subbasins")]
    views = re.search(r'id="project-viewer-views" [^>]*>(.*?)</script>', html, re.S)
    assert views is not None
    (model,) = json.loads(views[1])["model-performance"]
    assert [figure["title"] for figure in model["figures"]] == ["Land cover", "Soil pH"]
    # Both maps come from the model-building workflow, which has no recorded run here.
    assert _payload(page)["workflowStatuses"]["model-performance"]["state"] == (
        "incomplete"
    )


def _item(href: str, kind: str = "figure", **fields: object) -> dict:
    """Build one linked inventory product."""
    return {"kind": kind, "label": href.rsplit("/", 1)[-1], "href": href} | fields


_SECTIONS = (
    "basin-and-locations",
    "historical-climate",
    "model-performance",
    "climate-projections",
    "scenario-sets",
    "experiments",
)


def _chapter(section: str, groups: list[dict]) -> dict:
    """Resolve the tracked curation for one chapter's groups."""
    sections = dict.fromkeys(_SECTIONS, []) | {section: groups}
    return next(
        chapter
        for chapter in catalogue_chapters(sections, {})
        if chapter["id"] == section
    )


def test_highlights_resolve_per_group_and_name_their_variants() -> None:
    groups = [
        {
            "label": "era5_19910101_20201231",
            "products": [
                _item("a/era5_precip_annual_mean_map_basin.png", caption="Annual mean"),
                _item("b/era5_precip_annual_mean_map_basin.png"),
                *(
                    _item(
                        f"a/era5_precip_monthly_cycle_sub{number}.png",
                        subsection=f"Subbasin {number}",
                    )
                    for number in (102, 101)
                ),
                {"kind": "figure", "label": "era5_temp_annual_mean_map_basin.png"},
                _item("a/era5_precip_spi_events_basin.png"),
            ],
        },
        {"label": "empty", "products": [_item("a/other.png")]},
        {
            "label": "Historical source comparison",
            "products": [_item("c/precip_monthly%5Fcycle_basin.png")],
        },
    ]
    views = _chapter("historical-climate", groups)["views"]
    assert [(view["key"], view["name"]) for view in views] == [
        ("era5_19910101_20201231", "era5"),
        ("Historical source comparison", "Historical source comparison"),
    ]
    annual, monthly = views[0]["figures"]
    assert annual == {
        "title": "Mean annual precipitation",
        "variants": [
            {
                "label": "era5_precip_annual_mean_map_basin.png",
                "href": "a/era5_precip_annual_mean_map_basin.png",
                "caption": "Annual mean",
            }
        ],
    }
    assert monthly["variantLabel"] == "Subbasin"
    assert [item["name"] for item in monthly["variants"]] == [
        "Subbasin 102",
        "Subbasin 101",
    ]
    (comparison,) = views[1]["figures"]
    assert [item["name"] for item in comparison["variants"]] == ["Basin"]


def test_location_variants_prefer_the_label_over_the_captured_id() -> None:
    products = [
        _item(
            "p/comparison_discharge_daily_station1020.png",
            label="mainstem_mid (1020): daily hydrograph",
        ),
        _item("p/comparison_discharge_daily_station1030.png", label="Untitled"),
    ]
    group = {"label": "wflow · Forcing comparison", "products": products}
    chapter = _chapter("model-performance", [group])
    (figure,) = chapter["views"][0]["figures"]
    assert [item["name"] for item in figure["variants"]] == [
        "mainstem_mid (1020)",
        "1030",
    ]
    assert chapter["facts"] == [
        {"label": "Hydrological models", "value": "Wflow-SBM"},
        {"label": "Reporting locations", "value": "2"},
    ]


def test_anchored_scenario_highlights_and_table_only_group() -> None:
    lookup = _item("s/scenario_run_lookup.csv", "table", label="Scenario run lookup")
    groups = [
        {
            "label": "stochastic",
            "products": [
                _item(f"s/plots/{name}.png")
                for name in ("warm_annual_precip", "annual_pattern_precip")
            ],
        },
        {"label": "delta", "products": [lookup | {"tablePreview": [["run"]]}]},
        {
            "label": "Collection register",
            "products": [_item("collections.csv", "table")],
        },
    ]
    chapter = _chapter("scenario-sets", groups)
    stochastic, delta = chapter["views"]
    assert [item["title"] for item in stochastic["figures"]] == [
        "Annual precipitation pattern"
    ]
    assert "table" not in stochastic
    assert delta["figures"] == []
    assert delta["table"] == {
        "title": "Scenario run lookup",
        "label": "Scenario run lookup",
        "href": "s/scenario_run_lookup.csv",
        "tablePreview": [["run"]],
    }
    assert chapter["facts"] == [{"label": "Scenario sets", "value": "1"}]


def test_experiment_view_links_explorer_and_nested_indicator_table() -> None:
    experiment = {
        "label": "stress",
        "products": [
            _item("e/interactive_viewer.html", "explorer", label="Explorer"),
            {"kind": "explorer", "label": "Broken", "reason": "Refused."},
        ],
        "groups": [
            {"label": "one", "products": [_item("e/one/indicators.csv", "table")]},
            {
                "label": "two",
                "products": [_item("e/two/q_group_indicators.csv", "table")],
            },
        ],
        "runs": [
            {"label": "r1", "products": [_item("e/r1/q.csv", "table")]},
            {"label": "r2", "products": [{"kind": "table", "label": "Unreadable"}]},
        ],
    }
    chapter = _chapter("experiments", [experiment])
    (view,) = chapter["views"]
    assert view["figures"] == []
    assert view["table"]["href"] == "e/two/q_group_indicators.csv"
    assert view["table"]["label"] == "two · q_group_indicators.csv"
    assert view["explorers"] == [
        {"label": "Explorer", "href": "e/interactive_viewer.html"}
    ]
    assert {item["label"]: item["value"] for item in chapter["facts"]} == {
        "Experiments": "1",
        "Indicator sets": "2",
        "Simulation runs": "1",
    }


def test_only_a_linked_explorer_is_embedded() -> None:
    table = _item("e/default/q_group_indicators.csv", "table")
    explorers = [
        {"kind": "explorer", "label": "Broken", "reason": "Refused."},
        _item("e/a%20b/interactive_viewer.html", "explorer", label="First"),
        _item("e/second.html", "explorer", label="Second"),
    ]
    group = {"label": "stress", "groups": [{"label": "default", "products": [table]}]}
    page = _rendered("experiments", [group | {"products": explorers}])
    assert re.findall(r'<iframe src="([^"]+)" title="([^"]+)"', page) == [
        (
            "e/a%20b/interactive_viewer.html?embedded",
            "Response surface explorer, stress",
        )
    ]
    assert 'href="e/a%20b/interactive_viewer.html" target="_blank"' in page
    assert '<a class="explorer" href="e/second.html">Second</a>' in page
    page = _rendered("experiments", [group | {"products": explorers[:1]}])
    assert "<iframe" not in page and '<section class="key-table">' in page


@pytest.mark.parametrize(
    ("matching", "expected"),
    [
        (("crop", "default", "other"), "default"),
        (("crop", "other"), "crop"),
        ((), None),
    ],
)
def test_experiment_table_prefers_default_and_explorer_keeps_its_view(
    matching: tuple[str, ...], expected: str | None
) -> None:
    sets = [
        {
            "label": name,
            "products": [_item(f"e/{name}/q_group_indicators.csv", "table")]
            if name in matching
            else [_item(f"e/{name}/indicators.csv", "table")],
        }
        for name in ("crop", "default", "other")
    ]
    explorer = _item("e/interactive_viewer.html", "explorer")
    group = {"label": "stress", "products": [explorer], "groups": sets}
    unlinked = {
        "label": "refused",
        "products": [{"kind": "explorer", "label": "Broken", "reason": "Refused."}],
    }
    (view,) = _chapter("experiments", [group, unlinked])["views"]
    assert view["figures"] == []
    assert [item["href"] for item in view["explorers"]] == [explorer["href"]]
    href = f"e/{expected}/q_group_indicators.csv" if expected else None
    assert view.get("table", {}).get("href") == href


def test_experiment_table_says_when_its_set_failed_to_update() -> None:
    sets = [
        {
            "label": name,
            "products": [_item(f"e/{name}/q_group_indicators.csv", "table")],
        }
        for name in ("crop", "default")
    ]
    group = {"label": "stress", "products": [], "groups": sets}
    sets[0]["latestUpdateFailure"] = "Another set's failure."
    (view,) = _chapter("experiments", [group])["views"]
    assert "notice" not in view["table"]
    sets[1]["latestUpdateFailure"] = "Still <available>."
    (view,) = _chapter("experiments", [group])["views"]
    assert view["table"]["notice"] == "Still <available>."


def test_facts_follow_inventory_labels_and_omit_unsupported_values() -> None:
    sections = dict.fromkeys(_SECTIONS, [])
    assert overview_facts(sections) == []
    assert all(
        chapter["views"] == chapter["facts"] == []
        for chapter in catalogue_chapters(sections, {})
    )
    sections["historical-climate"] = [
        {
            "label": "era5_19910101_20201231",
            "products": [_item("a.png", subsection="Subbasin 101")],
        },
        {
            "label": "chirps_19810601_20200531",
            "products": [_item("b.png", subsection="Subbasin results")],
        },
        {"label": "unsuffixed", "products": [_item("c.png")]},
    ]
    sections["climate-projections"] = [
        {
            "label": "cmip6",
            "products": [
                _item("p/period_2070_2099/x.png"),
                _item("p/period_2040_2059/x.png"),
                _item("p/period_2040_2059/y.png"),
                _item("p/full_period/z.png"),
            ],
        }
    ]
    chapters = {item["id"]: item["facts"] for item in catalogue_chapters(sections, {})}
    sources = {"label": "Climate sources", "value": "2 (era5, chirps)"}
    period = {
        "label": "Climate window",
        "value": "era5 1991–2020; chirps 1981-06-01 to 2020-05-31",
    }
    subbasins = {"label": "Subbasins", "value": "1"}
    future = {"label": "Projection periods", "value": "2040–2059, 2070–2099"}
    assert chapters["basin-and-locations"] == []
    assert chapters["historical-climate"] == [sources, period, subbasins]
    assert chapters["climate-projections"] == [
        {"label": "Projection ensembles", "value": "cmip6"},
        future,
    ]
    assert overview_facts(sections) == [sources, period, future]


def _rendered(section: str, groups: list[dict]) -> str:
    """Render a catalogue in which only one chapter has results."""
    statuses = {
        name: {"state": "complete", "reason": "Done."} for name in _SECTIONS[1:]
    }
    return render_catalogue(
        {
            "version": 1,
            "project": "case",
            "sections": dict.fromkeys(_SECTIONS, []) | {section: groups},
            "workflowStatuses": statuses,
        }
    )


def _page(section: str, groups: list[dict]) -> tuple[str, dict]:
    """Render one chapter's page and return it with the embedded views."""
    html = _rendered(section, groups)
    chapter = html.split(f'<template data-chapter="{section}"', 1)[1]
    views = re.search(r'id="project-viewer-views" [^>]*>(.*?)</script>', html, re.S)
    assert views is not None
    return chapter.split("</article>", 1)[0], json.loads(views[1])


@pytest.mark.parametrize("count", [5, 6])
def test_chapter_selectors_stay_visible_up_to_five_choices(count: int) -> None:
    groups = [
        {
            "label": f"source{index}",
            "products": [
                _item(
                    f"{index}/precip_monthly_cycle_sub{number}.png",
                    subsection=f"Subbasin {number}",
                )
                for number in range(count)
            ],
        }
        for index in range(count)
    ]
    page, views = _page("historical-climate", groups)
    assert len(views["historical-climate"]) == count
    for name in ("view", "variant-0-0"):
        radios = page.count(f'type="radio" name="{name}"')
        selects = page.count(f'<select name="{name}">')
        assert (radios, selects) == ((count, 0) if count == 5 else (0, 1))
    # The selector's label already says "Subbasin".
    assert "Subbasin 3" not in page


def test_single_choices_are_text_and_empty_chapters_explain_themselves() -> None:
    comparison = {
        "label": "Historical source comparison",
        "products": [_item("c/precip_monthly_cycle_basin.png")],
    }
    page, _ = _page("historical-climate", [comparison])
    assert "<strong>Historical source comparison</strong>" in page
    assert "<strong>Basin</strong>" in page
    assert 'type="radio"' not in page and "<select" not in page
    page, views = _page("historical-climate", [])
    assert "No results available yet." in page and "analyze_climate.smk" in page
    assert views["historical-climate"] == []
    register = {"label": "register", "products": [_item("a.csv", "table")]}
    page, _ = _page("scenario-sets", [register])
    assert "No highlights to show." in page
    assert 'href="#all-outputs/scenario-sets"' in page


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"note": "x"}, "unknown keys.*note"),
        ({"tag": ""}, "unknown keys.*tag"),
        ({"highlights": [{"title": "T", "match": "x", "key": 1}]}, "unknown keys.*key"),
        ({"highlights": [{"title": "T"}]}, "missing keys.*match"),
        ({"highlights": [{"title": "T", "match": "("}]}, "invalid pattern"),
        ({"highlights": [{"title": "T", "match": "(?P<sub>x)"}]}, "named groups.*sub"),
        (
            {"highlights": [{"title": "T", "match": "x", "variantLabel": "L"}]},
            "variantLabel needs",
        ),
        ({"table": {"title": "T", "match": "["}}, "table: invalid pattern"),
    ],
)
def test_invalid_chapter_definition_is_refused(change: dict, message: str) -> None:
    chapter = dict.fromkeys(
        ("nav", "title", "sourceLabel", "provides", "intro", "missing"), "text"
    ) | {"id": "basin-and-locations", "highlights": []}
    assert validate_definitions([chapter]) == [chapter]
    with pytest.raises(ValueError, match=message):
        validate_definitions([chapter | change])


def test_standard_output_label_identifies_case_and_trial(tmp_path: Path) -> None:
    root = tmp_path / "gabon-ntoum/showcase/outputs"
    root.mkdir(parents=True)
    assert main(["--project", str(root)]) == 0
    assert (
        _payload(root / "interactive_viewer.html")["project"]
        == "gabon-ntoum · showcase"
    )


def _annual(project: Path, name: str, value: int = 11) -> Path:
    """Write a minimal annual table using the projection producer's format."""
    unit = project / "data/climate/projections" / name
    path = unit / "summary" / f"{name}_change_factors_annual.csv"
    path.parent.mkdir(parents=True)
    base = {
        "model": "A",
        "scenario": "ssp245",
        "member": "r1",
        "horizon": "mid",
        "reference_window": "1995-01-01 / 2014-12-01",
        "horizon_window": "2040-01-01 / 2059-12-01",
        "statistic": "mean",
        "status": "ok",
    }
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, TABLE_COLUMNS_ANNUAL)
        writer.writeheader()
        writer.writerow(
            dict(base, variable="precip", relative_value=value, relative_units="%")
        )
        writer.writerow(
            dict(base, variable="temp", relative_value=2, relative_units="degC")
        )
    return path


def test_partial_model_projection_and_scenario(tmp_path: Path) -> None:
    fixture = build_v2_experiment(tmp_path)
    project = fixture.project
    _write(
        project / "models/hydrology/wflow/historical/era5/tables/performance.csv",
        "nse\n0.7\n",
    )
    _write(
        project / "models/hydrology/wflow/historical/chirps/output.nc", "forcing only"
    )
    _write(project / "scenarios/damaged/_engine/collection.json", "[]")
    annual = _annual(project, "verified")
    ensemble = annual.parents[1]
    _write(ensemble / "report.md", "Retained report")
    inventory = product_record.inventory(ensemble)
    (ensemble / "_engine/execution").mkdir(parents=True)
    atomic_record(
        ensemble / "_engine/execution/production.json",
        {
            "schema_version": product_record.SCHEMA_VERSION,
            "files": inventory,
        },
    )
    annual.write_bytes(annual.read_bytes().replace(b",11,", b",12,"))
    output = project / "interactive_viewer.html"
    assert main(["--project", str(project)]) == 0
    sections = _payload(output)["sections"]
    assert [g["label"] for g in sections["model-performance"]] == ["wflow · era5"]
    (projection,) = sections["climate-projections"]
    report, factors = projection["products"]
    assert report["href"].endswith("report.md")
    assert "href" not in factors and "digest differs" in factors["reason"]
    scenarios = {g["label"]: g for g in sections["scenario-sets"]}
    assert "href" not in scenarios.pop("damaged")["products"][0]
    (valid,) = scenarios.values()
    assert "1 design point" in valid["summary"]
    assert [Path(item["href"]).name for item in valid["products"]] == [
        "scenario_run_lookup.csv",
        "perturbation_lookup.csv",
        "sim_dates.csv",
        "resampled_dates.csv",
    ]
    (experiment,) = sections["experiments"]
    assert not experiment["groups"]
    run = experiment["runs"][0]
    assert run["products"][0]["tablePreview"]
    assert all(item["href"].startswith("experiments/") for item in run["products"])


def test_delta_projection_and_simulation_years_are_distinct(
    tmp_path, monkeypatch
) -> None:
    project, *_ = wf2_project(tmp_path, monkeypatch)
    config, _, binding = _write_inputs(
        tmp_path,
        project,
        wf2_settings(projections={"ensemble": "cmip6", "future_windows": ["near"]}),
    )
    manifest = generate_collection(config, project, historical=binding)
    assert main(["--project", str(project)]) == 0
    (group,) = _payload(project / "interactive_viewer.html")["sections"][
        "scenario-sets"
    ]
    assert "Projection period 2040–2059" in group["summary"]
    assert "Simulation years 1985–2004" in group["summary"]
    assert [item["href"] for item in group["products"]] == [
        f"scenarios/{manifest.parent.parent.name}/scenario_run_lookup.csv",
        f"scenarios/{manifest.parent.parent.name}/factor_lookup.csv",
    ]


@pytest.fixture(scope="module")
def _published(tmp_path_factory):
    """Create named publications through the actual indicator writer."""
    fixture = build_v2_experiment(tmp_path_factory.mktemp("viewer-source"))
    with pytest.MonkeyPatch.context() as patch:
        _live(patch)
        publications = {}
        for resolved in (_default(), _alias()):
            record = _publish(fixture.root, resolved, _manifest(fixture.root, resolved))
            publications[record["set_id"]] = record["publication_id"]
    return fixture, publications


@pytest.fixture
def saved(_published, tmp_path: Path):
    """Give each damage scenario a separate, small fixture copy."""
    from tests._v2_experiment import copy_v2_experiment

    source, publications = _published
    return copy_v2_experiment(source, tmp_path), publications


def test_malformed_projection_is_unavailable_in_both_views(saved) -> None:
    fixture, _ = saved
    project = fixture.project
    _annual(project, "valid")
    bad = _annual(project, "qa-mixed")
    _write(bad, "malformed,annual,table\n1,2,3\n")
    unit = bad.parents[1]
    _write(unit / "report.md", "Readable sibling report")
    inventory = product_record.inventory(unit)
    (unit / "_engine/execution").mkdir(parents=True)
    atomic_record(
        unit / "_engine/execution/production.json",
        {
            "schema_version": product_record.SCHEMA_VERSION,
            "files": inventory,
        },
    )

    assert main(["--project", str(project)]) == 0
    overview = _payload(project / "interactive_viewer.html")
    groups = {g["label"]: g for g in overview["sections"]["climate-projections"]}
    report, table = groups["qa-mixed"]["products"]
    assert report["href"].endswith("report.md")
    assert "href" not in table
    expected = f"{bad.relative_to(project).as_posix()}: Expected an annual change-factor table."
    assert table["reason"] == expected
    assert groups["valid"]["products"][0]["href"].endswith("_change_factors_annual.csv")
    assert "Reference 1995-01-01 / 2014-12-01" in groups["valid"]["summary"]
    assert "Future 2040-01-01 / 2059-12-01" in groups["valid"]["summary"]
    detail = _payload(fixture.root / "results/interactive_viewer.html", "data")
    assert detail["projectionChoices"][0] == {"label": "qa-mixed", "reason": expected}
    assert detail["projectionChoices"][1]["label"] == "valid"
    assert detail["projections"][0]["precip"] == 11


def _outcome(
    project: Path, day: int, outcome: dict, *, mode: str = "execute", experiment=None
):
    """Write the producer's terminal invocation shape for one named outcome."""
    record = {
        "schema_version": "invocation/1",
        "workflow": "simulate_system",
        "mode": mode,
        "status": "failed" if outcome["status"] == "failed" else "succeeded",
        "ended_at_utc": f"2026-01-{day:02}T00:00:00+00:00",
        "indicator_set_outcomes": [outcome],
    }
    if experiment is not None:
        record["experiment_name"] = experiment
    atomic_record(
        project / "config/_engine/invocations" / f"attempt-{day}.json", record
    )


def test_damaged_sibling_and_failed_update_then_reuse(saved) -> None:
    fixture, publications = saved
    project, experiment = fixture.project, fixture.root
    _write(experiment / "results/indicator_sets/depth_alias/indicators.csv", "damaged")
    failed = {
        "set_id": "default",
        "status": "failed",
        "prior_publication_id": publications["default"],
    }
    _outcome(project, 1, failed)
    _outcome(project, 2, dict(failed, prior_publication_id="old-publication"))
    output = project / "interactive_viewer.html"
    detail = experiment / "results/interactive_viewer.html"
    before = _snapshot(project)
    assert main(["--project", str(project)]) == 0
    (group,) = _payload(output)["sections"]["experiments"]
    children = {child["label"]: child for child in group["groups"]}
    assert "latestUpdateFailure" in children["default"]
    assert "href" in children["default"]["products"][0]
    assert "href" not in children["depth_alias"]["products"][0]
    assert "href" in group["products"][0]
    assert [item["name"] for item in _payload(detail, "data")["sets"]] == ["default"]
    direct = viewer_data(experiment)
    assert [item["name"] for item in direct["sets"]] == ["default"]
    assert "depth_alias" in direct["setWarnings"]
    assert {path: file_sha256(path) for path in before} == before

    _outcome(
        project,
        3,
        {
            "set_id": "default",
            "status": "partial",
            "publication_id": publications["default"],
            "reused": True,
        },
    )
    _outcome(project, 4, failed, mode="dry_run")
    _outcome(project, 5, failed, experiment="different-experiment")
    assert main(["--project", str(project)]) == 0
    (group,) = _payload(output)["sections"]["experiments"]
    assert "latestUpdateFailure" not in next(
        child for child in group["groups"] if child["label"] == "default"
    )


@pytest.mark.parametrize("valid, damaged", [(0, 0), (1, 0), (2, 0), (1, 1), (0, 1)])
def test_annual_projection_choices_and_direct_output(
    saved, tmp_path: Path, valid: int, damaged: int
) -> None:
    fixture, _ = saved
    for index in range(valid + damaged):
        path = _annual(fixture.project, f"ensemble-{index}", 11 + index)
        if index >= valid:
            _write(path, "wrong schema")
    output = tmp_path / "custom/explorer.html"
    assert main(["--experiment", str(fixture.root), "--output", str(output)]) == 0
    payload = _payload(output, "data")
    available = [
        choice for choice in payload["projectionChoices"] if "points" in choice
    ]
    unavailable = [
        choice for choice in payload["projectionChoices"] if "reason" in choice
    ]
    assert len(available) == valid and len(unavailable) == damaged
    assert [choice["points"][0]["precip"] for choice in available] == [
        11 + i for i in range(valid)
    ]
    assert len(payload["projections"]) == (1 if valid == 1 else 0)
    assert payload["grid"] and payload["sets"]
    if valid > 1:
        path = (
            fixture.project
            / "data/climate/projections/ensemble-1/summary/ensemble-1_change_factors_annual.csv"
        )
        points = viewer_data(fixture.root, path)["projections"]
        assert points[0]["precip"] == 12
        assert points[0]["reference_window"] == "1995-01-01 / 2014-12-01"


def test_table_only_and_stale_detail_are_unlinked(saved) -> None:
    fixture, _ = saved
    project, experiment = fixture.project, fixture.root
    assert main(["--project", str(project)]) == 0
    detail = experiment / "results/interactive_viewer.html"
    before = detail.read_bytes()
    marker = json.loads(fixture.collection_marker.read_text(encoding="utf-8"))
    marker.pop("perturbation_lookup")
    atomic_record(fixture.collection_marker, marker, replace=True)
    intent = experiment / "_engine/simulation_intent.json"
    body = json.loads(intent.read_text(encoding="utf-8"))
    body["collection"]["manifest"] = file_reference(
        fixture.collection_marker, "project_root", project
    )
    atomic_record(intent, body, replace=True)
    sim = experiment / "_engine/simulation.json"
    body = json.loads(sim.read_text(encoding="utf-8"))
    body["intent"] = file_reference(intent, "project_root", project)
    atomic_record(sim, body, replace=True)
    assert main(["--project", str(project)]) == 0
    (group,) = _payload(project / "interactive_viewer.html")["sections"]["experiments"]
    assert "href" not in group["products"][0]
    assert "no stochastic perturbation grid" in group["products"][0]["reason"]
    assert all("href" in child["products"][0] for child in group["groups"])
    assert detail.read_bytes() == before


def test_wrong_simulation_refuses_verified_tables(saved) -> None:
    fixture, _ = saved
    intent = fixture.root / "_engine/simulation_intent.json"
    body = json.loads(intent.read_text(encoding="utf-8"))
    body["simulation_id"] = "f" * 64
    atomic_record(intent, body, replace=True)
    simulation = fixture.root / "_engine/simulation.json"
    body = json.loads(simulation.read_text(encoding="utf-8"))
    body["simulation_id"] = "f" * 64
    body["intent"] = file_reference(intent, "project_root", fixture.project)
    atomic_record(simulation, body, replace=True)
    assert main(["--project", str(fixture.project)]) == 0
    (group,) = _payload(fixture.project / "interactive_viewer.html")["sections"][
        "experiments"
    ]
    for child in group["groups"]:
        (item,) = child["products"]
        assert "href" not in item
        assert "different simulation" in item["reason"]


def test_output_guards_and_atomic_failure(saved, monkeypatch, capsys) -> None:
    fixture, _ = saved
    project = fixture.project
    science = _write(project / "data/climate/result.html", "retained scientific report")
    wrong = _write(project / "custom.html", "another report")
    detail = fixture.root / "results/interactive_viewer.html"
    for target in (science, wrong, detail):
        with pytest.raises(SystemExit) as error:
            main(["--project", str(project), "--output", str(target)])
        assert error.value.code == 1
    assert science.read_text() == "retained scientific report"
    assert wrong.read_text() == "another report"
    assert not detail.exists()
    assert main(["--project", str(project)]) == 0
    before = _snapshot(project)

    def replace(source: Path, target: Path) -> None:
        assert source.is_file() and target.is_file()
        raise PermissionError("simulated replacement refusal")

    monkeypatch.setattr(viewer_io.os, "replace", replace)
    with pytest.raises(SystemExit) as error:
        main(["--project", str(project)])
    assert error.value.code == 1
    assert "simulated replacement refusal" in capsys.readouterr().err
    assert _snapshot(project) == before
