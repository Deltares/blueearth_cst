"""Optional canonical subbasin tables, PNGs and recoverable captions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blueearth_cst.climate_analysis import diagnostic_figures as artists
from blueearth_cst.climate_analysis.diagnostic_captions import caption, title
from blueearth_cst.climate_analysis.diagnostic_outputs import retained_captions_path
from blueearth_cst.climate_analysis.diagnostic_tables import write_json
from blueearth_cst.climate_analysis.figure_naming import figure_filename
from blueearth_cst.plotting.export import export_figure
from blueearth_cst.plotting.figure_titles import write_figure_titles
from blueearth_cst.plotting.preset import use_preset
from blueearth_cst.shared.forcing_labels import dataset_name
from blueearth_cst.shared.plot_preset import CST_PRESET


def render_subbasins(sm, settings, sources, temperature_labels=None):
    """Render optional per-source area averages from retained subbasin tables."""
    return render_retained_subbasins(
        sm.params.subbasin_table_dirs,
        sm.output.subbasin_figures,
        settings,
        sources,
        int(sm.params.m0),
        getattr(sm.params, "annotation", "none"),
        temperature_labels=temperature_labels,
    )


def render_retained_subbasins(
    table_dirs,
    target,
    settings,
    sources,
    m0,
    annotation="none",
    *,
    temperature_labels=None,
):
    """Render the same optional subbasin products without a workflow runtime object.

    ``temperature_labels`` names the dataset behind each source's temperature
    when the store borrows it (``diagnostic_render.temperature_labels``).
    """
    if len(sources) != 1:
        raise ValueError(
            "Subbasin figures require one source; comparisons now use locations"
        )
    folders = list(table_dirs)
    ids = sorted(
        set.intersection(
            *[
                {p.name for p in Path(folder).glob("subbasin_*") if p.is_dir()}
                for folder in folders
            ]
        )
    )
    dataset = sources[0]
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    root = target.parent.parent
    captions_path = retained_captions_path(root)
    inventory = json.loads(captions_path.read_text(encoding="utf-8"))
    captions_path = root / "_engine/plots/figure_captions.json"
    declared_ids = set.union(
        *[
            {p.name for p in Path(folder).glob("subbasin_*") if p.is_dir()}
            for folder in folders
        ]
    )
    inventory["unavailable_subbasins"] = {
        id_: "Not all sources have intersecting cells"
        for id_ in declared_ids - set(ids)
    }
    for id_ in ids:
        results = {}
        folder = Path(folders[0]) / id_

        def read(name):
            return pd.read_csv(folder / f"{name}.csv")

        annual = read("annual_indices").set_index("reporting_year")
        period = (
            (int(annual.index.min()), int(annual.index.max()))
            if len(annual)
            else tuple(settings["reference_period"][k] for k in ("start", "end"))
        )
        temp = read("temp_climatology").set_index("calendar_month")
        results[sources[0]] = {
            "clim": read("precip_climatology").set_index("calendar_month"),
            "tclim": temp if len(temp) else None,
            "annual": annual,
            "trends": read("trends").set_index("indicator").to_dict(orient="index"),
        }
        view = artists.View(
            sources,
            {
                s: "CHIRPS" if s in {"chirps", "chirps_global"} else dataset_name(s)
                for s in sources
            },
            artists.dataset_styles(sources),
            results,
            np.arange(period[0], period[1] + 1),
            m0,
            tuple(settings["reference_period"][k] for k in ("start", "end")),
            settings["wet_day_threshold_mm"],
            pd.DataFrame(),
            np.array([]),
            support=f"{id_}, equal-weight intersecting native cells",
            max_missing_month=settings["max_missing_days_month"],
            max_missing_year=settings["max_missing_days_year"],
            temp_labels=temperature_labels,
        )
        for form, variable, context in (
            ("seasonal", "precip", "monthly_clim_band"),
            ("series", "precip", "annual_trend_ts"),
            ("temperature", "temp", "monthly_clim_band"),
        ):
            carriers = [s for s, r in results.items() if r["tclim"] is not None]
            if variable == "temp" and not carriers:
                continue
            with use_preset(CST_PRESET):
                fig = artists.CHARTS[form](view)
                name = figure_filename(dataset, variable, context, f"{id_}_avg")
                text = caption(form, view)
                figure_title = title(
                    form,
                    [
                        view.temp_label(s) if variable == "temp" else view.labels[s]
                        for s in (carriers if variable == "temp" else sources)
                    ],
                    period,
                    view.support,
                )
                export_figure(
                    fig,
                    target / name,
                    dpi=600,
                    annotation=annotation,
                    title=figure_title,
                    caption=text,
                )
                plt.close(fig)
            inventory["figures"][f"plots/subbasins/{name}"] = {
                "title": title(
                    form,
                    [
                        view.temp_label(s) if variable == "temp" else view.labels[s]
                        for s in (carriers if variable == "temp" else sources)
                    ],
                    period,
                    view.support,
                ),
                "caption": text,
                "sources": carriers if variable == "temp" else sources,
                "period": period,
                "reference": settings["reference_period"],
                "support": view.support,
                "availability": "available"
                if any(results[s]["annual"].total.notna().any() for s in sources)
                else "unavailable: no valid annual data",
                "captioned_path": None,
                "caveats": [
                    "Not scientifically qualified",
                    "Source grid may not resolve subbasins",
                ],
            }
    inventory["produced_paths"] = list(inventory["figures"]) + [
        "_engine/plots/figure_titles.json",
        "plots/figure_titles.md",
        "_engine/plots/figure_captions.json",
        "plots/figure_captions.md",
    ]
    write_json(captions_path, inventory)
    write_figure_titles(
        root / "plots",
        inventory["figures"],
        manifest_path=root / "_engine/plots/figure_titles.json",
    )
    (root / "plots" / "figure_captions.md").write_text(
        "# Figure captions\n\n"
        + "\n\n".join(
            f"## {key}\n\n{record['caption']}"
            for key, record in inventory["figures"].items()
        )
        + "\n",
        encoding="utf-8",
    )
