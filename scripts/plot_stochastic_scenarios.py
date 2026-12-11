"""Draw the perturbation figures of a saved stochastic scenario set.

New sets get these figures when they are generated. Use this command for a set
generated before that step existed, or after a change of figure style.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blueearth_cst.experiment.collection_index import marker_project_root
from blueearth_cst.experiment.collection_method import is_delta
from blueearth_cst.experiment.content_identity import read_canonical_json
from blueearth_cst.experiment.perturbation_figures import (
    baseline_runs,
    draw_perturbation_figures,
    figure_groups,
    read_rows,
)
from blueearth_cst.experiment.scenario_collection_v2 import read_collection_v2
from blueearth_cst.shared.workflow_config_snapshot import resolve_file_reference

REPO_ROOT = Path(__file__).resolve().parents[1]


def plot_stochastic_collection(manifest: Path, output_dir: Path | None = None) -> Path:
    """Draw the figures of one ready set and return their folder."""
    manifest = Path(manifest).resolve(strict=True)
    if is_delta(read_canonical_json(manifest)):
        raise ValueError("delta-change set: use scripts/plot_delta_scenarios.py")
    marker = read_collection_v2(manifest)
    project = marker_project_root(manifest)
    anchors = {"project_root": project}
    intent = read_canonical_json(resolve_file_reference(marker["intent"], anchors))
    basin_cells = next(
        item["file"]
        for item in intent["documents"]["source_inventory"]["sources"]
        if item["role"] == "basin_cells"
    )
    scenario_rows = read_rows(
        resolve_file_reference(marker["scenario_run_lookup"], anchors)
    )
    groups = figure_groups(
        read_rows(resolve_file_reference(marker["perturbation_lookup"], anchors)),
        scenario_rows,
    )
    if not groups:
        raise ValueError("the set holds no perturbed scenario")
    output = (
        Path(output_dir).resolve()
        if output_dir is not None
        else project / marker["data_root"] / "weathergenr" / "plots"
    )
    draw_perturbation_figures(
        groups,
        baseline_runs(scenario_rows),
        {item["run_id"]: project / item["file"]["path"] for item in marker["series"]},
        basin_cells=resolve_file_reference(basin_cells, anchors),
        output_dir=output,
        log_path=project / "logs" / "plot_stochastic_scenarios.log",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--manifest", type=Path, required=True, help="<set>/_engine/collection.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to <set>/weathergenr/plots"
    )
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else None
    # The R scripts source each other by repository-relative path.
    os.chdir(REPO_ROOT)
    for path in sorted(
        plot_stochastic_collection(manifest, output_dir).glob("perturbation_*.png")
    ):
        print(path)


if __name__ == "__main__":
    main()
