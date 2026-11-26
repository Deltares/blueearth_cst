"""Browse the saved results of a CST project or experiment in a local HTML page."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blueearth_cst.plotting.annual_viewer import write_viewer
from blueearth_cst.plotting.project_viewer import (
    read_project_text,
    write_project_viewer,
)
from blueearth_cst.plotting.viewer_io import DEFAULT_OUTPUT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Examples: view_results.py --project outputs or "
        "view_results.py --experiment outputs/experiments/my-experiment",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--project", type=Path, help="project output directory for a workflow overview"
    )
    mode.add_argument(
        "--experiment",
        type=Path,
        help="saved experiment directory for a response surface explorer",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="HTML file (default: interactive_viewer.html in the project "
        "or results/interactive_viewer.html in the experiment)",
    )
    parser.add_argument(
        "--projections",
        type=Path,
        help="annual change-factor CSV for --experiment (default: discover project ensembles)",
    )
    parser.add_argument(
        "--text",
        type=Path,
        help="YAML file with the Overview title and/or summary for --project",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="open the project catalogue with desktop CSV handling",
    )
    args = parser.parse_args(argv)
    if args.open and args.project is None:
        parser.error("--open requires --project")
    if args.text is not None and args.project is None:
        parser.error("--text requires --project")
    if args.project is not None and args.projections is not None:
        parser.error("--projections requires --experiment")
    try:
        if args.project is not None:
            output = args.output or args.project / DEFAULT_OUTPUT
            text = None if args.text is None else read_project_text(args.text)
            sections = write_project_viewer(args.project, output, text)
            if args.open:
                from blueearth_cst.plotting.desktop_viewer import open_catalogue

                print(f"Opening {output.resolve()}", flush=True)
                open_catalogue(output, args.project, sections)
                return 0
        else:
            output = args.output or args.experiment / "results" / DEFAULT_OUTPUT
            write_viewer(args.experiment, output, args.projections)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.exit(1, f"Could not create the viewer: {error}\n")
    print(f"Open {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
