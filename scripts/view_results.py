"""Build a standalone annual climate response explorer for a saved experiment."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blueearth_cst.plotting.annual_viewer import write_viewer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", required=True, type=Path, help="saved experiment directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="HTML file (default: results/annual_response_surface.html in the experiment)",
    )
    parser.add_argument(
        "--projections",
        type=Path,
        help="annual change-factor CSV (default: discover in the same project's projection summaries)",
    )
    args = parser.parse_args(argv)
    output = args.output or args.experiment / "results/annual_response_surface.html"
    try:
        write_viewer(args.experiment, output, args.projections)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not create the viewer: {error}\n")
    print(f"Open {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
