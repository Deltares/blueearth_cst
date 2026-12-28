"""Report and optionally delete orphaned historical climate stores.

Sibling of ``prune_series_cache.py``, which covers the WF2 *series* class only.
That script's contract is keyed to the CMIP6 series filename grammar under
``data/climate/projections/<clim_project>/scalar/``; the historical store is a
different artifact class in a different tree with a different key, so it gets
its own script rather than a second mode in that one.

**Why orphans happen here.**
``models/hydrology/source_forcing/<source>_<start>_<end>[_<forcing set>][_external]/``
(forcing stores) and ``data/climate/analysis/<source>_<start>_<end>/`` (WF0's
analysis extracts) are readable cache keys, not multi-window support (R09 design
Finding 3, `dev/records/milestones/r09/migration_project-tree.md`): every forcing
set sharing a source's default extraction and the window reuses one store.
Changing ``climate.window``, dropping a forcing set or a dataset mints no key for
the old folder and strands it, as does the t069 move of WF0's extracts and
products out of ``data/climate/historical/`` and of forcing stores to
``models/hydrology/source_forcing/``: every store left in the old folder is
reported. A store job slices a retained store from the old folder before
reading the source again, so prune it after the workflows have run once. A store job replaces a changed store at the same
name and removes its forcing set's pre-t055 digest-named folder itself; Snakemake
cannot clean a directory it no longer declares.

Orphaned stores cannot corrupt a product: every consumer declares the active
store path explicitly, resolved from the same config this script reads. This is
disk hygiene, and the stores are large (a gridded multi-decade extraction), so
it is worth doing — but it is an explicit owner action.

**Default is a dry run.** Nothing is deleted without ``--delete``, mirroring
``prune_series_cache.py``'s stated contract: a store may have cost a long
download to produce.

Usage (from the repo root, inside pixi)::

    python dev/scripts/prune_climate_store.py --config test_case/project_config_baseline.yml
    python dev/scripts/prune_climate_store.py --config <cfg> --delete

Not part of a run: this inspects and maintains a project tree
(see dev/reference/dev-repository-layout.md, "Three homes for executables").
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from blueearth_cst.shared.config_composition import (  # noqa: E402
    load_composed_config,
)
from blueearth_cst.shared.data_reuse import RECORD_RELPATH  # noqa: E402
from blueearth_cst.shared.layout_paths import (  # noqa: E402
    ANALYSIS_DIR,
    LEGACY_SOURCE_FORCING_DIR,
    SOURCE_FORCING_DIR,
    historical_store_key,
)
from blueearth_cst.shared.named_forcing_producers import (  # noqa: E402
    store_key_owners,
)
from blueearth_cst.shared.snake_utils import (  # noqa: E402
    historical_window_bounds,
    slugify_window,
)

#: The forcing-store and analysis-extract roots, project-root-relative. Forcing
#: stores left in the pre-t069 folder are never active.
STORE_ROOT = SOURCE_FORCING_DIR
ANALYSIS_ROOT = ANALYSIS_DIR
LEGACY_ROOT = LEGACY_SOURCE_FORCING_DIR


def active_store_keys(config: dict) -> dict[str, set[str]]:
    """Every store folder the composed config resolves to, by root.

    Forcing stores are the forcing sets' keys (``store_key_owners``, the keys
    ``climate_store_rule`` builds); analysis extracts are one default key per
    declared dataset (``analysis_store_rule``). Derived rather than globbed, so
    a key the workflows would not produce counts as an orphan instead of as a
    second active store.
    """
    climate = config["climate"]
    start, end = historical_window_bounds(climate["window"])
    window = slugify_window(start.isoformat(), end.isoformat())
    return {
        STORE_ROOT: {
            key.replace("<window>", window)
            for key in store_key_owners(climate).values()
        },
        ANALYSIS_ROOT: {
            historical_store_key(source, window)
            for source in climate.get("sources") or ()
        },
        LEGACY_ROOT: set(),
    }


def find_orphans(project_dir: Path, active_keys: dict[str, set[str]]) -> list[Path]:
    """Stores under either root that no active key of that root names.

    Only folders holding a store (its extract or record) count; ``_engine/``
    (including the ``previous/`` links a store job keeps) and other
    underscore or dot folders, and ``source_comparison/``, are never stores.
    Before t069 WF0 kept its products inside ``historical/`` stores, so such a
    folder no forcing set names is an orphan with its products.
    """
    orphans = []
    for relative, keys in active_keys.items():
        root = project_dir / relative
        if not root.is_dir():
            continue
        orphans.extend(
            p
            for p in root.iterdir()
            if p.is_dir()
            and not p.name.startswith(("_", "."))
            and p.name not in keys
            and (
                (p / "extract_historical.nc").is_file()
                or (p / RECORD_RELPATH).is_file()
            )
        )
    return sorted(orphans)


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="the --configfile the project was run with",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="actually delete the orphaned stores (default: report only)",
    )
    args = parser.parse_args(argv)

    config = load_composed_config(args.config)

    project_dir = Path(config["project"]["project_dir"])
    active = active_store_keys(config)

    print(f"project        : {project_dir}")
    for relative, keys in active.items():
        print(f"store root     : {project_dir / relative}")
        print(f"active keys    : {', '.join(sorted(keys)) or '-'}")
        if not (project_dir / relative).is_dir():
            print(f"    NOTE     {project_dir / relative} does not exist")
            continue
        for key in sorted(keys):
            if not (project_dir / relative / key).is_dir():
                print(
                    f"    NOTE     {key}/ is absent; the next run that needs it "
                    "extracts it"
                )

    orphans = find_orphans(project_dir, active)
    print(f"orphans        : {len(orphans)}")
    total = 0
    for p in orphans:
        size = _dir_size(p)
        total += size
        print(f"    ORPHAN   {p.parent.name}/{p.name}/  ({size / 1024 / 1024:.1f} MB)")

    if not orphans:
        return 0
    print(f"\nreclaimable    : {len(orphans)} store(s), {total / 1024 / 1024:.1f} MB")

    if not args.delete:
        print("\nDRY RUN — nothing deleted. Re-run with --delete to remove them.")
        print(
            "Note: an orphaned store cannot corrupt a product. Every consumer "
            "declares the ACTIVE store path, resolved from this same config, so "
            "this is disk hygiene only."
        )
        return 0

    for p in orphans:
        shutil.rmtree(p)
        print(f"deleted {p}")
    print(f"\ndeleted {len(orphans)} store(s), reclaimed {total / 1024 / 1024:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
