"""Report and optionally delete orphaned historical climate stores.

Sibling of ``prune_series_cache.py``, which covers the WF2 *series* class only.
That script's contract is keyed to the CMIP6 series filename grammar under
``data/climate/projections/<clim_project>/scalar/``; the historical store is a
different artifact class in a different tree with a different key, so it gets
its own script rather than a second mode in that one.

**Why orphans happen here.**
``data/climate/historical/<source>_<start>_<end>[_<forcing set>][_external]/``
is a readable cache key, not multi-window support (R09 design Finding 3,
`dev/records/milestones/r09/migration_project-tree.md`): every forcing set and
comparison sharing a source's default extraction and the window reuse one store.
Changing ``climate.window``, dropping a forcing set or a dataset mints no key for
the old folder and strands it. A store job replaces a changed store at the same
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
(see AGENTS.md, "Three homes for executables").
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
from blueearth_cst.shared.layout_paths import historical_store_key  # noqa: E402
from blueearth_cst.shared.named_forcing_producers import (  # noqa: E402
    external_store_supply,
    store_key_owners,
)
from blueearth_cst.shared.snake_utils import (  # noqa: E402
    historical_window_bounds,
    slugify_window,
)

#: The store root, project-root-relative.
STORE_ROOT = "data/climate/historical"


def active_store_keys(config: dict) -> set[str]:
    """Every store folder the composed config resolves to.

    The forcing sets' stores (``named_forcing_producers.store_key_owners``,
    the keys ``climate_store_rule`` builds) and the stores WF0 compares. Derived rather than globbed, so a key the workflows
    would not produce counts as an orphan instead of as a second active store.
    """
    climate = config["climate"]
    start, end = historical_window_bounds(climate["window"])
    window = slugify_window(start.isoformat(), end.isoformat())
    keys = {
        key.replace("<window>", window) for key in store_key_owners(climate).values()
    }
    # WF0's other compared datasets (`analyze_climate.smk`, `_candidate_store`):
    # the default store, unless only external sets supply the dataset.
    keys.update(
        historical_store_key(source, window)
        for source in climate.get("sources") or ()
        if source != climate.get("selected")
        and external_store_supply(climate, source) is None
    )
    return keys


def find_orphans(project_dir: Path, active_keys: set[str]) -> list[Path]:
    """Stores under ``data/climate/historical/`` that no active key names.

    Only folders holding a store (its extract or record) count; ``_engine/``
    (including the ``previous/`` links a store job keeps) and other
    underscore or dot folders, and ``source_comparison/``, are never stores.
    """
    root = project_dir / STORE_ROOT
    if not root.is_dir():
        return []
    return sorted(
        p
        for p in root.iterdir()
        if p.is_dir()
        and not p.name.startswith(("_", "."))
        and p.name not in active_keys
        and ((p / "extract_historical.nc").is_file() or (p / RECORD_RELPATH).is_file())
    )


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
    root = project_dir / STORE_ROOT

    print(f"project        : {project_dir}")
    print(f"store root     : {root}")
    print(f"active keys    : {', '.join(sorted(active))}")

    if not root.is_dir():
        print(f"nothing to do: {root} does not exist")
        return 0

    for key in sorted(active):
        if not (root / key).is_dir():
            print(
                f"    NOTE     {key}/ is absent; the next run that needs it extracts it"
            )

    orphans = find_orphans(project_dir, active)
    print(f"orphans        : {len(orphans)}")
    total = 0
    for p in orphans:
        size = _dir_size(p)
        total += size
        print(f"    ORPHAN   {p.name}/  ({size / 1024 / 1024:.1f} MB)")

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
