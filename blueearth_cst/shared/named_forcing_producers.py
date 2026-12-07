"""WF1/WF3 producer helpers for named forcing recipes: climate stores.

Separate from ``named_forcings`` so WF4's identity-bearing readers of the
recipe layout do not import the forcing normalizer.
"""

from __future__ import annotations

from collections.abc import Mapping


def store_key_owners(climate: Mapping[str, object]) -> dict[str, str]:
    """The store folder each named forcing set mints, by set name.

    Keys follow ``layout_paths.historical_store_key``: sets with their
    source's default extraction share ``<source>``, and a changed extraction
    adds the set's name; ``<window>`` stands for the shared window slug. Raises
    ValueError naming both sets when two sets with different recipes would
    write one folder. Recipes resolve as in :func:`_resolved_recipes`.
    """
    from blueearth_cst.shared.forcing_recipe import (
        is_default_extraction,
        normalize_forcing_recipe,
    )
    from blueearth_cst.shared.named_forcings import active_forcing_name

    declared = _resolved_recipes(climate)
    if not declared and isinstance(climate.get("selected"), str):
        # One forcing set: composition keeps it in the single-recipe form.
        declared = {active_forcing_name(climate) or climate["selected"]: climate}
    owners: dict[str, str] = {}
    recipes: dict[str, tuple] = {}
    keys: dict[str, str] = {}
    for name, recipe in declared.items():
        source = recipe["selected"]
        prepared = recipe.get("prepared_store_dir")
        normalized = normalize_forcing_recipe(source, recipe.get("forcing"))
        suffix = "" if is_default_extraction(normalized) else f"_{name}"
        if prepared:
            suffix += "_external"
        key = f"{source}_<window>{suffix}"
        identity = (normalized.extraction_fingerprint, prepared)
        if key in owners and recipes[key] != identity:
            raise ValueError(
                f"climate.forcings.{owners[key]} and climate.forcings.{name} "
                f"would both write the historical store folder {key!r}; "
                "rename one forcing set"
            )
        owners.setdefault(key, name)
        recipes.setdefault(key, identity)
        keys[name] = key
    return keys


def _resolved_recipes(climate: Mapping[str, object]) -> dict[str, Mapping]:
    """Named recipes in their internal form (``selected``, ``forcing``, ...).

    Comparison entries (WF0) receive recipes in their public, unvalidated form;
    those are resolved here. A draft that does not resolve is skipped: WF1
    refuses such a configuration, so it declares no store for it.
    """
    from blueearth_cst.shared.forcing_recipe import resolve_climate_forcing

    resolved = {}
    for name, recipe in (climate.get("forcings") or {}).items():
        if "selected" not in recipe:
            try:
                recipe, _ = resolve_climate_forcing(
                    {
                        "sources": climate.get("sources", []),
                        "forcing": recipe["forcing"],
                    },
                    required=True,
                    notices=False,
                )
            except ValueError:
                continue
        resolved[name] = recipe
    return resolved
