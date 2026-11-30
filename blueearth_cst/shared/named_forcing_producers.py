"""WF0/WF1 producer helpers for named forcing recipes: climate stores.

Separate from ``named_forcings`` so WF4's identity-bearing readers of the
recipe layout do not import the forcing normalizer.
"""

from __future__ import annotations

from collections.abc import Mapping


def forcing_store_sources(climate: Mapping[str, object]) -> frozenset[str]:
    """Sources a declared named recipe extracts into the plain source store.

    A recipe with its source's default extraction shares the
    ``<source>_<window>`` folder with that source's comparison candidate. Every
    declarer of that folder must then use the full forcing contract, or WF0 and
    WF1 re-extract it against each other. Legacy projects return an empty set.
    Recipes resolve as in :func:`_resolved_recipes`.
    """
    from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe

    sources = set()
    for recipe in _resolved_recipes(climate).values():
        source = recipe["selected"]
        default = normalize_forcing_recipe(source).extraction_fingerprint
        if (
            normalize_forcing_recipe(
                source, recipe.get("forcing")
            ).extraction_fingerprint
            == default
        ):
            sources.add(source)
    return frozenset(sources)


def external_store_supply(
    climate: Mapping[str, object], source: str
) -> tuple[object, str] | None:
    """``(forcing, prepared_store_dir)`` of the set supplying ``source`` externally.

    WF0 compares one store per dataset. When every declared set selecting
    ``source`` names a ``prepared_store_dir``, nothing extracts that dataset,
    so its external store (``<source>_<window>_external``) is the one compared,
    declared with the same recipe as WF1's. Returns None when any set extracts
    ``source`` or none declares it. Raises ValueError when two sets supply it
    externally, as composition does: one source holds one external store.
    """
    supplied, extracted = [], False
    for name, recipe in _resolved_recipes(climate).items():
        if recipe["selected"] != source:
            continue
        if recipe.get("prepared_store_dir"):
            supplied.append((name, recipe.get("forcing"), recipe["prepared_store_dir"]))
        else:
            extracted = True
    if len(supplied) > 1:
        names = ", ".join(f"climate.forcings.{name}" for name, _, _ in supplied)
        raise ValueError(
            f"{names} all supply an external {source} store (prepared_store_dir); "
            "a case holds one external store per dataset"
        )
    if extracted or not supplied:
        return None
    return supplied[0][1], supplied[0][2]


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
