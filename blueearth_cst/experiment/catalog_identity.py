"""Catalog source identity for admission, without loading data adapters."""

import json
import logging
import os
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any


def root_identity(locator: str | Path) -> str:
    """Anchor local roots to the run directory; preserve remote locators."""
    if not isinstance(locator, (str, Path)) or not str(locator):
        raise ValueError("catalog root must be a nonempty path or URI")
    if "://" in str(locator):
        return str(locator)
    return Path(os.path.abspath(locator)).as_posix()


def catalog_input(document: dict[str, Any], source: Path) -> dict[str, Any]:
    """Record YAML and its root context; consumers own HydroMT validation.

    Only the standard catalog root precedence is inspected: explicit root,
    first available candidate root, or the catalog's own directory. Source
    expansion, driver defaults and adapter validation belong to HydroMT.
    """
    if not isinstance(document, dict):
        raise ValueError(f"catalog must contain a YAML mapping: {source}")
    meta = document.get("meta", {})
    if not isinstance(meta, dict):
        raise ValueError(f"catalog meta must contain a mapping: {source}")
    root = meta.get("root", source.parent)
    if "root" not in meta and "roots" in meta:
        roots = meta["roots"]
        if not isinstance(roots, list) or any(not isinstance(r, str) for r in roots):
            raise ValueError(f"catalog roots must contain a list of paths: {source}")
        root = next(
            (candidate for candidate in roots if os.path.exists(candidate)), None
        )
        if root is None:
            raise ValueError(f"no catalog candidate root exists: {source}")
    return {"document": document, "root": root_identity(root)}


def legacy_catalog_input(value: dict[str, Any]) -> dict[str, Any]:
    """Project a retained v1 catalog for comparison without rewriting its bytes."""
    if set(value) != {"document", "resolved_sources"}:
        raise ValueError("legacy catalog lacks its document and resolved sources")
    resolved = value["resolved_sources"]
    if not isinstance(resolved, dict) or not isinstance(resolved.get("meta"), dict):
        raise ValueError("legacy catalog lacks its retained root context")
    root = resolved["meta"].get("root")
    return {"document": value["document"], "root": root_identity(root)}


def resolved_catalog_bindings(
    catalog, names: Iterable[str], *, locators: bool = True
) -> dict[str, Any]:
    """Project the entries HydroMT selects, including their effective locators.

    ``locators=False`` keeps each entry's declared ``uri`` instead of its
    root-resolved one, for a consumer that hashes the content of every file it
    reads through the catalog: its binding then survives a move of the data root.
    """
    from blueearth_cst.shared.forcing_data import selected_source_entry

    bindings = {}
    for name in sorted({name for name in names if isinstance(name, str)}):
        try:
            source = catalog.get_source(name)
        except KeyError:
            bindings[name] = None
            continue
        entry = selected_source_entry(catalog, name)
        entry.pop("root", None)
        entry["uri"] = str(source.full_uri if locators else source.uri).replace(
            "\\", "/"
        )
        for key in (
            "notes",
            "paper_doi",
            "paper_ref",
            "source_license",
            "source_url",
            "url",
            "license",
            "category",
            "history",
            "processing_notes",
        ):
            entry.get("metadata", {}).pop(key, None)
        bindings[name] = entry
    # Snakemake compares the representation of params, including key order.
    return json.loads(json.dumps(bindings, sort_keys=True, allow_nan=False))


@contextmanager
def _quiet_catalog_parsing() -> Iterator[None]:
    """Keep identity-only catalog parses off the console; warnings still pass."""
    logger = logging.getLogger("hydromt.data_catalog.data_catalog")
    level = logger.level
    logger.setLevel(max(logging.WARNING, logger.getEffectiveLevel()))
    try:
        yield
    finally:
        logger.setLevel(level)


def bindings_from_catalog_documents(documents, names: Iterable[str]) -> dict[str, Any]:
    """Resolve archived catalogs in their original order and root context."""
    import hydromt

    with _quiet_catalog_parsing():
        catalog = hydromt.DataCatalog()
        for item in documents:
            catalog.from_dict(deepcopy(item["document"]), root=item["root"])
    return resolved_catalog_bindings(catalog, names)


def _identity_root(path: str) -> str | None:
    """HydroMT's root precedence, falling back to the first declared root.

    HydroMT refuses a catalog whose candidate roots are all absent. Identity
    only names locators and reads no data, so a machine without the data
    mirror (CI, a dry run elsewhere) keys on the first declared root rather
    than failing DAG construction. ``None`` leaves HydroMT's catalog-directory
    default in place.
    """
    import yaml

    with open(path, encoding="utf-8") as handle:
        meta = (yaml.safe_load(handle) or {}).get("meta") or {}
    if "root" in meta:
        return meta["root"]
    roots = meta.get("roots") or []
    existing = next((root for root in roots if os.path.exists(root)), None)
    return existing or next(iter(roots), None)


@lru_cache(maxsize=8)
def _load_catalog(signature):
    import hydromt

    with _quiet_catalog_parsing():
        catalog = hydromt.DataCatalog()
        for path, _, _ in signature:
            catalog.from_yml(path, root=_identity_root(path))
        return catalog


def bindings_from_catalog_files(
    catalogs: str | os.PathLike | Sequence[str | os.PathLike],
    names: Iterable[str],
    *,
    locators: bool = True,
) -> dict[str, Any] | None:
    """Reuse a parsed local stack across rules during DAG construction."""
    paths = [catalogs] if isinstance(catalogs, (str, os.PathLike)) else catalogs
    signature = []
    for value in paths:
        path = Path(value)
        if not path.is_file():
            return None
        stat = path.stat()
        signature.append((str(path.resolve()), stat.st_mtime_ns, stat.st_size))
    return resolved_catalog_bindings(
        _load_catalog(tuple(signature)), names, locators=locators
    )
