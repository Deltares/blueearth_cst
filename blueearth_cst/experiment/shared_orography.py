"""Project-owned immutable orography copies for WF4 preparation bindings."""

import os
import re
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path, PureWindowsPath
from typing import Any

from blueearth_cst.shared.layout_paths import require_readable_name
from blueearth_cst.shared.provenance import file_sha256, short_digest
from blueearth_cst.shared.workflow_config_snapshot import (
    file_reference,
    resolve_file_reference,
)

#: Accepted folder forms, newest first: ``engine`` is
#: ``data/climate/ancillary/_engine/<source>/<digest12>/`` (t055), and the
#: legacy ``short`` (``ancillary/<source>/<digest12>/``) and ``full``
#: (64-character, before 2026-09-24) forms stay readable because retained
#: experiments reference them.
FORMS = ("engine", "short", "full")


def _target(
    project_root: Path,
    source_name: str,
    digest: str,
    basename: str,
    *,
    form: str = "engine",
) -> Path:
    """Construct an accepted content-addressed project path of ``form``.

    Content-addressed copies live under the ancillary unit's ``_engine/``, so
    no digest names a user-facing folder (dev-naming-conventions).
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]*", source_name):
        raise ValueError("orography source name must be a registered simple token")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("orography content digest must be full lowercase SHA-256")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.nc", basename):
        raise ValueError("orography basename must be a single netCDF filename")
    if (
        basename in {".", ".."}
        or basename.rstrip(" .") != basename
        or PureWindowsPath(basename).is_reserved()
    ):
        raise ValueError("orography basename is not portable")
    if form not in FORMS:
        raise ValueError(f"unknown orography folder form {form!r}")
    folder = digest if form == "full" else short_digest(digest)
    relative = f"{source_name}/{folder}/{basename}"
    if form == "engine":
        relative = require_readable_name(f"_engine/{relative}", "orography copy")
    return Path(project_root).resolve() / "data" / "climate" / "ancillary" / relative


def publish_shared_orography(
    source: Path,
    project_root: Path,
    *,
    source_name: str,
    basename: str,
    describe: Callable[[Path], Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy a checked source once, refusing changed bytes at an occupied path.

    Returns its project-relative FileRef and physical descriptor. The caller
    records both in the WF4 forcing-preparation document. A copy already in
    the project under a legacy form is used as is, so a continuing experiment
    keeps its retained elevation catalog; new copies go under ``_engine/``.
    """
    source = Path(source).resolve(strict=True)
    digest = file_sha256(source)
    descriptor = dict(describe(source))
    target = next(
        (
            candidate
            for candidate in (
                _target(project_root, source_name, digest, basename, form=form)
                for form in FORMS[1:]
            )
            if candidate.is_file() and not candidate.is_symlink()
        ),
        _target(project_root, source_name, digest, basename),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.parent.resolve().is_relative_to(Path(project_root).resolve()):
        raise ValueError("shared orography directory escapes the project")
    if not target.exists():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, suffix=".nc", delete=False
            ) as handle:
                temporary = Path(handle.name)
                with source.open("rb") as reader:
                    while chunk := reader.read(1024 * 1024):
                        handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if (
                file_sha256(temporary) != digest
                or dict(describe(temporary)) != descriptor
            ):
                raise ValueError("staged orography differs from its source")
            try:
                os.link(temporary, target)
            except FileExistsError:
                pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if target.is_symlink() or file_sha256(target) != digest:
        raise ValueError("shared orography target differs from content identity")
    if dict(describe(target)) != descriptor:
        raise ValueError("shared orography descriptor differs from source")
    return file_reference(target, "project_root", Path(project_root)), descriptor


def resolve_shared_orography(
    project_root: Path,
    reference: Mapping[str, Any],
    descriptor: Mapping[str, Any],
    *,
    source_name: str,
    basename: str,
    describe: Callable[[Path], Mapping[str, Any]],
) -> Path:
    """Validate an experiment elevation FileRef and its physical descriptor."""
    if reference["path_base"] != "project_root":
        raise ValueError("shared orography reference must be project-root anchored")
    expected = {
        _target(
            project_root,
            source_name,
            reference["sha256"],
            basename,
            form=form,
        )
        for form in FORMS
    }
    observed = resolve_file_reference(reference, {"project_root": Path(project_root)})
    if observed not in expected or dict(describe(observed)) != dict(descriptor):
        raise ValueError("shared orography path or descriptor differs")
    return observed


def relative_hydromt_uri(
    catalog_path: Path, reference: Mapping[str, Any], project_root: Path
) -> str:
    """Build a native HydroMT URI anchored at the retained catalog directory."""
    target = resolve_file_reference(reference, {"project_root": Path(project_root)})
    catalog_parent = Path(catalog_path).resolve().parent
    if not catalog_parent.is_relative_to(Path(project_root).resolve()):
        raise ValueError("HydroMT catalog is outside the project")
    return Path(os.path.relpath(target, catalog_parent)).as_posix()


def resolve_hydromt_uri(
    catalog_path: Path,
    uri: str,
    reference: Mapping[str, Any],
    project_root: Path,
) -> Path:
    """Check an upstream-native relative URI against the CST FileRef target."""
    if type(uri) is not str or not uri or ":" in uri or "\\" in uri:
        raise ValueError("HydroMT elevation URI must be relative POSIX syntax")
    target = resolve_file_reference(reference, {"project_root": Path(project_root)})
    resolved = (Path(catalog_path).resolve().parent / uri).resolve(strict=True)
    if resolved != target:
        raise ValueError("HydroMT elevation URI differs from checked FileRef")
    return resolved
