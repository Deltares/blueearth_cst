"""Shared file boundaries for the local results viewers."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

DEFAULT_OUTPUT = "interactive_viewer.html"


def local_reason(error: BaseException, root: Path) -> str:
    """Describe a saved-result failure without leaking the checkout path."""
    if isinstance(error, OSError):
        file = Path(error.filename).name if error.filename else None
        return f"{file}: {error.strerror}" if file else str(error)
    message = str(error)
    for prefix in (str(root), root.as_posix()):
        message = message.replace(prefix, "")
    return message


def confined(path: Path, root: Path) -> Path:
    """Reject paths resolved outside the product's owning directory."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside its result directory: {path.name}")
    return resolved


def document(path: Path) -> dict:
    """Read a JSON object from a retained result."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def relative_href(path: Path, output: Path) -> str:
    """Encode a local link from the generated page's directory."""
    relative = Path(os.path.relpath(path.resolve(), output.parent.resolve()))
    return "/".join(quote(part, safe="") for part in relative.parts)


def check_output(output: Path, project: Path, template: str) -> None:
    """Allow fresh HTML or refresh an existing page made by this viewer."""
    if (
        output.suffix.lower() != ".html"
        or output.name.endswith((".", " "))
        or output.name.split(".")[0].upper()
        in {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"{stem}{digit}" for stem in ("COM", "LPT") for digit in "123456789¹²³"),
        }
        or ":" in output.name
    ):
        raise ValueError("Choose an .html output file")
    if output.is_symlink() or output.is_junction():
        raise ValueError(f"Choose an output that is not a link: {output}")
    resolved = output.resolve()
    if output.absolute().is_relative_to(project) and not resolved.is_relative_to(
        project
    ):
        raise ValueError(f"Choose an output outside the linked directory: {output}")
    if resolved.is_relative_to(project) and resolved != project:
        parts = tuple(part.casefold() for part in resolved.relative_to(project).parts)
        inside_results = (
            len(parts) == 4 and parts[0] == "experiments" and parts[2] == "results"
        )
        if (
            inside_results
            and parts[3] == DEFAULT_OUTPUT
            and template == "project-viewer.html"
        ):
            raise ValueError(
                "Choose a project output different from the experiment viewer"
            )
        if parts[0] in {"data", "models", "scenarios", "config", "logs", "_engine"} or (
            parts[0] == "experiments" and not inside_results
        ):
            raise ValueError(f"Choose an output outside scientific results: {output}")
    if output.exists():
        # The explorer's earlier title still identifies explorers written before the rename.
        titles, marker = {
            "project-viewer.html": (
                ("Project results | BlueEarth CST",),
                'id="project-viewer-data"',
            ),
            "annual-viewer.html": (
                ("Response surface explorer", "Climate Surface Explorer"),
                'id="data"',
            ),
        }[template]
        with output.open(encoding="utf-8") as stream:
            existing = stream.read(64 * 1024)
        if (
            not any(f"<title>{title}</title>" in existing for title in titles)
            or marker not in existing
        ):
            raise ValueError(
                f"Choose an output that does not replace another file: {output}"
            )


def write_html(output: Path, template: str, slot: str, data: dict) -> None:
    """Render escaped JSON and replace the destination only after a complete write."""
    source = Path(__file__).with_name(template).read_text(encoding="utf-8")
    if source.count(slot) != 1:
        raise ValueError(f"Expected one data slot in {template}")
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    publish_html(output, source.replace(slot, payload))


def publish_html(output: Path, rendered: str) -> None:
    """Atomically publish a fully rendered, UTF-8 offline page."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(rendered.encode("utf-8"))
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
