"""Resolve board-task and standalone scratch, and audit a checkout without following links."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASK = re.compile(r"t[0-9]+", re.IGNORECASE)


def task_id(root: Path) -> str | None:
    branch = subprocess.run(
        ["git", "-C", str(root), "branch", "--show-current"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    match = re.match(r"(?:[^/]+/)?(t[0-9]+)(?:$|[-/])", branch, re.IGNORECASE)
    return match[1].lower() if match else None


def scratch_root(root: Path) -> Path:
    task = task_id(root)
    if task:
        folder = root / "dev/tasks" / task
        if not folder.is_dir():
            raise ValueError(
                f"Board task {task} is unavailable at {folder}. Check the linked board and task access."
            )
        return folder / ".tmp"
    return root / ".tmp/job"


def validate_output(root: Path, output: Path, *, fixture: bool = False) -> None:
    """Require a dedicated child of the owning scratch root or a pytest-managed fixture."""
    path = output.resolve()
    if fixture and path.is_relative_to(root / ".tmp/cache/pytest"):
        parts = path.relative_to(root / ".tmp/cache/pytest").parts
        if len(parts) >= 2 and parts[0].startswith("run-"):
            return
    owner = scratch_root(root)
    # Only the board mount may redirect to another checkout.
    expected = root / ".tmp/job"
    if owner.name == ".tmp":
        expected = (root / "dev/tasks").resolve() / owner.parent.name / ".tmp"
    elif not path.is_relative_to(root / ".tmp"):
        board = (root / "dev/tasks").resolve()
        if path.is_relative_to(board):
            parts = path.relative_to(board).parts
            if (
                len(parts) >= 3
                and TASK.fullmatch(parts[0])
                and parts[1] == ".tmp"
                and (board / parts[0]).is_dir()
            ):
                return
    if owner.resolve() == expected and path.is_relative_to(expected):
        parts = path.relative_to(expected).parts
        if parts and (
            owner.name != "job"
            or (parts[0] != "previous" and not TASK.fullmatch(parts[0]))
        ):
            return
    raise ValueError(
        f"Choose a dedicated output under {owner} for the executing checkout."
    )


def misplaced(root: Path) -> list[Path]:
    temp = root / ".tmp"
    if not temp.exists():
        return []
    if temp.is_symlink() or temp.is_junction():
        return [temp]
    paths = [p for p in temp.iterdir() if p.name not in {"job", "cache"}]
    job = temp / "job"
    if job.is_symlink() or job.is_junction():
        paths.append(job)
    elif job.is_dir():
        paths.extend(p for p in job.iterdir() if TASK.fullmatch(p.name))
    return sorted(paths)


if __name__ == "__main__":
    offenders = misplaced(ROOT)
    for path in offenders:
        print(path.relative_to(ROOT))
    sys.exit(bool(offenders))
