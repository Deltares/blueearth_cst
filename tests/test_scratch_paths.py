from pathlib import Path

import pytest

from dev.scripts import scratch_paths as scratch


def test_board_branch_requires_its_task_scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(scratch, "task_id", lambda root: "t063")
    task = tmp_path / "dev/tasks/t063"
    with pytest.raises(ValueError, match="unavailable"):
        scratch.scratch_root(tmp_path)
    task.mkdir(parents=True)
    scratch.validate_output(tmp_path, task / ".tmp/pytest/run1")
    for bad in (".tmp/job/test", ".tmp/job/t063/test", "dev/tasks/t064/.tmp/test"):
        with pytest.raises(ValueError):
            scratch.validate_output(tmp_path, tmp_path / bad)


def test_job_placement_and_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(scratch, "task_id", lambda root: None)
    for relative in (
        ".tmp/job/t063",
        ".tmp/job/console",
        ".tmp/cache",
        ".tmp/publications",
    ):
        (tmp_path / relative).mkdir(parents=True)
    scratch.validate_output(tmp_path, tmp_path / ".tmp/job/console")
    for bad in (
        ".tmp/job",
        ".tmp/job/previous/test",
        ".tmp/job/t063/test",
        ".tmp/publications",
    ):
        with pytest.raises(ValueError):
            scratch.validate_output(tmp_path, tmp_path / bad)
    assert [p.relative_to(tmp_path) for p in scratch.misplaced(tmp_path)] == [
        Path(".tmp/job/t063"),
        Path(".tmp/publications"),
    ]
