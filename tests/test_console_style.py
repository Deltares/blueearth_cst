"""Canonical workflow orientation, literal commands and logger lifecycle."""

import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from blueearth_cst.shared import console_style as cs


@pytest.fixture
def presentation(monkeypatch):
    for name, value in {
        "_ENGINE_ARGV": [
            "snakemake",
            "all",
            "--cores",
            "3",
            "--configfile",
            "captured config.yml",
        ],
        "_RULE_NUMBERS": {"fetch": "2.03", "analysis": "2.05"},
        "_PRE_DAG_STEPS": {},
        "_AFTER_CHECKPOINT_RULES": {},
        "_PLANNED_FROM": {},
        "_INPUT_CHECKS": [],
        "_COUNTED_INPUT_CHECKS": set(),
        "_DEFERRED_WARNINGS": [],
        "_HEADER_PRINTED": False,
        "_RUN_HEADER": (
            "wf2 analyze_projections",
            "/project",
            "/source config.yml",
            {"cores": 3, "period": "1995–2014"},
        ),
    }.items():
        monkeypatch.setattr(cs, name, value)
    sink = io.StringIO()
    base = logging.StreamHandler(sink)
    base.setFormatter(logging.Formatter("%(message)s"))
    return cs._ConsoleHandler(base), sink


def emit(handler, message, event=None, **fields):
    record = logging.LogRecord("snakemake", logging.INFO, "", 0, message, (), None)
    record.event = event
    record.__dict__.update(fields)
    handler.emit(record)


def test_commands_quote_literal_arguments_for_both_shells():
    arguments = ["snakemake", "a b", "a'b", "$literal", "`literal", "c:\\case\\x.yml"]
    assert shlex.split(cs.shell_command(arguments, powershell=False)) == arguments
    assert (
        cs.shell_command(arguments, powershell=True)
        == "snakemake 'a b' 'a''b' '$literal' '`literal' c:\\case\\x.yml"
    )


@pytest.mark.parametrize(
    "argument", ["@splat", "#comment", "a,b", "{x}", "--%", "--", "~"]
)
def test_powershell_quotes_every_argument_outside_the_bare_whitelist(argument):
    assert cs.shell_command(["snakemake", argument], powershell=True) == (
        "snakemake '" + argument + "'"
    )


def test_a_quoted_program_takes_the_powershell_call_operator():
    assert (
        cs.shell_command(["C:\\Program Files\\x.exe", "-c", "3"], powershell=True)
        == "& 'C:\\Program Files\\x.exe' -c 3"
    )
    assert cs.shell_command(["snakemake", "-c", "3"], powershell=True) == (
        "snakemake -c 3"
    )


def test_embedded_api_does_not_invent_a_command_from_private_process_args(monkeypatch):
    monkeypatch.setattr(cs, "_ENGINE_ARGV", None)
    monkeypatch.setattr(sys, "argv", ["pytest", "private-argument", "--dry-run"])
    output = cs.run_header("wf0", "/project")
    assert "Unavailable (embedded API invocation)" in output
    assert "private-argument" not in output and "pytest" not in output
    assert "DRY RUN" not in output


@pytest.mark.parametrize(
    "entry",
    [
        "C:/env/Lib/site-packages/snakemake/__main__.py",
        "/env/lib/snakemake/__main__.py",
        "C:\\env\\Scripts\\snakemake.exe",
    ],
)
def test_native_entrypoints_retain_actual_cli_arguments(monkeypatch, entry):
    monkeypatch.setattr(cs, "_ENGINE_ARGV", None)
    monkeypatch.setattr(sys, "argv", [entry, "all", "-np"])
    assert cs.engine_command() == ["snakemake", "all", "-np"]
    assert cs._dry_run()


@pytest.mark.process_isolation
@pytest.mark.parametrize("multiline", [False, True])
def test_powershell_command_round_trips_literal_arguments(multiline):
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("PowerShell unavailable")
    arguments = [
        "space here",
        "apostrophe's",
        "$literal",
        "`literal",
        'quote"here',
        "@splat",
        "a,b",
        "{x}",
        "bare-value.yml",
        "--configfile",
        "after config",
    ]
    command = cs.shell_command(
        [
            sys.executable,
            "-c",
            "import json, sys; print(json.dumps(sys.argv[1:]))",
            *arguments,
        ],
        powershell=True,
        multiline=multiline,
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=30,
    )
    assert json.loads(result.stdout) == arguments


@pytest.mark.parametrize("powershell", [False, True])
def test_multiline_command_puts_only_the_configfile_on_its_own_line(powershell):
    """Argv order is kept: what follows the config value stays on its line."""
    arguments = [
        "snakemake",
        "all",
        "-c",
        "3",
        "--configfile",
        "case config.yml",
        "--keep-going",
    ]
    output = cs.shell_command(arguments, powershell=powershell, multiline=True)
    mark = "`" if powershell else "\\"
    assert output.splitlines() == [
        f"snakemake all -c 3 {mark}",
        "  --configfile 'case config.yml' --keep-going",
    ]
    if not powershell:
        assert shlex.split(output.replace("\\\n", "")) == arguments


def test_a_command_without_a_configfile_stays_on_one_line():
    output = cs.shell_command(["snakemake", "all", "-c", "3"], multiline=True)
    assert output == "snakemake all -c 3"


def test_engine_command_prints_windows_paths_with_forward_slashes(presentation):
    """Copy-pasteable in PowerShell and spelled like every other console path."""
    cs.set_engine_command(
        ["snakemake", "all", "--configfile", r"C:\cases\ruhr\project.yml"]
    )
    output = "\n".join(line for line, _ in cs.opening_block("wf1", "/project"))
    assert "C:/cases/ruhr/project.yml" in output
    assert "\\cases" not in output


def test_child_command_display_preserves_credential_redaction(presentation):
    cs.set_engine_command(
        [
            "snakemake",
            "--config",
            "api_token=secret-value",
            "--password",
            "pw-secret",
            "ordinary=$literal",
        ]
    )
    output = "\n".join(line for line, _ in cs.opening_block("wf2", "/project"))
    assert "secret-value" not in output and "pw-secret" not in output
    assert "api_token=<redacted>" in output and "ordinary=$literal" in output
    assert output.count("snakemake") == 1
    assert "Single-line command" not in output


def test_opening_groups_checks_before_explicit_plan(presentation, monkeypatch):
    handler, sink = presentation
    warnings = []
    monkeypatch.setattr(cs, "note_warning", warnings.append)
    cs.defer_input_check(
        "fetch", "Availability partially verified", ["Checked during fetching: kin."]
    )
    emit(handler, "Job stats:\nfetch 2\nanalysis 1\nall 1\ntotal 4", "run_info")
    output = sink.getvalue()
    sections = [
        "wf2 analyze_projections",
        "Snakemake command",
        "Input checks",
        "Work plan",
        "Run settings",
        "Paths",
        "Execution log",
    ]
    assert [output.index(section) for section in sections] == sorted(
        output.index(section) for section in sections
    )
    assert re.search(r"^status +rule +jobs$", output, re.MULTILINE)
    assert "3 jobs in 2 rules" in output
    # The first job row follows the Execution log heading directly.
    assert "Execution log\n" in output and "Execution log\n\n" not in output
    # Cores are stated once, by the command's own `--cores`.
    continuation = "`" if os.name == "nt" else "\\"
    assert output.count("cores") == 1
    assert f"snakemake all --cores 3 {continuation}\n" in output
    assert "WARN  Availability partially verified" in output
    assert warnings == ["resolution"]
    cs.opening_block("wf2 analyze_projections", "/project", counts={"fetch": 2})
    assert warnings == ["resolution"]


@pytest.mark.parametrize("flag", ["--dry-run", "-np"])
def test_dry_run_has_plan_without_execution_rows(presentation, monkeypatch, flag):
    handler, sink = presentation
    monkeypatch.setattr(cs, "_ENGINE_ARGV", ["snakemake", "all", flag])
    emit(handler, "Job stats:\nanalysis 1\nall 1\ntotal 2", "run_info")
    emit(
        handler,
        "would execute",
        "job_info",
        rule_name="analysis",
        rule_msg="Rule 2.05: analysis",
        jobid=0,
    )
    output = sink.getvalue()
    assert output.index("DRY RUN") < output.index("Work plan")
    assert "Planning complete" in output and "No jobs executed" in output
    assert "Execution log" not in output and "would execute" not in output
    assert " - RUN " not in output


@pytest.mark.parametrize("width", [50, 80, 120])
@pytest.mark.parametrize("noop", [False, True])
def test_forcing_settings_belong_to_consumer_header(
    presentation, monkeypatch, width, noop
):
    handler, sink = presentation
    monkeypatch.setattr(cs, "_RUN_HEADER", ("wf1 build_model", "/project", None, {}))
    monkeypatch.setenv(
        cs.HISTORICAL_FORCING_ENV,
        json.dumps(
            [
                "Rainfall dataset: ERA5 (configured)",
                "Temperature and PET dataset: ERA5 (configured)",
                "Required inputs: rainfall; mean/min/max temperature; sea-level pressure",
            ]
        ),
    )
    monkeypatch.setenv("COLUMNS", str(width))
    if noop:
        emit(
            handler,
            "Nothing to be done (all requested files are present and up to date).",
        )
    else:
        emit(handler, "Job stats:\nanalysis 1\nall 1\ntotal 2", "run_info")
    output = sink.getvalue()
    title = "Historical forcing settings"
    end = "Up to date" if noop else "Paths"
    assert output.index("wf1 build_model") < output.index("Snakemake command")
    assert output.index("Snakemake command") < output.index(title) < output.index(end)
    if not noop:
        assert (
            output.index("Snakemake command")
            < output.index("Work plan")
            < output.index(title)
        )
    assert output.count(title) == 1
    section = output[output.index(title) : output.index(end)]
    assert not any(line.startswith(">") for line in section.splitlines())
    assert max(map(len, section.splitlines())) < min(width, 102)
    if width == 50:
        assert "Rainfall dataset\n  ERA5 (configured)" in section
    else:
        assert re.search(
            r"^Rainfall dataset +ERA5 \(configured\)$", section, re.MULTILINE
        )


def test_noop_is_compact_and_suppresses_acquisition_check(presentation):
    handler, sink = presentation
    cs.defer_input_check("fetch", "must not show", [])
    emit(
        handler, "Nothing to be done (all requested files are present and up to date)."
    )
    output = sink.getvalue()
    assert "wf2 analyze_projections" in output and "Snakemake command" in output
    assert "Up to date — no jobs scheduled" in output
    assert all(
        text not in output
        for text in (
            "Input checks",
            "must not show",
            "Work plan",
            "Run settings",
            "Paths",
            "Execution log",
        )
    )


def test_startup_none_and_native_planning_footer_are_not_terminal_rows(
    presentation, monkeypatch
):
    handler, sink = presentation
    monkeypatch.setattr(cs, "_ENGINE_ARGV", ["snakemake", "--dry-run"])
    emit(handler, None, "resources_info")
    emit(handler, "Reasons:\n input files updated by another job")
    emit(handler, "This was a dry-run (flag -n).")
    assert sink.getvalue() == ""
    monkeypatch.setattr(cs, "_ENGINE_ARGV", ["snakemake", "--dry-run", "--verbose"])
    emit(handler, "Reasons:\n input files updated by another job")
    assert "Reasons:" in sink.getvalue()


def test_checkpoint_rules_and_completed_planning_are_not_reuse(
    presentation, monkeypatch
):
    monkeypatch.setattr(cs, "_PRE_DAG_STEPS", {"prepare": "2.01"})
    monkeypatch.setattr(cs, "_AFTER_CHECKPOINT_RULES", {"analysis": 4})
    head, rows = cs._plan_lines({"fetch": 1, "all": 1})
    texts = [row.split() for row, _ in rows]
    assert ["done", "prepare", "-"] in texts
    assert ["run", "analysis", "4"] in texts
    assert "0 rules up to date" in head and head.startswith("5 jobs")


def test_deferred_factory_is_idempotent_and_retains_signature_and_file_handler(
    monkeypatch,
):
    import snakemake.logging

    calls = []

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        base = logging.StreamHandler(io.StringIO())
        base.name = "DefaultStreamHandler"
        return base

    manager = SimpleNamespace(queue_listener=None, _default_streamhandler=factory)
    monkeypatch.setattr(snakemake.logging, "logger_manager", manager)
    monkeypatch.setattr(cs, "_CONSOLE_STYLE_ACTIVE", False)
    monkeypatch.setattr(cs, "_CONSOLE_STYLE_PENDING", False)
    assert cs.install_console_style() is False
    registered = manager._default_streamhandler
    assert cs._CONSOLE_STYLE_PENDING and not cs._CONSOLE_STYLE_ACTIVE
    assert cs.install_console_style() is False
    assert manager._default_streamhandler is registered
    first = registered("literal", setting=True)
    assert calls == [(("literal",), {"setting": True})]
    assert isinstance(first, cs._ConsoleHandler)
    assert cs._CONSOLE_STYLE_ACTIVE and not cs._CONSOLE_STYLE_PENDING
    file_handler = logging.StreamHandler(io.StringIO())
    file_handler.name = "DefaultLogFileHandler"
    manager.queue_listener = SimpleNamespace(handlers=(first, file_handler))
    monkeypatch.setattr(cs, "_HEADER_PRINTED", True)
    assert cs.install_console_style()
    assert cs._HEADER_PRINTED
    assert manager.queue_listener.handlers[1] is file_handler
    manager.queue_listener = None
    assert cs.install_console_style() is False
    assert not cs._HEADER_PRINTED
    assert isinstance(registered(), cs._ConsoleHandler)
