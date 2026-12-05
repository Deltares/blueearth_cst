"""Owned two-phase WF3 launcher: prepare sources, freeze a plan, then generate."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blueearth_cst.experiment.collection_index import rebuild_collection_index
from blueearth_cst.experiment.generation_plan import (
    build_candidate_intent,
    generation_configuration,
    publish_plan_pointer,
    select_generation_plan,
)
from blueearth_cst.experiment.generation_publication import initialize_generation
from blueearth_cst.shared import execution_outputs, invocation_history, layout_stamp
from blueearth_cst.shared.config_composition import compose_config
from blueearth_cst.shared.console_style import (
    historical_forcing_lines,
    up_to_date_verdict,
    workflow_band,
)
from blueearth_cst.shared.output_capture import captured_output
from blueearth_cst.shared.run_log_core import log_row, plural
from blueearth_cst.shared.snake_utils import listed
from blueearth_cst.shared.windows_job import run_project_child
from blueearth_cst.shared.workflow_archive_launch import (
    declare_authored_catalog_overlays,
)
from blueearth_cst.shared.workflow_config_snapshot import archive_lock

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTION = ("project", "basin", "climate", "workflows.generate_scenarios")

if TYPE_CHECKING:
    from blueearth_cst.experiment.delta_generation import DeltaGeneration


def _report_delta_preparation(settings: dict) -> None:
    """Show the generation diagnostics once, on the owning CLI."""
    external = settings.get("external_factors")
    if external is not None:
        log_row(
            f"External data: change factors {external['path']} "
            f"(sha256 {external['sha256'][:12]}), admitted by contract",
            module="delta",
        )
    for entry in settings["windows"]:
        names = listed(entry["names"]) or entry["window_id"]
        members = plural(entry["members"], "member")
        missing = [
            f"{item['model']}/{item['scenario']}/{item['member']}"
            for item in entry["unavailable"]
        ]
        excluded = (
            f" | {len(missing)} unavailable and excluded: {listed(missing)}"
            if missing
            else ""
        )
        log_row(
            f"Window {entry['window_id']} ({names}): {members}{excluded}",
            module="delta",
        )
    from blueearth_cst.experiment.delta_scenarios import capped_months

    capped = capped_months(settings)
    if capped:
        entries = [
            f"{item['model']}/{item['scenario']}/{item['member']} {item['window_id']} "
            f"months {', '.join(f'{month:02d}' for month in item['months'])}"
            for item in capped
        ]
        limit = settings["dry_reference"]["max_change"]
        log_row(
            f"Capped dry reference months at ±{limit:.0%}: {listed(entries)}",
            module="delta",
            level="WARNING",
        )
    period = settings["historical_period"]
    if period["override"]:
        effective = "..".join(period["effective"])
        reference = "..".join(period["wf2_reference"]["effective"])
        log_row(
            f"Historical period {effective} overrides the WF2 reference {reference}",
            module="delta",
            level="WARNING",
        )


def run_delta_with_console(
    operation: "DeltaGeneration", root: Path, *, preview: bool
) -> Path | None:
    """Run one owned delta invocation with its workflow header and diagnostics."""
    print(f"\n{workflow_band('wf3 generate_scenarios')}\n", flush=True)
    manifest = operation.run(
        root, preview=preview, report_preparation=_report_delta_preparation
    )
    if manifest is None:
        log_row(
            "Preview pending upstream projection changes or historical forcing",
            module="delta",
        )
        return None
    if not preview:
        operation.index(root, manifest)
    path = manifest.relative_to(root).as_posix()
    message = "Collection preview" if preview else "Collection ready"
    log_row(f"{message} → <project>/{path}", module="delta")
    return manifest


def _run_source_phase_quietly(
    source_command: list[str], *, cwd: Path, env: dict[str, str]
) -> int:
    """Run the source-prep phase, replaying its console output only on failure.

    The source phase re-parses data catalogs (HydroMT INFO logging) and its
    own snakemake preamble -- a duplicate, uninformative leak in front of the
    generation phase's identical banner when it succeeds. Uses the
    shared ``output_capture.captured_output``.
    """
    with captured_output() as capture:
        code = run_project_child(source_command, cwd=cwd, env=env, writing=True)
        if code:
            capture.mark_failed()
        return code


def _plan_quietly(config: dict) -> tuple[dict, dict, dict]:
    """Freeze WF3's settings/candidate/plan, replaying console output only on failure.

    ``build_candidate_intent`` reparses the staged data catalogs through
    HydroMT to verify unit arithmetic, which prints an unstyled INFO line --
    the same leak ``_run_source_phase_quietly`` already hides for the
    subprocess it wraps. This step runs in-process between the two snakemake
    children, so it needs the same fd-level capture rather than a subprocess one.
    """
    with captured_output():
        settings = generation_configuration(config, REPO_ROOT)
        candidate = build_candidate_intent(settings)
        plan = select_generation_plan(settings, candidate)
    # A ready /3 collection is matched under its own candidate.
    return settings, plan["candidate_intent"], plan


def _command(config_path: Path, cores: int, extra: list[str]) -> list[str]:
    return [
        "snakemake",
        "all",
        "-c",
        str(cores),
        "-s",
        "generate_scenarios.smk",
        "--configfile",
        str(config_path),
        *extra,
    ]


def run_owned(
    config_path: Path,
    project_root: Path,
    cores: int,
    extra: list[str],
    *,
    invocation_id: str,
    history_pair: tuple[Path, dict[str, Any]] | None = None,
    reservation_context=None,
) -> int:
    """Run while the caller holds project-execution ownership."""
    if cores < 1:
        raise ValueError("cores must be positive")
    config_path = Path(config_path).resolve(strict=True)
    project_root = Path(project_root).resolve()
    from blueearth_cst.shared.config_composition import load_composed_config
    from blueearth_cst.shared.generation_config import generation_method

    selected = load_composed_config(config_path, entry="generate_scenarios")
    if generation_method(selected) == "delta_change":
        from blueearth_cst.experiment.delta_generation import capture_delta

        if selected["workflows"]["generate_scenarios"].get("enabled") is False:
            raise ValueError("generate_scenarios is disabled")
        if Path(selected["project"]["project_dir"]).resolve() != project_root:
            raise ValueError("project directory differs from generation configuration")
        operation = capture_delta(config_path, extra, project_dir=project_root)
        preview = any(flag in extra for flag in ("--dry-run", "--dryrun", "-n"))
        if history_pair is not None:
            history_pair[1]["generation"] = operation.provenance()
            invocation_history.update(*history_pair)
        manifest = run_delta_with_console(operation, project_root, preview=preview)
        if history_pair is not None:
            history_pair[1]["generation"].update(
                manifest_path=None if manifest is None else str(manifest),
                published=not preview,
            )
            invocation_history.update(*history_pair)
        return 0
    preview = any(flag in extra for flag in ("--dry-run", "-n", "--unlock"))
    command = _command(config_path, cores, extra)
    base_env = {
        **os.environ,
        "CST_GENERATION_OWNED": invocation_id,
        "CST_GENERATION_INVOCATION_ID": invocation_id,
    }
    if history_pair is not None:
        base_env.update(execution_outputs.environment(*history_pair))
    source_env = {**base_env, "CST_GENERATION_PHASE": "source"}
    if reservation_context is not None:
        reservation_context.recheck()
    if preview:
        source_code = run_project_child(
            command, cwd=REPO_ROOT, env=source_env, writing=False
        )
    else:
        source_code = _run_source_phase_quietly(
            [*command, "--quiet", "all"], cwd=REPO_ROOT, env=source_env
        )
    if source_code or preview:
        return source_code
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config, _ = compose_config(
        raw,
        config_path,
        entry="generate_scenarios",
        declared_sections=PROJECTION,
    )
    if config["workflows"]["generate_scenarios"].get("enabled") is False:
        raise ValueError(
            f"WF3 is disabled in {config_path}. "
            "Set workflows.generate_scenarios to true in that "
            "project configuration file, then rerun the command."
        )
    if Path(config["project"]["project_dir"]).resolve() != project_root:
        raise ValueError("WF3 config project root differs from owned root")
    if (
        reservation_context is None
        or reservation_context.reservation_id is None
        or reservation_context.request is None
    ):
        settings, candidate, plan = _plan_quietly(config)
        plan_path, plan_sha256 = publish_plan_pointer(settings, plan)
    else:
        from blueearth_cst.experiment.reservation_generation import (
            select_reserved_plan_owned,
        )

        reservation_context.recheck()
        with captured_output():
            settings, plan, plan_path, plan_sha256, ready = select_reserved_plan_owned(
                config,
                REPO_ROOT,
                project_root,
                reservation_context.name,
            )
        if ready:
            rebuild_collection_index(
                project_root,
                alias=(plan["collection_id"], settings["collection_name"]),
            )
            if history_pair is not None:
                history_path, history = history_pair
                history["plan"] = {
                    "generation_request_id": plan["generation_request_id"],
                    "plan_sha256": plan_sha256,
                    "decision": plan["decision"],
                    "collection_id": plan["collection_id"],
                }
                history["configuration"]["archive_state"] = "retained_creator"
                invocation_history.update(history_path, history)
            forcing = historical_forcing_lines()
            if forcing:
                print("\n".join(line for line, _ in forcing), file=sys.stderr)
            print(up_to_date_verdict(sys.stderr), file=sys.stderr, flush=True)
            return 0
    lookup_path = (
        Path(settings["request_path"]).parent
        / "generation/config/stress_test_lookup.csv"
    )
    receipt_path = initialize_generation(
        project_root,
        plan_path,
        plan_sha256,
        config_path=config_path,
        loaded_config=config,
        invocation_id=invocation_id,
        lookup_path=lookup_path,
        command=command,
    )
    if history_pair is not None:
        history_path, history = history_pair
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        history["configuration"].update(
            source_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
            run_record=receipt["creator_archive"],
            archive_state="creator",
        )
        history["plan"] = {
            "generation_request_id": plan["generation_request_id"],
            "plan_sha256": plan_sha256,
            "decision": plan["decision"],
            "collection_id": plan["collection_id"],
        }
        invocation_history.update(history_path, history)
    generation_env = {
        **base_env,
        "CST_GENERATION_PHASE": "generation",
        "CST_GENERATION_PLAN_PATH": str(plan_path),
        "CST_GENERATION_PLAN_SHA256": plan_sha256,
        "CST_GENERATION_RECEIPT_PATH": str(receipt_path),
    }
    if reservation_context is not None:
        reservation_context.recheck()
    result = run_project_child(command, cwd=REPO_ROOT, env=generation_env)
    if result == 0:
        rebuild_collection_index(
            project_root,
            alias=(plan["collection_id"], settings["collection_name"]),
        )
    return result


@execution_outputs.capture_launch
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a pinned scenario collection"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--cores", type=int, default=3)
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    project_root = args.project_dir.resolve()
    try:
        layout_stamp.admit(project_root)
    except layout_stamp.LayoutMismatch as exc:
        parser.error(str(exc))
    history_path, history = invocation_history.start(
        project_root,
        workflow="generate_scenarios",
        entry_point="scripts/generate_scenarios.py",
        command=[
            "generate_scenarios",
            "--config",
            str(args.config),
            "--project-dir",
            str(args.project_dir),
            "--cores",
            str(args.cores),
            *extra,
        ],
        targets=["all"],
        mode="dry_run"
        if any(flag in extra for flag in ("--dry-run", "--dryrun", "-n", "--unlock"))
        else "execute",
        contract_mode="new_schema",
    )
    # Before admission's first catalog load; the WF3 child inherits it.
    declare_authored_catalog_overlays(args.config)
    try:
        with archive_lock(project_root, "project-execution"):
            result = run_owned(
                args.config,
                project_root,
                args.cores,
                extra,
                invocation_id=history["invocation_id"],
                history_pair=(history_path, history),
            )
        invocation_history.finish(history_path, history, exit_code=result)
        return result
    except BaseException as error:
        invocation_history.finish(history_path, history, exit_code=None, error=error)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
