"""``python -m app.cli protocol ...`` — the evaluation protocol of ``docs/evaluation_design_02.md``.

Everything here runs offline on fabricated patient fixtures and the synthetic enterprise
corpus.  No command reads INSPECT data, calls a language model or needs a running service.
Exit code 3 means a check that guards the tooling itself failed (a scenario fixture crashed,
a challenge case no longer behaves as specified, the metric dictionary is invalid) — it is
never used to turn a proposed, unreviewed expectation into a pass/fail gate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Optional

import typer

from app.core.config import REPO_ROOT

protocol_app = typer.Typer(add_completion=False, no_args_is_help=True,
                           help="Evaluation design 02: scorecards, evidence loss, attribution, decisions.")

DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "evaluation_design_02"


def _echo(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, sort_keys=True, default=str))


@protocol_app.command("report")
def report(
    output: Annotated[Path, typer.Option(help="Directory of the review package.")] = DEFAULT_OUTPUT,
    quick: Annotated[bool, typer.Option(help="Small enterprise corpus and bootstrap (smoke run).")] = False,
    scenarios: Annotated[bool, typer.Option("--scenarios/--no-scenarios", help="Run the 36 scenarios.")] = True,
    workdir: Annotated[Optional[Path], typer.Option(help="Restricted work directory (default: temporary).")] = None,
) -> None:
    """Run both tracks and write the review package: one scorecard and one decision memo per
    track, the evidence-loss analysis, the attribution challenge set, the risk-coverage
    comparison, the annotation protocol and the list of what was NOT executed."""
    from app.evaluation.protocol.review_package import build_review_package

    results = build_review_package(output, workdir, quick=quick, with_scenarios=scenarios)
    _echo({
        "output": str(output),
        "decisions": {track: {"decision": d["decision"], "scope": d["scope"]}
                      for track, d in results["decisions"].items()},
        "scenarios": (results["scenarios"] or {}).get("counts"),
        "not_executed": len(results["not_executed"]),
        "metric_dictionary_problems": results["metric_dictionary_problems"],
    })


@protocol_app.command("scenarios")
def scenarios_cmd(
    only: Annotated[Optional[list[str]], typer.Option("--only", help="Scenario id, e.g. 05 (repeatable).")] = None,
    strict: Annotated[bool, typer.Option(help="Also exit 3 when a proposed expectation is not met.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full result as JSON.")] = False,
) -> None:
    """Run the proposed scenarios (fixture specifications, unreviewed, not gold).

    ``expectation not met`` is a finding for a reviewer, reported with what was observed; only
    a crashed fixture fails the command unless ``--strict`` is given."""
    from app.evaluation.protocol.scenarios import render_scenarios, run_scenarios

    result = run_scenarios(only=list(only) if only else None)
    if as_json:
        _echo(result)
    else:
        typer.echo(render_scenarios(result))
        typer.echo(f"\n{json.dumps(result['counts'], sort_keys=True)}")
        for finding in result["findings"]:
            typer.echo(f"finding {finding['id']} ({finding['title']}): "
                       f"{json.dumps(finding['observed'], sort_keys=True, default=str)[:400]}")
    counts = result["counts"]
    if counts.get("error") or (strict and counts.get("expectation_not_met")):
        raise typer.Exit(code=3)


@protocol_app.command("check")
def check() -> None:
    """Fast self-checks of the evaluation tooling: metric dictionary, attribution challenge set,
    judge calibration on the challenge statements, and the scenario specification."""
    from app.evaluation.protocol import registry
    from app.evaluation.protocol.review_package import evaluator_checks
    from app.evaluation.protocol.scenarios import EXECUTORS, load_scenarios

    problems = registry.validate_dictionary(registry.load_dictionary())
    evaluators = evaluator_checks()
    challenge = evaluators["attribution_challenge"]
    calibration = evaluators["judge_calibration"]
    spec = load_scenarios()
    unknown = [s["id"] for s in spec["scenarios"] if s.get("executor") and s["executor"] not in EXECUTORS]
    without_reason = [s["id"] for s in spec["scenarios"] if not s.get("executor") and not s.get("not_executed_reason")]
    summary = {
        "metric_dictionary_problems": problems,
        "attribution_challenge": {"cases": challenge["n_cases"], "as_proposed": challenge["n_as_expected"],
                                  "label_status": challenge["status"]},
        "judge_calibration": {
            "statements": calibration["n_statements"], "label_status": calibration["label_status"],
            "deterministic_disagreements": calibration["deterministic_disagreements"],
            "deterministic_unsupported_called_supported":
                calibration["deterministic"].get("unsupported_called_supported"),
            "semantic_judge": "not executed: no language model"},
        "scenario_specification": {"scenarios": len(spec["scenarios"]), "unknown_executors": unknown,
                                   "not_executed_without_reason": without_reason, "status": spec["status"]},
    }
    _echo(summary)
    if problems or challenge["n_as_expected"] != challenge["n_cases"] or unknown or without_reason:
        raise typer.Exit(code=3)


@protocol_app.command("select")
def select(
    suite_id: Annotated[str, typer.Argument(help="Completed VALIDATION suite id (as for `select`).")],
    max_latency_ratio: float = 5.0,
    min_faithfulness: Optional[float] = None,
    min_paired_share: float = 0.9,
    output: Annotated[Optional[Path], typer.Option(help="Experiment directory (default: the configured one).")] = None,
    strict: Annotated[bool, typer.Option(help="Exit 3 when the evidence is incomplete (Hold).")] = False,
) -> None:
    """Evidence-completeness check BEFORE the historical selection policy ranks candidates.

    Reads the same suite results as ``select`` and writes nothing: a run without a measured
    safety gate, latency or enough paired queries is put on Hold instead of being ranked."""
    from app.core.config import get_settings
    from app.evaluation.protocol.decision import HOLD, guarded_suite_selection

    result = guarded_suite_selection(output or get_settings().experiment_dir, suite_id, max_latency_ratio,
                                     min_faithfulness, min_paired_share)
    _echo(result)
    if strict and result["status"] == HOLD:
        raise typer.Exit(code=3)


@protocol_app.command("dictionary")
def dictionary() -> None:
    """Print the metric dictionary (owner, decision, numerator, denominator, window, version)."""
    from app.evaluation.protocol import registry

    typer.echo(registry.render_dictionary(registry.load_dictionary()))
