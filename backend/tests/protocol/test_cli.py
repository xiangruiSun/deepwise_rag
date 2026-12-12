"""``python -m app.cli protocol ...``: the commands the Makefile and the CI workflow call.

Exit code 3 guards the TOOLING (invalid dictionary, a challenge case that no longer behaves as
specified, an unknown scenario fixture); it never turns an unreviewed expectation into a gate
unless ``--strict`` is asked for."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from app.cli import app
from app.evaluation.protocol import challenge, enterprise, registry, scenarios
from app.evaluation.protocol.cli import DEFAULT_OUTPUT

runner = CliRunner()


@pytest.fixture()
def design_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private copy of ``configs/evaluation_design`` that a test may damage."""
    target = tmp_path / "evaluation_design"
    shutil.copytree(registry.DESIGN_DIR, target)
    for module in (registry, challenge, scenarios):
        monkeypatch.setattr(module, "DESIGN_DIR", target)
    return target


def _rewrite(path: Path, change) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_check_passes_on_the_committed_configuration() -> None:
    result = runner.invoke(app, ["protocol", "check"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["metric_dictionary_problems"] == []
    challenge_row = summary["attribution_challenge"]
    assert challenge_row["as_proposed"] == challenge_row["cases"] == 22
    assert challenge_row["label_status"] == "proposed_unreviewed"
    assert summary["judge_calibration"]["semantic_judge"].startswith("not executed")
    assert summary["scenario_specification"] == {
        "scenarios": 36, "unknown_executors": [], "not_executed_without_reason": [], "status": "proposed_unreviewed"}


def test_check_passes_on_an_untouched_copy(design_copy: Path) -> None:
    assert runner.invoke(app, ["protocol", "check"]).exit_code == 0      # the copy itself is not the fault


def test_check_fails_on_a_metric_without_an_owner(design_copy: Path) -> None:
    _rewrite(design_copy / "metric_dictionary.yaml", lambda d: d["metrics"][0].pop("owner"))
    result = runner.invoke(app, ["protocol", "check"])
    assert result.exit_code == 3
    assert any("owner" in p for p in json.loads(result.output)["metric_dictionary_problems"])


def test_check_fails_on_a_metric_whose_implementation_does_not_exist(design_copy: Path) -> None:
    _rewrite(design_copy / "metric_dictionary.yaml",
             lambda d: d["metrics"][0].update(implemented_by="app.evaluation.retrieval_metrics.no_such_function"))
    result = runner.invoke(app, ["protocol", "check"])
    assert result.exit_code == 3
    assert any("no_such_function" in p for p in json.loads(result.output)["metric_dictionary_problems"])


def test_check_fails_when_a_challenge_case_no_longer_behaves_as_specified(design_copy: Path) -> None:
    def tamper(data: dict) -> None:                                      # claim the swap is fully attributed
        case = next(c for c in data["cases"] if c["id"] == "swapped_values")
        case["expected"]["attribution_accuracy"] = [2, 2]

    _rewrite(design_copy / "attribution_challenge.yaml", tamper)
    result = runner.invoke(app, ["protocol", "check"])
    assert result.exit_code == 3
    row = json.loads(result.output)["attribution_challenge"]
    assert row["as_proposed"] == row["cases"] - 1


def test_check_fails_on_a_scenario_with_an_unknown_fixture_or_no_reason(design_copy: Path) -> None:
    def tamper(data: dict) -> None:
        data["scenarios"][0]["executor"] = "no_such_fixture"
        data["scenarios"][1].pop("executor", None)
        data["scenarios"][1].pop("not_executed_reason", None)

    _rewrite(design_copy / "scenarios.yaml", tamper)
    result = runner.invoke(app, ["protocol", "check"])
    assert result.exit_code == 3
    spec = json.loads(result.output)["scenario_specification"]
    assert len(spec["unknown_executors"]) == 1 and len(spec["not_executed_without_reason"]) == 1


def test_dictionary_prints_every_metric_with_owner_and_denominator() -> None:
    result = runner.invoke(app, ["protocol", "dictionary"])
    assert result.exit_code == 0
    dictionary = registry.load_dictionary()
    assert all(f"| {m['name']} |" in result.output for m in dictionary["metrics"])
    assert dictionary["version"] in result.output and "roles_unassigned" in result.output
    assert "| Owner | Decision | Numerator | Denominator | Unit | Window | Exclusions |" in result.output
    assert result.output.count("NOT APPLICABLE:") == sum(1 for m in dictionary["metrics"] if m.get("applicable") is False)


def test_scenarios_runs_a_selection_and_reports_findings_without_failing() -> None:
    result = runner.invoke(app, ["protocol", "scenarios", "--only", "22", "--only", "25", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert [s["id"] for s in data["scenarios"]] == ["22", "25"]
    assert data["counts"] == {"expectation_met": 2} and data["label_status"] == "proposed_unreviewed"
    assert all(s["observed"] for s in data["scenarios"])


def test_an_unmet_expectation_is_a_finding_and_fails_only_in_strict_mode() -> None:
    # scenario 08: the extractive generator states a hedged finding definitively (an open finding)
    relaxed = runner.invoke(app, ["protocol", "scenarios", "--only", "08"])
    assert relaxed.exit_code == 0 and "finding 08" in relaxed.output
    strict = runner.invoke(app, ["protocol", "scenarios", "--only", "08", "--strict"])
    assert strict.exit_code == 3


def test_a_crashing_fixture_is_an_error_not_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(world: object) -> tuple[bool, dict]:
        raise RuntimeError("fixture crashed")

    monkeypatch.setitem(scenarios.EXECUTORS, "unknown_id_fails", boom)
    result = runner.invoke(app, ["protocol", "scenarios", "--only", "22", "--json"])
    assert result.exit_code == 3
    row = json.loads(result.output)["scenarios"][0]
    assert row["status"] == "error" and "fixture crashed" in json.dumps(row)


def test_the_default_output_is_the_tracked_experiments_directory() -> None:
    assert DEFAULT_OUTPUT.parts[-2:] == ("experiments", "evaluation_design_02")


def test_whole_word_fact_coverage_does_not_accept_the_opposite_word() -> None:
    import inspect

    from app.corpus import evaluation as historical

    assert enterprise.strict_fact_coverage(["resolved"], "The incident is unresolved.") == 0.0
    assert enterprise.strict_fact_coverage(["resolved"], "The incident is resolved.") == 1.0
    assert enterprise.strict_fact_coverage(["30 days", "resolved"], "Resolved within 30 days.") == 1.0
    assert enterprise.strict_fact_coverage([], "anything") is None       # nothing required: undefined, not 1.0
    # the historical measure is a substring test (kept as it was): it accepts the opposite word
    assert "sum(1 for f in facts if f in text) / len(facts)" in inspect.getsource(historical)
    assert "resolved" in "the incident is unresolved."
