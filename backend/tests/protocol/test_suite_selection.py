"""The evidence-completeness check on a real suite run (synthetic cohort, in-process backend).

The historical ``run_selection`` ranks whatever completed; ``guarded_suite_selection`` reads the
same files and first asks whether every run carries the mandatory evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from app.cli import app
from app.core.config import load_experiment_suite
from app.core.container import AppContext
from app.evaluation.protocol.decision import HOLD, guarded_suite_selection
from app.evaluation.report import run_selection
from app.evaluation.runner import ExperimentRunner
from app.evaluation.statistics import SAFETY_GATES
from tests.conftest import CONFIG_DIR


@pytest.fixture(scope="module")
def suite_dir(ctx: AppContext, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("guarded_selection")
    base = load_experiment_suite("experiments/smoke.yaml", CONFIG_DIR)
    ExperimentRunner(ctx, out).run_suite(base.model_copy(update={"evaluation": ctx.config.evaluation}))
    return out


def _summary(out: Path) -> dict[str, Any]:
    return json.loads((out / "smoke" / "suite_summary.json").read_text(encoding="utf-8"))


def test_retrieval_only_runs_are_ranked_for_a_retrieval_decision_only(suite_dir: Path) -> None:
    summary = _summary(suite_dir)
    generates = {r["summary"]["experiment_id"]: r["summary"]["generation"] is not None for r in summary["runs"]}
    assert not all(generates.values()) and any(generates.values())       # the smoke suite has both kinds
    result = guarded_suite_selection(suite_dir, "smoke", samples=200)
    assert result["suite_id"] == "smoke" and result["data_kind"] == "synthetic"
    assert set(result["evidence"]) == set(generates) and result["runs_not_completed"] == []
    for exp_id, check in result["evidence"].items():
        # a run that generates no answer has no citation to validate: not applicable, not a hold
        assert check["not_applicable"] == ([] if generates[exp_id] else ["citation_validity: the run generates no answer"])
        assert check["missing_mandatory"] == [] and check["status"] == "complete"
        assert check["completeness"]["assigned"] == result["n_assigned_queries"]
    assert result["status"] == "ranked" and result["held"] == []
    assert result["scope"].startswith("retrieval only") and "no generation or end-to-end decision" in result["scope"]
    # same ranking as the historical policy when nothing is missing
    historical = run_selection(suite_dir, "smoke", samples=200)
    assert result["selected"] == historical["selected"]


def test_a_generating_run_without_a_measured_citation_gate_is_held(suite_dir: Path, tmp_path: Path) -> None:
    summary = _summary(suite_dir)
    victim = next(r for r in summary["runs"] if r["summary"]["generation"] is not None)
    assert victim["summary"]["gates"].pop("citation_validity") is True   # planted: the gate was never recorded
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / "suite_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    result = guarded_suite_selection(tmp_path, "smoke", samples=200)
    exp_id = victim["experiment_id"]
    assert result["status"] == HOLD and result["held"] == [exp_id] and result["selected"] != exp_id
    assert result["evidence"][exp_id]["missing_mandatory"] == ["safety gate 'citation_validity' not measured"]
    assert exp_id not in {d["experiment_id"] for d in result["selection"]["decisions"]}
    # the historical policy ranks the same run: an unmeasured gate is treated like a passed one
    (tmp_path / "selection.json").unlink(missing_ok=True)
    historical = run_selection(tmp_path, "smoke", samples=200)
    row = next(d for d in historical["decisions"] if d["experiment_id"] == exp_id)
    assert row["status"] in ("qualified", "not_selected")
    assert set(SAFETY_GATES) >= {"citation_validity"}


def test_a_declared_faithfulness_minimum_applies_to_runs_without_answers(suite_dir: Path) -> None:
    result = guarded_suite_selection(suite_dir, "smoke", min_faithfulness=0.5, samples=200)
    summary = _summary(suite_dir)
    without = sorted(r["experiment_id"] for r in summary["runs"] if r["summary"]["generation"] is None)
    assert result["status"] == HOLD and result["held"] == without
    assert all("faithfulness not measured (a minimum is declared)" in result["evidence"][e]["missing_mandatory"]
               for e in without)


def test_queries_a_run_could_not_score_stay_in_the_assigned_count(suite_dir: Path) -> None:
    result = guarded_suite_selection(suite_dir, "smoke", samples=200)
    baseline = _summary(suite_dir)["baseline_experiment"]
    comp = result["evidence"][baseline]["completeness"]
    assert comp["assigned"] == result["n_assigned_queries"] > comp["paired"]      # one query has no judgments
    assert comp["excluded"] == comp["assigned"] - comp["paired"] == sum(comp["excluded_by_reason"].values())
    assert set(comp["excluded_by_reason"]) == {"undefined_in_both"}     # it was run; it has no judgments


def test_a_run_that_did_not_complete_is_named_and_holds_the_selection(suite_dir: Path, tmp_path: Path) -> None:
    summary = _summary(suite_dir)
    victim = next(r for r in summary["runs"] if r["summary"]["experiment_id"] != summary["baseline_experiment"])
    victim.update(status="failed", error="planted failure")
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / "suite_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    result = guarded_suite_selection(tmp_path, "smoke", samples=200)
    assert result["status"] == HOLD
    assert result["runs_not_completed"] == [
        {"experiment_id": victim["experiment_id"], "status": "failed", "error": "planted failure"}]
    assert victim["experiment_id"] not in result["evidence"]
    # ... and when the baseline is the run that failed nothing is selected at all
    for run in summary["runs"]:
        run["status"] = "failed" if run["experiment_id"] == summary["baseline_experiment"] else "completed"
    (tmp_path / "smoke" / "suite_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    result = guarded_suite_selection(tmp_path, "smoke", samples=200)
    assert result["status"] == HOLD and result["selected"] is None and "baseline" in result["rationale"]


def test_test_stage_results_are_refused(suite_dir: Path, tmp_path: Path) -> None:
    summary = _summary(suite_dir)
    summary["stage"] = "test"
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / "suite_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="never the held-out test set"):
        guarded_suite_selection(tmp_path, "smoke")
    with pytest.raises(FileNotFoundError):
        guarded_suite_selection(tmp_path, "no_such_suite")


def test_the_command_writes_nothing_and_fails_only_in_strict_mode(suite_dir: Path) -> None:
    before = sorted(p.relative_to(suite_dir).as_posix() for p in suite_dir.rglob("*") if p.is_file())
    relaxed = CliRunner().invoke(app, ["protocol", "select", "smoke", "--output", str(suite_dir)])
    assert relaxed.exit_code == 0, relaxed.output
    result = json.loads(relaxed.output)
    strict = CliRunner().invoke(app, ["protocol", "select", "smoke", "--output", str(suite_dir), "--strict"])
    assert strict.exit_code == (3 if result["status"] == HOLD else 0)
    after = sorted(p.relative_to(suite_dir).as_posix() for p in suite_dir.rglob("*") if p.is_file())
    assert before == after
