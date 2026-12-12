"""The decision of design section 10: completeness before ranking, cluster bootstrap, wins /
ties / losses, protected slices and the Block / Hold / Advance table."""

from __future__ import annotations

import pytest

from app.evaluation.protocol import decision as dc
from app.evaluation.protocol.evidence import EvidenceLevel, Track
from app.evaluation.statistics import SAFETY_GATES, select_configuration

SYN, FAB = EvidenceLevel.SYNTHETIC_ENTERPRISE, EvidenceLevel.FABRICATED


# --------------------------------------------------------------------------- completeness
def test_completeness_names_every_exclusion() -> None:
    assigned = [f"q{i}" for i in range(8)]
    baseline = {"q0": 0.5, "q1": 0.5, "q2": None, "q3": 0.5, "q4": None, "q6": 0.5, "extra": 0.9}
    candidate = {"q0": 0.6, "q1": None, "q2": 0.6, "q3": 0.7, "q4": None, "q5": 0.6}
    report = dc.completeness(assigned, baseline, candidate, min_paired_share=0.9)
    assert report["assigned"] == 8 and report["paired"] == 2 and report["paired_units"] == ["q0", "q3"]
    assert report["excluded_by_reason"] == {
        "undefined_in_candidate": 1, "undefined_in_baseline": 1, "undefined_in_both": 1,
        "not_run_in_baseline": 1, "not_run_in_candidate": 1, "not_run_in_either": 1}
    assert report["excluded"] == 6 and report["unassigned_results_ignored"] == 1
    assert report["evaluable_baseline"] == 4 and report["evaluable_candidate"] == 4
    assert report["paired_share"] == pytest.approx(2 / 8) and report["sufficient"] is False


def test_complete_pairs_are_sufficient_and_an_empty_assignment_is_not() -> None:
    scores = {f"q{i}": 0.5 for i in range(10)}
    assert dc.completeness(list(scores), scores, scores)["sufficient"] is True
    nine = {q: v for q, v in scores.items() if q != "q9"}
    assert dc.completeness(list(scores), scores, nine, 0.9)["sufficient"] is True       # exactly the minimum share
    assert dc.completeness(list(scores), scores, nine, 0.95)["sufficient"] is False
    assert dc.completeness([], {}, {})["sufficient"] is False


# --------------------------------------------------------------------------- guarded selection
def _runs(**override: dict) -> tuple[list[dict], dict[str, dict[str, float | None]], list[str]]:
    gates = dict.fromkeys(SAFETY_GATES, True)
    assigned = [f"q{i}" for i in range(30)]
    per_query = {"base": {q: 0.40 + 0.01 * (i % 3) for i, q in enumerate(assigned)},
                 "better": {q: 0.60 + 0.01 * (i % 3) for i, q in enumerate(assigned)}}
    runs = [{"experiment_id": "base", "ndcg@10": 0.41, "p95_latency_ms": 10.0, "gates": dict(gates),
             "faithfulness": 0.9},
            {"experiment_id": "better", "ndcg@10": 0.61, "p95_latency_ms": 12.0, "gates": dict(gates),
             "faithfulness": 0.9}]
    for run in runs:
        run.update(override.get(run["experiment_id"], {}))
    return runs, per_query, assigned


def test_complete_evidence_is_ranked_by_the_unchanged_historical_selection() -> None:
    runs, per_query, assigned = _runs()
    guarded = dc.guarded_selection(runs, "base", per_query, assigned, min_faithfulness=0.8, samples=200)
    assert guarded["status"] == "ranked" and guarded["selected"] == "better" and guarded["held"] == []
    assert guarded["selected"] == select_configuration(runs, "base", per_query, samples=200)["selected"]


def test_an_unmeasured_safety_gate_is_a_hold_not_a_pass() -> None:
    runs, per_query, assigned = _runs(better={"gates": {g: True for g in SAFETY_GATES if g != "temporal_cutoff"}})
    # the historical selection treats the gate that was never measured like a passed one
    assert select_configuration(runs, "base", per_query, samples=200)["selected"] == "better"
    guarded = dc.guarded_selection(runs, "base", per_query, assigned, samples=200)
    assert guarded["status"] == "Hold" and guarded["held"] == ["better"] and guarded["selected"] == "base"
    assert "safety gate 'temporal_cutoff' not measured" in guarded["evidence"]["better"]["missing_mandatory"]


def test_missing_faithfulness_or_latency_is_a_hold() -> None:
    runs, per_query, assigned = _runs(better={"faithfulness": None, "p95_latency_ms": None})
    assert select_configuration(runs, "base", per_query, min_faithfulness=0.8, samples=200)["selected"] == "better"
    guarded = dc.guarded_selection(runs, "base", per_query, assigned, min_faithfulness=0.8, samples=200)
    missing = guarded["evidence"]["better"]["missing_mandatory"]
    assert any("faithfulness" in m for m in missing) and any("latency" in m for m in missing)
    assert guarded["selected"] == "base" and guarded["held"] == ["better"]


def test_a_candidate_scored_on_too_few_of_the_assigned_queries_is_held() -> None:
    runs, per_query, assigned = _runs()
    per_query["better"] = {q: (v if i < 20 else None) for i, (q, v) in enumerate(per_query["better"].items())}
    # the historical bootstrap silently drops the ten undefined pairs and still selects the candidate
    assert select_configuration(runs, "base", per_query, samples=200)["selected"] == "better"
    guarded = dc.guarded_selection(runs, "base", per_query, assigned, samples=200)
    assert guarded["held"] == ["better"] and guarded["selected"] == "base"
    assert guarded["evidence"]["better"]["completeness"]["excluded_by_reason"] == {"undefined_in_candidate": 10}


def test_an_incomplete_baseline_selects_nothing() -> None:
    runs, per_query, assigned = _runs(base={"p95_latency_ms": None})
    guarded = dc.guarded_selection(runs, "base", per_query, assigned, samples=200)
    assert guarded["status"] == "Hold" and guarded["selected"] is None and "base" in guarded["held"]
    with pytest.raises(ValueError):
        dc.guarded_selection(runs, "no_such_baseline", per_query, assigned)


# --------------------------------------------------------------------------- statistics
def test_the_cluster_bootstrap_is_wider_when_one_patient_contributes_many_queries() -> None:
    baseline = {f"q{i}": 0.0 for i in range(40)}
    candidate = {f"q{i}": (1.0 if i < 20 else 0.0) for i in range(40)}
    # the 20 improved queries all belong to 2 patients; the other 20 queries to 2 more
    clusters = {f"q{i}": f"p{i // 10}" for i in range(40)}
    per_query = dc.cluster_paired_bootstrap(baseline, candidate, None, 1000, seed=5)
    clustered = dc.cluster_paired_bootstrap(baseline, candidate, clusters, 1000, seed=5)
    assert per_query["mean_diff"] == clustered["mean_diff"] == pytest.approx(0.5)
    assert per_query["n_clusters"] == 40 and clustered["n_clusters"] == 4 and clustered["max_cluster_size"] == 10
    assert (clustered["ci_high"] - clustered["ci_low"]) > (per_query["ci_high"] - per_query["ci_low"])
    assert per_query["significant"] is True and clustered["significant"] is False   # four patients do not carry it
    again = dc.cluster_paired_bootstrap(baseline, candidate, clusters, 1000, seed=5)
    assert again == clustered                                                        # seeded


def test_the_bootstrap_without_pairs_reports_no_estimate() -> None:
    report = dc.cluster_paired_bootstrap({"a": None}, {"a": 1.0})
    assert report["n_pairs"] == 0 and report["mean_diff"] is None and report["significant"] is False
    identical = dc.cluster_paired_bootstrap({"a": 0.5, "b": 0.2}, {"a": 0.5, "b": 0.2}, n_resamples=100)
    assert identical["mean_diff"] == 0.0 and identical["significant"] is False


def test_wins_ties_losses_and_the_concentration_of_the_gain() -> None:
    baseline = {f"q{i}": 0.5 for i in range(10)}
    candidate = {**baseline, "q0": 1.0, "q1": 0.6, "q2": 0.4}
    report = dc.win_tie_loss(baseline, candidate, top_share=0.1)
    assert (report["wins"], report["ties"], report["losses"]) == (2, 7, 1)
    assert report["concentration"]["top_n_clusters"] == 1
    assert report["concentration"]["share_of_positive_gain"] == pytest.approx(0.5 / 0.6)
    assert report["largest_gain"] == pytest.approx(0.5) and report["largest_loss"] == pytest.approx(-0.1)
    assert dc.win_tie_loss({}, {})["concentration"]["share_of_positive_gain"] is None


def test_a_protected_slice_can_fail_or_be_too_sparse_to_pass() -> None:
    baseline = {f"a{i}": 0.5 for i in range(6)} | {f"b{i}": 0.5 for i in range(6)} | {"c0": 0.5, "c1": 0.5}
    candidate = {f"a{i}": 0.7 for i in range(6)} | {f"b{i}": 0.4 for i in range(6)} | {"c0": 0.9, "c1": 0.9}
    slices = {u: u[0] for u in baseline}
    report = dc.slice_deltas(baseline, candidate, slices, protected=("a", "b", "c", "d"), min_slice_n=5)
    assert report["protected_slices_failing"] == ["b"]
    assert report["protected_slices_sparse"] == ["c", "d"]          # two pairs, and a slice with no pair at all
    assert report["worst_slice"]["name"] == "b" and report["strongest_gain"]["name"] == "c"
    tolerant = dc.slice_deltas(baseline, candidate, slices, protected=("b",), tolerable_loss=0.2)
    assert tolerant["protected_slices_failing"] == []


# --------------------------------------------------------------------------- the decision table
def _delta(mean: float, low: float, high: float) -> dict:
    return {"mean_diff": mean, "ci_low": low, "ci_high": high, "n_pairs": 100, "n_clusters": 80}


def _complete() -> dict:
    return {"assigned": 100, "paired": 100, "min_paired_share": 0.9, "sufficient": True,
            "evaluable_baseline": 100, "evaluable_candidate": 100, "excluded_by_reason": {}}


def _advance_retrieval(**change: object) -> dc.DecisionEvidence:
    base: dict = {
        "track": Track.ENTERPRISE, "evidence_level": SYN, "baseline": "a", "candidate": "b",
        "critical_errors": dict.fromkeys(dc.CRITICAL_ERRORS, 0), "critical_checks_executed": dc.CRITICAL_ERRORS,
        "primary_labels_reviewed": True, "completeness": _complete(), "unresolved_grader_disagreements": 0,
        "retrieval_delta": _delta(0.05, 0.02, 0.08), "min_useful_gain": 0.02,
        "protected_slices": {"protected_slices_failing": [], "protected_slices_sparse": []},
        "evidence_recall_adequate": True, "latency_within_budget": True}
    base.update(change)
    return dc.DecisionEvidence(**base)


def test_complete_retrieval_evidence_advances_retrieval_only() -> None:
    verdict = dc.decide(_advance_retrieval())
    assert verdict.decision == dc.ADVANCE_RETRIEVAL and verdict.scope == "research configuration"
    assert verdict.unmet[dc.ADVANCE_RETRIEVAL] == [] and verdict.unmet[dc.ADVANCE_GENERATION]
    assert verdict.pipeline_ready is True


@pytest.mark.parametrize("error", dc.CRITICAL_ERRORS)
def test_any_confirmed_critical_error_blocks_whatever_else_is_true(error: str) -> None:
    verdict = dc.decide(_advance_retrieval(critical_errors={error: 1}))
    assert verdict.decision == dc.BLOCK and error in verdict.reasons[0] and verdict.pipeline_ready is False


@pytest.mark.parametrize(("change", "needle"), [
    ({"primary_labels_reviewed": False}, "unreviewed"),
    ({"completeness": {**_complete(), "paired": 60, "sufficient": False}}, "insufficient paired coverage"),
    ({"completeness": None}, "completeness check was not run"),
    ({"missing_mandatory": ("faithfulness",)}, "missing required measures"),
    ({"unresolved_grader_disagreements": 3}, "unresolved material grader disagreements"),
    ({"unresolved_grader_disagreements": None}, "not assessed"),
    ({"critical_checks_executed": ("scope_breach",)}, "critical checks not executed"),
    ({"open_findings": ("scenario 08",)}, "open finding"),
])
def test_each_hold_condition_of_the_table_holds(change: dict, needle: str) -> None:
    verdict = dc.decide(_advance_retrieval(**change))
    assert verdict.decision == dc.HOLD and any(needle in reason for reason in verdict.reasons)


@pytest.mark.parametrize(("change", "needle"), [
    ({"retrieval_delta": _delta(0.05, -0.01, 0.11)}, "interval includes no improvement"),
    ({"retrieval_delta": _delta(0.01, 0.005, 0.015)}, "below the predeclared minimum"),
    ({"min_useful_gain": None}, "not predeclared"),
    ({"retrieval_delta": None}, "no paired estimate"),
    ({"protected_slices": {"protected_slices_failing": ["historical"], "protected_slices_sparse": []}},
     "protected-slice loss"),
    ({"protected_slices": {"protected_slices_failing": [], "protected_slices_sparse": ["rare"]}}, "sparse"),
    ({"protected_slices": None}, "not evaluated"),
    ({"evidence_recall_adequate": None}, "evidence recall not measured"),
    ({"latency_within_budget": False}, "latency budget not met"),
])
def test_an_incomplete_advance_row_does_not_advance(change: dict, needle: str) -> None:
    verdict = dc.decide(_advance_retrieval(**change))
    assert verdict.decision == dc.HOLD and verdict.reasons == ["no Advance row has complete evidence"]
    assert any(needle in item for item in verdict.unmet[dc.ADVANCE_RETRIEVAL])


def test_the_stronger_advance_rows_need_their_own_evidence() -> None:
    generation = _advance_retrieval(frozen_bundles=True, supported_completeness_delta=_delta(0.1, 0.03, 0.2),
                                    contradiction_acceptable=True, false_refusal_acceptable=True,
                                    attribution_risk_acceptable=True)
    assert dc.decide(generation).decision == dc.ADVANCE_GENERATION
    generation.frozen_bundles = False
    assert dc.decide(generation).decision == dc.ADVANCE_RETRIEVAL       # not on frozen bundles: no generation row
    end_to_end = _advance_retrieval(joint_task_gain=_delta(0.1, 0.02, 0.2), boundaries_protected=True,
                                    operating_cost_acceptable=True, rollback_plan=True)
    assert dc.decide(end_to_end).decision == dc.ADVANCE_END_TO_END
    end_to_end.rollback_plan = False
    assert dc.decide(end_to_end).decision == dc.ADVANCE_RETRIEVAL


def test_a_patient_decision_without_authorized_data_is_limited_to_pipeline_readiness() -> None:
    evidence = _advance_retrieval(track=Track.PATIENT, evidence_level=FAB)
    verdict = dc.decide(evidence)
    assert verdict.decision == dc.HOLD and verdict.scope == "pipeline readiness only"
    assert any("cannot establish clinical relevance" in r for r in verdict.reasons)
    assert verdict.pipeline_ready is True                     # the machinery ran, completely and cleanly
    blocked = dc.decide(_advance_retrieval(track=Track.PATIENT, evidence_level=FAB,
                                           critical_errors={"query_patient_leakage": 1}))
    assert blocked.decision == dc.BLOCK and blocked.pipeline_ready is False
    reviewed = dc.decide(_advance_retrieval(track=Track.PATIENT, evidence_level=EvidenceLevel.INSPECT_REVIEWED))
    assert reviewed.decision == dc.ADVANCE_RETRIEVAL and reviewed.scope == "research configuration"


def test_the_memo_carries_every_field_of_the_design_and_is_unsigned() -> None:
    evidence = _advance_retrieval(
        task_cost="not measured", latency="p50 12 ms",
        protected_slices={"protected_slices_failing": [], "protected_slices_sparse": [],
                          "worst_slice": {"name": "historical", "mean_diff": -0.01, "n": 12},
                          "strongest_gain": {"name": "paraphrase", "mean_diff": 0.09, "n": 15}})
    memo = dc.render_memo(evidence, dc.decide(evidence), ["task t1, trace abc"])
    for needle in ("Baseline | a", "Candidate | b", "Absolute delta (candidate − baseline) | +0.0500",
                   "[+0.0200, +0.0800]", "100 / 100, 100 / 100", "paraphrase (+0.0900, n=15)",
                   "historical (-0.0100, n=12)", "Task cost", "Latency | p50 12 ms", "Decision: Advance retrieval",
                   "UNASSIGNED", "NOT signed", "task t1, trace abc", "Cannot estimate real-world prevalence"):
        assert needle in memo, needle


def test_sequencing_advice_of_the_design() -> None:
    assert "PREVIOUS generator" in dc.sequencing_advice(True, True, False)[0]
    assert "context construction first" in dc.sequencing_advice(False, False, True)[0]
    assert dc.sequencing_advice(True, False, False) == []


def test_a_run_declared_without_answers_needs_no_citation_gate_but_everything_else() -> None:
    from app.evaluation.protocol.decision import missing_mandatory_evidence

    gates = {"authorization_isolation": True, "split_isolation": True, "temporal_cutoff": True,
             "reproducible_execution": True}
    run = {"experiment_id": "R", "gates": gates, "p95_latency_ms": 10.0}
    assert missing_mandatory_evidence(run) == ["safety gate 'citation_validity' not measured"]   # undeclared: required
    assert missing_mandatory_evidence({**run, "generates": False}) == []
    assert missing_mandatory_evidence({**run, "generates": False, "gates": {**gates, "temporal_cutoff": None}}) == [
        "safety gate 'temporal_cutoff' not measured"]
    assert missing_mandatory_evidence({**run, "generates": False}, min_faithfulness=0.8) == [
        "faithfulness not measured (a minimum is declared)"]
    assert missing_mandatory_evidence({**run, "generates": False, "p95_latency_ms": None}) == [
        "p95 latency not measured (a latency constraint is declared)"]
