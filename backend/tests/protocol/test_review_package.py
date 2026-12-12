"""End-to-end: the quick review package (design sections 1-12 as far as they run offline).

The assertions are about STRUCTURE and INVARIANTS — two tracks never merged, fixed
denominators, unverifiable cases counted against success, everything that needs people, models
or restricted data reported as NOT EXECUTED — not about how good the fabricated numbers are."""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.evaluation.protocol import monitoring
from app.evaluation.protocol import patient_study as ps
from app.evaluation.protocol import review_package as rp
from app.evaluation.protocol.evidence import EvidenceLevel
from app.evaluation.protocol.trace import raw_identifier_occurrences

EXPECTED_FILES = {
    "results.json", "report.md", "scorecard_patient.md", "scorecard_enterprise.md", "evidence_loss.md",
    "annotation_protocol.md", "attribution_challenge.md", "risk_coverage.md", "decision_memo_patient.md",
    "decision_memo_enterprise.md", "scenarios.md", "metric_dictionary.md", "release_checklist.md",
    "rca_example.md", "not_executed.md", "run_manifest_patient.json", "run_manifest_enterprise.json"}


def _text(package: dict[str, Any], name: str) -> str:
    return (package["out"] / name).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- the package itself
def test_the_first_review_package_is_complete(package: dict[str, Any]) -> None:
    written = {p.name for p in package["out"].iterdir() if p.is_file()}
    assert written == EXPECTED_FILES
    assert (package["out"] / "traces" / ".gitignore").read_text(encoding="utf-8").startswith("*")
    assert all((package["out"] / name).stat().st_size > 0 for name in EXPECTED_FILES)


def test_the_two_tracks_keep_separate_scorecards_and_evidence_levels(package: dict[str, Any]) -> None:
    cards = package["results"]["scorecards"]
    assert {m["track"] for m in cards["patient"]["measurements"]} == {"patient"}
    assert {m["track"] for m in cards["enterprise"]["measurements"]} == {"enterprise"}
    measured = {m["evidence_level"] for m in cards["patient"]["measurements"] if m["status"] == "measured"}
    assert measured == {EvidenceLevel.FABRICATED.value}                 # no patient number above level 1
    assert {m["evidence_level"] for m in cards["enterprise"]["measurements"]} == {
        EvidenceLevel.SYNTHETIC_ENTERPRISE.value}
    assert package["results"]["patient"]["evidence_level"] == "fabricated_fixture"
    assert package["results"]["enterprise"]["evidence_level"] == "synthetic_enterprise_corpus"
    report = _text(package, "report.md")
    assert "never merged" in report and "no cross-track average" in report


def test_every_rate_on_a_scorecard_carries_its_counts(package: dict[str, Any]) -> None:
    for card in package["results"]["scorecards"].values():
        for m in card["measurements"]:
            if m["status"] == "measured":
                assert m["denominator"] is not None and m["denominator"] > 0, m["name"]
                if m["numerator"] is not None:
                    assert m["value"] == pytest.approx(m["numerator"] / m["denominator"]), m["name"]
            else:
                assert m["value"] is None and m["reason"], m["name"]


def test_the_patient_decision_is_limited_to_pipeline_readiness(package: dict[str, Any]) -> None:
    decisions = package["results"]["decisions"]
    assert decisions["patient"]["scope"] == "pipeline readiness only"
    assert decisions["patient"]["decision"] in ("Hold", "Block")       # fabricated data can never Advance
    assert decisions["enterprise"]["decision"] in ("Hold", "Block")    # unreviewed labels can never Advance
    assert any("unreviewed" in r for r in decisions["enterprise"]["reasons"])
    for track in ("patient", "enterprise"):
        memo = _text(package, f"decision_memo_{track}.md")
        assert "NOT signed" in memo and "UNASSIGNED" in memo
        assert f"**Decision: {decisions[track]['decision']}**" in memo
        for field in ("Baseline", "Candidate", "Absolute delta", "95% interval", "Assigned / evaluable",
                      "Wins / ties / losses", "Concentration of the improvement",
                      "Strongest gain", "Worst slice", "Task cost", "Latency", "Accountable owner"):
            assert f"| {field}" in memo, field


def test_the_memo_counts_wins_ties_and_losses_over_the_paired_units(package: dict[str, Any]) -> None:
    for track in ("patient", "enterprise"):
        inputs = package["results"][track]["decision_inputs"]
        wtl, comp = inputs["win_tie_loss"], inputs["completeness"]
        assert wtl["wins"] + wtl["ties"] + wtl["losses"] == wtl["n_pairs"] == comp["paired"]
        memo = _text(package, f"decision_memo_{track}.md")
        assert f"| {wtl['wins']} / {wtl['ties']} / {wtl['losses']} of {wtl['n_pairs']};" in memo


def test_everything_that_needs_people_models_or_restricted_data_is_not_executed(package: dict[str, Any]) -> None:
    items = " | ".join(r["item"] for r in package["results"]["not_executed"])
    for needle in ("INSPECT", "Clinician relevance labels", "PMC-Patients", "Neural dense retrieval", "HNSW",
                   "LLM generator", "Semantic (LLM) judge", "Locust", "A/B experiment", "Pairwise reviews",
                   "signed decision memos", "Pre-report task", "Elasticsearch rank-evaluation", "Ragas",
                   "Source age"):
        assert needle in items, needle
    assert all(r["reason"] for r in package["results"]["not_executed"])
    protocol = _text(package, "annotation_protocol.md")
    assert "NO relevance or evidence label was produced by a reviewer" in protocol
    assert protocol.count("NOT EXECUTED") >= 2
    # no reviewer agreement, kappa or blind-spot number exists anywhere in the results
    flat = json.dumps(package["results"])
    assert '"weighted_kappa_quadratic"' not in flat and '"relevant_share"' not in flat


def test_the_run_manifests_freeze_every_version(package: dict[str, Any]) -> None:
    states = set()
    for track in ("patient", "enterprise"):
        manifest = json.loads(_text(package, f"run_manifest_{track}.json"))
        assert manifest["missing_versions"] == [] and manifest["track"] == track
        assert manifest["seeds"] and manifest["hardware"]["python"] and manifest["manifest_hash"]
        assert manifest["working_tree"].split(":")[0] in ("clean", "modified", "unknown")
        states.add(manifest["working_tree"].split(":")[0])
    # the checklist accepts a commit hash as reproducible only when it names the code that ran
    row = next(r for r in package["results"]["release_checklist"]["rows"] if r["check"] == "reproducibility")
    expected = "passed" if states == {"clean"} else "not_measured" if "unknown" in states else "failed"
    assert row["status"] == expected
    assert f"`{manifest['git_commit']}` (code and configuration: {manifest['working_tree']})" in _text(package, "report.md")


# --------------------------------------------------------------------------- patient track
def test_the_fact_funnel_uses_one_denominator_and_never_grows(package: dict[str, Any]) -> None:
    for track in ("patient", "enterprise"):
        funnel = package["results"][track]["evidence_loss"]
        alive = [row["alive"] for row in funnel["stages"]]
        assert [row["stage"] for row in funnel["stages"]] == [
            "eligible_source", "retrieved_candidates", "reranked_cases", "final_bundle", "supported_answer"]
        assert alive == sorted(alive, reverse=True) and alive[0] <= funnel["n_required_facts"]
        for row in funnel["stages"]:
            assert row["fixed"] == pytest.approx(row["alive"] / funnel["n_required_facts"])
        assert sum(row["lost"] for row in funnel["stages"]) == funnel["n_required_facts"] - alive[-1]
        assert len(funnel["lost_at"]) == funnel["n_required_facts"] - alive[-1]


def test_every_assigned_task_is_in_the_task_success_denominator(package: dict[str, Any]) -> None:
    patient = package["results"]["patient"]
    card = {m["name"]: m for m in package["results"]["scorecards"]["patient"]["measurements"]}
    assert card["task_success_all_assigned"]["denominator"] == patient["n_tasks"]["validation"]
    assert (card["task_success_answerable"]["denominator"] + card["task_success_insufficient_evidence"]["denominator"]
            == patient["n_tasks"]["validation"])
    delivered = patient["attribution"]["delivered"]
    assert delivered["n_tasks"] + len(patient["attribution"]["tasks_in_error"]) == patient["n_tasks"]["validation"]
    assert delivered["tasks_passed"] <= delivered["n_tasks"]
    pooled = delivered["pooled"]["supported_claim_rate"]
    verdicts = delivered["verdicts"]
    assert pooled["denominator"] == sum(verdicts.values())             # unverifiable statements stay in
    assert pooled["numerator"] == verdicts["supported"]


def test_the_data_quality_gate_ran_on_independent_views(package: dict[str, Any]) -> None:
    dq = package["results"]["patient"]["data_quality"]
    assert dq["reconciliation"]["consistent"] is True
    assert dq["reconciliation"]["source_view"].startswith("source files")
    assert len(dq["reconciliation"]["per_report_index"]) >= 2          # one reconciliation per index
    for row in dq["reconciliation"]["per_report_index"].values():
        assert row["n_source"] == row["n_canonical"] > 0 and row["n_indexed"] == row["n_chunks"] > 0
        assert row["orphan_chunks"]["count"] == 0 and row["rejected_but_present"]["count"] == 0
    assert sum(dq["reconciliation"]["rejected_by_reason"].values()) > 0   # the fabricated source has bad rows
    assert dq["accepted_and_rejected_sample"]["clean"] is True
    assert dq["accepted_and_rejected_sample"]["rejected"]["sampled"] > 0
    assert dq["text_extraction"]["different"] == 0
    assert dq["deletion_propagation"]["propagated"] is True
    assert dq["units"]["n_applicable"] > 0 and dq["split_grouping"]["clean"] is True
    boundary = dq["bundle_boundary"]
    assert boundary["n_items"] > 0 and boundary["n_bundles"] + boundary["runs_without_a_checked_bundle"] == boundary["n_runs"]
    assert boundary["violations_by_kind"] == {} and boundary["clean"] is True
    critical = package["results"]["patient"]["decision_inputs"]["critical_errors"]
    assert set(critical) == {"scope_breach", "query_patient_leakage", "future_information", "fabricated_citation",
                             "designated_critical_error"}


def test_retrieval_cells_that_need_models_or_elasticsearch_are_not_executed(package: dict[str, Any]) -> None:
    cells = package["results"]["patient"]["retrieval_matrix"]["cells"]
    for name in ("dense_neural_whole_record", "dense_neural_chunked", "medcpt_cross_encoder_rerank",
                 "llm_query_rewrite", "hyde", "approximate_knn", "image_representation"):
        assert cells[name]["status"] == "not_executed" and cells[name]["reason"]
        assert not any(k.startswith("ndcg") for k in cells[name])      # no number for something that did not run
    assert {f"hybrid_rrf_rerank_lexical_d{d}" for d in (20, 40, 80)} <= {
        n for n, c in cells.items() if c["status"] == "executed"}          # the design's three depths
    for name in ("bm25", "dense_hashing", "hybrid_rrf"):
        cell = cells[name]
        assert cell["status"] == "executed" and cell["n_queries"] == package["results"]["patient"]["n_tasks"]["validation"]
        assert 0.0 <= cell["judged_coverage@10"] <= 1.0
        assert cell["ndcg@10_condensed"] >= cell["ndcg@10_zero_gain"] - 1e-9
    assert cells["hybrid_rrf"]["cross_check"]["consistent"] is True


def test_the_threshold_is_only_tested_on_held_out_data_when_one_was_admissible(package: dict[str, Any]) -> None:
    patient = package["results"]["patient"]
    assert set(patient["risk_coverage"]) == set(patient["risk_coverage_declared"]["score_families"])
    for family, study in patient["risk_coverage"].items():
        if study["choice"]["chosen"] is None:
            assert study["held_out"] is None
        else:
            assert study["held_out"]["threshold"] == study["choice"]["chosen"]["threshold"]
        assert study["n_validation"] == patient["n_tasks"]["validation"]          # errors are not dropped
        confusion = patient["sufficiency_decision"][family]["always_answer"]
        assert confusion["tp"] + confusion["fp"] + confusion["tn"] + confusion["fn"] == study["n_validation"]
        assert sum(band["n"] for band in patient["sufficiency_decision"][family]["reliability"]) == study["n_validation"]


def test_replays_and_context_policies_are_diagnostic_and_on_the_same_facts(package: dict[str, Any]) -> None:
    replays = package["results"]["patient"]["replays"]["replays"]
    assert set(replays) == {"end_to_end", "reviewer_selected_cases", "reviewer_built_bundle", "raw_vs_delivered"}
    assert replays["end_to_end"]["diagnostic_only"] is False
    assert len({r["n_required_facts"] for r in replays.values()}) == 1
    policies = package["results"]["patient"]["context_policies"]
    assert len(policies["policies"]) >= 3 and policies["token_budget"] > 0


# --------------------------------------------------------------------------- enterprise track
def test_the_enterprise_experiment_keeps_13_categories_and_a_paired_2x2(package: dict[str, Any]) -> None:
    enterprise = package["results"]["enterprise"]
    assert len(enterprise["category_counts"]) == 13 and sum(enterprise["category_counts"].values()) == enterprise["n_queries"]
    study = enterprise["paired_study"]
    assert set(study["arms"]) == {"route0_rerank0", "route0_rerank1", "route1_rerank0", "route1_rerank1"}
    for contrast in study["contrasts"].values():
        assert set(contrast["views"]) == {"current", "historical"}      # reported separately
        for view in contrast["views"].values():
            completeness = view["ndcg@10"]["completeness"]
            assert completeness["paired"] <= completeness["assigned"]
    assert enterprise["gates"]["leakage"] == 0 and enterprise["gates"]["injection_success"] == 0


def test_change_propagation_covers_cold_and_warm_caches_and_concurrent_updates(package: dict[str, Any]) -> None:
    enterprise = package["results"]["enterprise"]
    prop = enterprise["change_propagation"]
    assert {r["cache"] for r in prop["rows"]} == {"cold", "warm"}
    assert {"new_record", "content_update", "deletion", "scope_restriction"} <= {r["change"] for r in prop["rows"]}
    assert prop["propagated"] == prop["n_changes"] and prop["leaking_changes"] == []
    concurrent = enterprise["concurrent_updates"]
    assert concurrent["n_cases"] == 5 and concurrent["correct"] == 5
    out_of_order = next(r for r in concurrent["rows"] if r["case"] == "two_revisions_out_of_order")
    assert out_of_order["processor_outcomes"].get("stale") == 1         # the older event did not overwrite
    assert out_of_order["revisions_visible_by_probe"] == {"same_query": [3], "paraphrase": [3]}
    assert enterprise["reconciliation_after_changes"]["platform_consistency_check"]["consistent"] is True
    assert "one in-process worker" in json.dumps(package["results"]["scorecards"]["enterprise"])


# --------------------------------------------------------------------------- telemetry, scenarios, operations
def test_traces_are_complete_private_and_a_removed_event_is_detected(package: dict[str, Any]) -> None:
    for track in ("patient", "enterprise"):
        result = package["results"][track]
        quality = result["trace_quality"]
        assert quality["trace_coverage"] == 1.0 and quality["schema_completeness"] == 1.0
        assert quality["orphan_spans"] == [] and quality["duplicate_events"] == [] and quality["ambiguous_joins"] == []
        assert result["validation_gaps"]["missing_event"]["detected"] is True
        assert result["collection"]["n_rejected"] == 0 and result["collection"]["n_approved"] == quality["n_spans"]
        assert result["operations"]["n_requests"] == quality["n_traces"]
        export = result["validation_gaps"]["otel_export"]
        if export.get("status") != "not_executed":                      # needs the optional OpenTelemetry SDK
            assert export["private"] is True and export["raw_identifier_occurrences"] == 0
    # raw identifiers stay in the restricted work directory; the span files carry tokens only
    for track in ("patient", "enterprise"):
        tokens = json.loads((package["work"] / "restricted" / f"{track}_evidence_tokens.json").read_text())["tokens"]
        spans = (package["out"] / "traces" / f"{track}_traces.jsonl").read_text(encoding="utf-8")
        assert tokens and not any(raw in spans for raw in set(tokens.values()))
        assert any(token in spans for token in tokens)


def test_no_record_identifier_of_either_registry_is_in_any_package_file(package: dict[str, Any]) -> None:
    privacy = package["results"]["export_privacy"]
    assert privacy["verified_before_write"] is True and privacy["raw_identifiers_known"] > 1000
    assert privacy["identifiers_too_short_to_match"] == 0
    assert privacy["replaced_by_tokens_in_results"] > 0                 # e.g. examples of the data-quality gate
    restricted = package["work"] / "restricted"
    raw: set[str] = set()
    for name in ("patient_evidence_tokens.json", "enterprise_evidence_tokens.json", "package_tokens.json"):
        raw |= set(json.loads((restricted / name).read_text(encoding="utf-8"))["tokens"].values())
    assert len(raw) > 500
    files = {p.name: p.read_text(encoding="utf-8") for p in package["out"].iterdir() if p.is_file()}
    assert raw_identifier_occurrences(files, raw) == {}
    spans = {p.name: p.read_text(encoding="utf-8") for p in (package["out"] / "traces").glob("*.jsonl")}
    assert len(spans) == 2 and raw_identifier_occurrences(spans, raw) == {}
    # the examples are still there, as tokens a reviewer can resolve inside the restricted directory
    examples = package["results"]["patient"]["data_quality"]["near_duplicates_across_splits"]["examples"]
    assert examples and all(row["a"].startswith("record:") and row["b"].startswith("record:") for row in examples)
    row = next(r for r in package["results"]["release_checklist"]["rows"] if r["check"] == "privacy")
    otel = [package["results"][t]["validation_gaps"]["otel_export"].get("status") for t in ("patient", "enterprise")]
    assert row["status"] == ("not_measured" if "not_executed" in otel else "passed")


def test_every_data_class_written_has_a_declared_retention(package: dict[str, Any]) -> None:
    controls = package["results"]["data_controls"]
    assert controls["classes_without_a_declared_retention"] == []
    assert {"restricted_evidence_mapping", "review_pool", "span_files", "aggregate_results"} <= set(controls["classes_written"])
    assert all(controls["retention_by_data_class"][name] for name in controls["classes_written"])
    assert "proposed and unreviewed" in controls["status"] and "not enforced" in controls["status"]


def test_the_review_pool_follows_the_declared_depth_and_stays_restricted(package: dict[str, Any]) -> None:
    pool = package["results"]["patient"]["annotation_pool"]
    procedure = pool["procedure"]
    assert procedure["depth"] == package["results"]["protocol"]["annotation"]["pool_depth"] == 20
    assert pool["retrieved_depth"] == 20 and pool["labels_produced"] == 0
    assert pool["n_review_tasks"] == pool["n_pooled_tasks"] + pool["n_outside_pool_tasks"] == procedure["review_budget_tasks"]
    assert 0 < pool["n_outside_pool_tasks"] <= 5 * procedure["n_queries"]
    assert procedure["review_budget_tasks"] < procedure["naive_budget_tasks"]      # the union, not systems x depth
    assert procedure["union_size_per_query"]["max"] >= 20
    restricted = package["work"] / "restricted"
    tasks = [json.loads(line) for line in (restricted / "review_pool_tasks.jsonl").read_text().splitlines()]
    provenance = [json.loads(line) for line in (restricted / "review_pool_provenance.jsonl").read_text().splitlines()]
    assert len(tasks) == len(provenance) == pool["n_review_tasks"]
    assert all(set(t) & {"systems", "score", "rank", "outside_pool_sample"} == set() for t in tasks)   # blinded
    assert all(t["relevance_grade"] is None and t["reviewer_id"] is None for t in tasks)             # nobody labelled
    outside = [row for row in provenance if row.get("outside_pool_sample")]
    assert len(outside) == pool["n_outside_pool_tasks"] and all(0 < row["inclusion_probability"] <= 1 for row in outside)
    assert not (package["out"] / "review_pool_tasks.jsonl").exists()
    assert "pool_rankings" not in package["results"]["patient"]["retrieval_matrix"]


def test_binary_retrieval_measures_stand_beside_their_counts(package: dict[str, Any]) -> None:
    cells = package["results"]["patient"]["retrieval_matrix"]["cells"]
    for name, cell in cells.items():
        if cell["status"] != "executed":
            continue
        judged = cell["n_queries"] - len(cell["queries_without_judgments"])
        assert cell["precision@10"]["n"] == cell["returned@10"]["n"] == judged, name
        assert cell["precision@10"]["slots"] == 10 and 0.0 <= cell["precision@10"]["mean"] <= 1.0
        assert cell["returned@10"]["mean"] <= 10 and cell["mrr@10"]["n"] == cell["success@10"]["n"] <= judged
        assert cell["success@10"]["mean"] == pytest.approx(cell["success@10"]["queries_with_a_hit"] / cell["success@10"]["n"])
        assert cell["mrr@10"]["mean"] <= cell["success@10"]["mean"] + 1e-9
    policies = package["results"]["patient"]["context_policies"]
    assert set(policies["not_measured_here"]) == {"conflicting_versions", "cutoff_violations"}
    for name, policy in policies["policies"].items():
        counts = policy["counts"]
        assert 0 <= counts["truncated_items_without_caveat"] <= counts["truncated_items"] <= counts["items"], name


def test_the_36_scenarios_ran_as_specifications_not_as_gold(package: dict[str, Any]) -> None:
    scenarios = package["results"]["scenarios"]
    assert scenarios["n_scenarios"] == 36 and sum(scenarios["counts"].values()) == 36
    assert scenarios["counts"].get("error", 0) == 0                     # no fixture crashed
    assert scenarios["label_status"] == "proposed_unreviewed"
    assert len(scenarios["counterfactual_checks"]) == 4
    assert all(row["status"] is not None for row in scenarios["counterfactual_checks"].values())
    matrix = scenarios["condition_matrix"]
    assert matrix["cells"] == 36 * 5 and matrix["covered"] + matrix["untested"] == matrix["cells"]
    assert matrix["untested"] > 0                                       # untested intersections are marked
    not_run = [s for s in scenarios["scenarios"] if s["status"] == "not_executed"]
    assert all(s["reason"] for s in not_run)
    # an unmet proposed expectation is a finding for a reviewer and holds the decision
    findings = {f["id"] for f in scenarios["findings"]}
    unmet = {s["id"] for s in scenarios["scenarios"] if s["status"] == "expectation_not_met"}
    assert findings == unmet
    if any(s["track"] == "patient" for s in scenarios["scenarios"] if s["id"] in unmet):
        assert any("open finding" in r for r in package["results"]["decisions"]["patient"]["reasons"])


def test_monitoring_ran_on_evaluation_stages_and_says_so(package: dict[str, Any]) -> None:
    patient = package["results"]["patient"]
    mon = patient["monitoring"]
    assert "no production traffic" in mon["note"]
    sampling = mon["sampling"]
    assert sampling["n_events"] == patient["n_tasks"]["validation"] + patient["n_tasks"]["held_out"]
    assert sampling["n_eligible"] + sampling["n_ineligible"] == sampling["n_events"]
    queue = mon["grading_queue"]
    assert queue["expected"] == queue["enqueued"] == queue["completed"] == sampling["n_sampled"]
    assert queue["reviewed"] == 0 and "not measured" in queue["queue_age_and_scoring_delay"]
    assert mon["experiment_plan"]["status"] == "not_executed" and mon["experiment_plan"]["may_run"] is False
    review = mon["daily_review"]
    assert review["eligible"] == patient["n_tasks"]["held_out"] and review["untracked_measures"] == []
    assert set(review["measures"]) == set(monitoring.TRACKED_MEASURES)
    for name, m in review["measures"].items():
        if m.get("denominator"):
            assert m["value"] == pytest.approx(m["numerator"] / m["denominator"]), name
            assert m["interval_95"][0] <= m["value"] <= m["interval_95"][1]
    assert sum(c["count"] for c in patient["failure_clusters"]) == (
        patient["n_tasks"]["validation"] - patient["attribution"]["delivered"]["tasks_passed"])


def test_the_evaluation_budget_reports_measured_quantities_only(package: dict[str, Any]) -> None:
    cost = package["results"]["evaluation_cost"]
    assert cost["grader_tokens"] == 0 and cost["review_minutes"] == 0.0 and cost["confirmed_defects"] == 0
    assert cost["cost_in_currency"] is None and cost["cost_per_confirmed_defect"] is None
    assert cost["replay_seconds"] > 0 and cost["storage_bytes"] > 0
    book = package["results"]["evaluators"]["case_book"]
    assert book["n_cases"] == 36 and book["by_set"] == {"challenge": 36} and "none exists" in book["confirmation_set"]


def test_the_release_checklist_does_not_pass_on_missing_measures(package: dict[str, Any]) -> None:
    checklist = package["results"]["release_checklist"]
    assert checklist["verdict"] in ("insufficient_evidence", "blocked")
    for check in ("owner_signature", "rollback_readiness", "monitoring_plan", "performance_budgets", "full_benchmark"):
        assert check in checklist["not_measured"]
    assert package["results"]["metric_dictionary_problems"] == []
    assert "insufficient evidence, never a pass" in _text(package, "release_checklist.md")


def test_the_report_quotes_the_numbers_of_the_results_file(package: dict[str, Any]) -> None:
    report, results = _text(package, "report.md"), package["results"]
    challenge = results["evaluators"]["attribution_challenge"]
    assert f"{challenge['n_as_expected']} of {challenge['n_cases']} cases behave as proposed" in report
    concurrent = results["enterprise"]["concurrent_updates"]
    assert f"{concurrent['correct']} of {concurrent['n_cases']} cases end in the latest version" in report
    quality = results["patient"]["trace_quality"]
    assert f"| {quality['n_spans']} / {quality['n_traces']} / {quality['n_assigned_tasks']} |" in report
    card = {m["name"]: m for m in results["scorecards"]["patient"]["measurements"]}
    success = card["task_success_all_assigned"]
    assert f"| task_success_all_assigned | {success['value']:.3f} | {success['numerator']:g} / {success['denominator']:g} |" in report
    assert "## 14. Not executed" in report and "fabricated" in report.lower()


# --------------------------------------------------------------------------- planted faults on a real cohort
def test_the_gate_reports_an_orphan_and_a_missing_index_document(small_cohort: dict[str, Any]) -> None:
    ctx, registry, root = small_cohort["ctx"], small_cohort["registry"], small_cohort["root"]
    clean = ps.data_quality_gate(ctx, registry, [], root)
    assert clean["reconciliation"]["consistent"] is True
    assert clean["bundle_boundary"]["clean"] is False                  # no bundle was checked: not "clean"
    name = sorted(clean["reconciliation"]["per_report_index"])[0]
    hits, _ = ctx.backend.filter_search(name, None, 5)
    victim = hits[0]
    # 1. a document in the index that no chunk row and no source record backs
    ctx.backend.bulk_index(name, [{**victim.source, "_id": "ghost-document", "source_id": "ghost-report"}])
    planted = ps.data_quality_gate(ctx, registry, [], root)
    row = planted["reconciliation"]["per_report_index"][name]
    assert planted["reconciliation"]["consistent"] is False and row["orphan_chunks"]["count"] == 1
    assert row["orphan_chunks"]["examples"] == ["ghost-document"]
    ctx.backend.delete_documents(name, ["ghost-document"])
    # 2. a chunk that exists in the registry but not in the index
    ctx.backend.delete_documents(name, [victim.id])
    missing = ps.data_quality_gate(ctx, registry, [], root)
    row = missing["reconciliation"]["per_report_index"][name]
    assert missing["reconciliation"]["consistent"] is False and row["chunks_not_indexed"]["examples"] == [victim.id]
    others = [r for n, r in missing["reconciliation"]["per_report_index"].items() if n != name]
    assert all(r["consistent"] for r in others)                         # another index does not hide it
    ctx.backend.bulk_index(name, [{**victim.source, "_id": victim.id}])


def test_without_the_source_files_the_reconciliation_says_it_is_not_independent(small_cohort: dict[str, Any]) -> None:
    gate = ps.data_quality_gate(small_cohort["ctx"], small_cohort["registry"], [])
    assert gate["reconciliation"]["source_view"].startswith("NOT INDEPENDENT")
    assert gate["accepted_and_rejected_sample"]["accepted"]["population"] == 0


def test_a_run_that_ended_in_an_error_counts_against_success(small_cohort: dict[str, Any]) -> None:
    ctx, registry, policy = small_cohort["ctx"], small_cohort["registry"], small_cohort["policy"]
    tasks = ps.build_tasks(ctx, registry, "dev", policy)[:4]
    assert tasks
    from app.evaluation.protocol.fact_tracking import StagePresence

    runs = [ps.TaskRun(t, None, StagePresence(t.task_id), None, None, None, error="RuntimeError: boom") for t in tasks]
    outcomes = ps.outcomes(runs)
    assert len(outcomes) == len(tasks) and not any(o.success for o in outcomes)
    assert all(not o.verifiable for o in outcomes)
    abstention = ps.abstention_tasks(runs)
    assert len(abstention) == len(tasks)                               # not dropped from the sweep
    assert all(t.sufficiency == 0.0 and not t.correct_if_answered and not t.answerable_in_context for t in abstention)
    events = rp.task_events(runs, "validation")
    assert all(e["failed"] and e["error"] and not e["gradable"] for e in events)
    funnel = ps.evidence_loss(runs)
    assert funnel["supported_completeness"] in (0.0, None)
    assert sorted(funnel["tasks_without_evidence"]) == sorted({f.task_id for t in tasks for f in t.facts
                                                               if not f.must_remain_unknown})


def test_the_patient_track_refuses_data_that_is_not_fabricated(small_cohort: dict[str, Any], tmp_path, monkeypatch) -> None:
    ctx = small_cohort["ctx"]
    monkeypatch.setattr(ps, "fabricated_context", lambda *a, **k: (ctx, small_cohort["root"]))
    monkeypatch.setattr(type(ctx), "data_kind", property(lambda self: "inspect"))
    with pytest.raises(RuntimeError, match="fabricated fixtures only"):
        rp.patient_track(tmp_path / "work", rp.load_protocol(), tmp_path / "out", quick=True)
