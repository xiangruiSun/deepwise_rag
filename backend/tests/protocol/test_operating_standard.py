"""The operating standard of design section 11: telemetry contract and collection, metric
dictionary, versioned cases, sampling, grading queue, drift, experiment plan, release
checklist and root-cause template.  Everything runs on constructed events: there is no
production traffic, and nothing here stands in for it."""

from __future__ import annotations

import copy
import json

import pytest

from app.evaluation.protocol import casebook as cb
from app.evaluation.protocol import monitoring as mo
from app.evaluation.protocol import registry
from app.evaluation.protocol import scenarios as sc
from app.evaluation.protocol import trace as tr

STAGES = (("scope_evaluation", True), ("search.bm25", False), ("bundle_selection", True), ("generation", True),
          ("delivery", True))


def _recorder(n_tasks: int = 3, abstain: tuple[str, ...] = ()) -> tr.TraceRecorder:
    recorder = tr.TraceRecorder(tr.RestrictedEvidenceStore(salt="test"))
    for i in range(n_tasks):
        task, trace_id = f"t{i}", recorder.new_trace()
        refs = recorder.store.tokens("case", [f"case_{i}_a", f"case_{i}_b"])
        recorder.record(trace_id, "scope_evaluation", task, 0.1)
        recorder.record(trace_id, "search.bm25", task, 2.0, refs)
        if task in abstain:
            recorder.record(trace_id, "delivery", task, 3.0, outcome="abstained")
            continue
        recorder.record(trace_id, "bundle_selection", task, 1.0, refs[:1])
        span = recorder.record(trace_id, "generation", task, 5.0, refs[:1])
        span.usage = {"input_tokens": 100.0, "output_tokens": 20.0}
        recorder.record(trace_id, "delivery", task, 10.0 * (i + 1), refs[:1])
    return recorder


# --------------------------------------------------------------------------- telemetry contract
def test_a_complete_run_is_reconstructable() -> None:
    quality = tr.telemetry_quality(_recorder().spans, STAGES, ["t0", "t1", "t2"])
    assert quality["reconstructable"] and quality["trace_coverage"] == 1.0 and quality["schema_completeness"] == 1.0
    assert (quality["n_spans"], quality["n_traces"], quality["retries"]) == (15, 3, 0)
    assert quality["logical_operations"] == 15 and quality["retries_per_logical_operation"] == 0.0


def test_a_justified_abstention_may_skip_the_later_stages() -> None:
    quality = tr.telemetry_quality(_recorder(abstain=("t1",)).spans, STAGES, ["t0", "t1", "t2"])
    assert quality["reconstructable"] and quality["abstained_traces"] == 1


def test_a_missing_mandatory_span_is_an_evaluation_failure() -> None:
    spans = [s for s in _recorder().spans if not (s.task_id == "t1" and s.operation == "bundle_selection")]
    quality = tr.telemetry_quality(spans, STAGES, ["t0", "t1", "t2"])
    assert list(quality["traces_missing_mandatory_spans"].values()) == [["bundle_selection"]]
    assert not quality["reconstructable"]


def test_an_assigned_task_without_a_terminal_event_lowers_coverage() -> None:
    quality = tr.telemetry_quality(_recorder().spans, STAGES, ["t0", "t1", "t2", "never_ran"])
    assert quality["tasks_without_terminal_event"] == ["never_ran"]
    assert quality["trace_coverage"] == pytest.approx(3 / 4) and not quality["reconstructable"]


def test_orphans_duplicates_ambiguous_joins_and_retries_are_reported() -> None:
    recorder = _recorder()
    trace_id = recorder.spans[0].trace_id
    recorder.record(trace_id, "search.bm25", "t0", 1.0, parent_span_id="no_such_parent")     # orphan + duplicate
    quality = tr.telemetry_quality(recorder.spans, STAGES)
    assert len(quality["orphan_spans"]) == 1 and quality["duplicate_events"][0]["operation"] == "search.bm25"
    assert not quality["reconstructable"]

    retried = _recorder()
    retried.record(retried.spans[0].trace_id, "search.bm25", "t0", 1.0, attempt=2)           # a second attempt
    quality = tr.telemetry_quality(retried.spans, STAGES)
    assert quality["retries"] == 1 and quality["duplicate_events"] == []
    assert quality["retries_per_logical_operation"] == pytest.approx(1 / 15)

    ambiguous = _recorder()
    ambiguous.spans[-1].span_id = ambiguous.spans[0].span_id                                  # one id, two spans
    other_trace = ambiguous.new_trace()
    ambiguous.record(other_trace, "delivery", "t0", 1.0)                                      # t0 under two traces
    joins = tr.telemetry_quality(ambiguous.spans, STAGES)["ambiguous_joins"]
    assert {"span_id": ambiguous.spans[0].span_id, "count": 2} in joins
    assert {"task_id": "t0", "attempt": 1, "traces": 2} in joins


def test_schema_completeness_counts_missing_required_fields_and_the_error_class() -> None:
    recorder = _recorder(1)
    assert tr.telemetry_quality(recorder.spans, STAGES)["schema_completeness"] == 1.0
    recorder.spans[0].component = ""
    recorder.spans[1].outcome = "error"                                # an error without an error class
    n = len(recorder.spans) * len(tr.REQUIRED_FIELDS) + 1
    assert tr.telemetry_quality(recorder.spans, STAGES)["schema_completeness"] == pytest.approx((n - 2) / n)
    for name in ("sampling_probability", "operation_id", "occurred_at", "ingested_at", "outcome", "duration_ms"):
        assert name in tr.REQUIRED_FIELDS


def test_a_span_records_its_error_class_and_its_parent() -> None:
    recorder = tr.TraceRecorder()
    trace_id = recorder.new_trace()
    with pytest.raises(KeyError):
        with recorder.span(trace_id, "delivery", "t"):
            with recorder.span(trace_id, "generation", "t"):
                raise KeyError("boom")
    inner, outer = recorder.spans
    assert inner.outcome == outer.outcome == "error" and inner.error_class == "KeyError"
    assert inner.parent_span_id == outer.span_id and inner.duration_ms is not None


def test_spans_carry_tokens_never_raw_identifiers() -> None:
    recorder = _recorder()
    raw = {f"case_{i}_{s}" for i in range(3) for s in "ab"}
    exported = " ".join(str(s.as_dict()) for s in recorder.spans)
    assert not any(r in exported for r in raw)
    token = recorder.spans[1].evidence_refs[0]
    assert recorder.store.resolve(token) is None                      # nobody is authorized by default
    assert "case_0_a" in recorder.store.raw_identifiers()
    other_salt = tr.RestrictedEvidenceStore(salt="other").token("case", "case_0_a")
    assert other_salt != token                                        # tokens are not portable across stores


def test_every_evidence_lookup_is_authorized_and_audited() -> None:
    store = tr.RestrictedEvidenceStore(salt="s", authorized={"reviewer-1"})
    token = store.token("case", "case_0_a")
    assert store.resolve(token) is None                               # no principal
    assert store.resolve(token, "intern", purpose="curiosity") is None
    assert store.resolve(token, "reviewer-1", purpose="first-loss review") == "case_0_a"
    assert store.resolve("case:0000000000000000", "reviewer-1") is None
    assert [(e["principal"], e["granted"], e["found"]) for e in store.access_log] == [
        (None, False, False), ("intern", False, False), ("reviewer-1", True, True), ("reviewer-1", True, False)]
    assert store.access_log[2]["purpose"] == "first-loss review"
    assert "case_0_a" not in json.dumps(store.access_log)            # the log holds tokens, never raw identifiers


def test_a_deleted_record_disappears_from_the_mapping_and_from_derived_spans() -> None:
    recorder = _recorder()
    recorder.store.authorized = frozenset({"reviewer-1"})
    token = recorder.spans[1].evidence_refs[0]
    carrying = sum(1 for s in recorder.spans for ref in s.evidence_refs if ref == token)
    assert carrying >= 1 and recorder.store.resolve(token, "reviewer-1") == "case_0_a"
    gone = recorder.store.forget("case_0_a")
    assert gone == [token] and recorder.store.forget("case_0_a") == []
    assert recorder.store.resolve(token, "reviewer-1") is None        # authorized, and still nothing to resolve
    purged, removed = tr.purge_evidence(recorder.spans, gone)
    assert removed == carrying and not any(token in s.evidence_refs for s in purged)
    assert sum(len(s.evidence_refs) for s in purged) == sum(len(s.evidence_refs) for s in recorder.spans) - removed
    assert any(token in s.evidence_refs for s in recorder.spans)      # the input is not modified


def test_identifiers_are_tokenized_before_export_and_a_leftover_refuses_the_write() -> None:
    from app.evaluation.protocol.report import refuse_identifiers

    raw = {"imp_00045", "doc_0123456789abcdef", "case_ab12cd34", "abc"}
    store = tr.RestrictedEvidenceStore(salt="s", authorized={"reviewer-1"})
    results = {"examples": [{"a": "imp_00045", "b": "report imp_00045 repeats imp_00045."}],
               "chunk": "doc_0123456789abcdef-00003", "by_case": {"case_ab12cd34": 2},
               "prose": "an abc of imports and doc_0123456789abcdefg", "n": 3, "nested": ("case_ab12cd34", None)}
    clean, replaced = tr.tokenize_identifiers(results, raw, store)
    assert replaced == 6
    text = json.dumps(clean)
    assert not any(r in text.replace("doc_0123456789abcdefg", "") for r in raw if len(r) >= 6)
    assert "an abc of imports and doc_0123456789abcdefg" in text      # short strings and longer words are left alone
    assert clean["chunk"].endswith("-00003") and clean["chunk"].startswith("record:")
    assert clean["n"] == 3 and clean["nested"][1] is None
    token = clean["examples"][0]["a"]
    assert store.resolve(token, "reviewer-1") == "imp_00045"          # resolvable inside the restricted environment
    assert tr.raw_identifier_occurrences({"results.json": text}, raw) == {}
    refuse_identifiers({"results.json": text, "report.md": "nothing here"}, raw)      # does not raise
    # a planted leftover: the write is refused and the message does not repeat the identifier
    with pytest.raises(RuntimeError, match=r"report\.md \(2\)") as refused:
        refuse_identifiers({"results.json": text, "report.md": "see imp_00045 and doc_0123456789abcdef-00001"}, raw)
    assert "imp_00045" not in str(refused.value) and "results.json" not in str(refused.value)


def test_jsonl_round_trip_keeps_the_spans(tmp_path) -> None:
    recorder = _recorder()
    path = tmp_path / "spans.jsonl"
    assert recorder.export_jsonl(path) == 15
    loaded = tr.load_spans(path)
    assert [s.as_dict() for s in loaded] == [s.as_dict() for s in recorder.spans]


def test_the_stage_where_a_reference_is_lost_is_read_from_the_trace() -> None:
    recorder = _recorder(1)
    kept, lost = recorder.spans[1].evidence_refs
    assert tr.first_loss(recorder.spans, lost, STAGES) == {
        "token": lost, "last_present": "search.bm25", "first_absent": "bundle_selection"}
    assert tr.first_loss(recorder.spans, kept, STAGES)["first_absent"] is None
    assert tr.first_loss(recorder.spans, "case:never", STAGES)["last_present"] is None


# --------------------------------------------------------------------------- collection, operations
def test_the_collector_rejects_incomplete_spans_and_redacts_sensitive_attributes() -> None:
    recorder = _recorder(2)
    recorder.spans[0].attributes = {"strategy": "hybrid", "query_text": "chest pain in case_0_a",
                                    "note": "see case_1_b"}
    recorder.spans[1].evidence_refs = ["case:0123456789abcdef", "case_0_a"]        # one raw id slipped in
    recorder.spans[2].component = ""                                              # required field missing
    recorder.spans[3].outcome = "error"                                           # error without a class
    report = tr.collect(recorder.spans, {"case_0_a", "case_1_b"})
    assert report["n_received"] == 10 and report["n_approved"] == 8 and report["n_rejected"] == 2
    assert {tuple(r["missing"]) for r in report["rejected"]} == {("component",), ("error_class",)}
    first = report["approved"][0]
    assert first.attributes == {"strategy": "hybrid", "query_text": "[redacted]", "note": "[redacted]"}
    assert report["redacted_attributes"] == 2 and report["redacted_evidence_references"] == 1
    assert report["approved"][1].evidence_refs == ["case:0123456789abcdef", "[redacted]"]
    assert report["sampling_decisions"] == {"1": 8}
    assert recorder.spans[0].attributes["query_text"].startswith("chest pain")   # the input is not modified


def test_a_clean_stream_passes_the_collector_untouched() -> None:
    recorder = _recorder()
    report = tr.collect(recorder.spans, {"case_0_a"})
    assert report["n_approved"] == 15 and report["n_rejected"] == 0
    assert report["redacted_attributes"] == 0 and report["redacted_evidence_references"] == 0


def test_operations_measures_are_read_from_the_terminal_spans() -> None:
    summary = tr.operations_summary(_recorder(3, abstain=("t2",)).spans)
    assert summary["n_requests"] == 3 and summary["n_with_end_to_end_time"] == 3
    assert summary["end_to_end_ms"] == {"p50": 10.0, "p95": 20.0, "p99": 20.0}    # 3.0, 10.0, 20.0 (nearest rank)
    assert summary["abstained"] == 1 and summary["requests_with_an_error_span"] == 0
    assert summary["tokens_in"] == 200.0 and summary["tokens_out"] == 40.0
    assert "time_to_first_token" in summary["not_measured"]
    assert tr.operations_summary([])["end_to_end_ms"]["p95"] is None


def test_the_run_manifest_lists_every_unfrozen_version() -> None:
    versions = dict.fromkeys(tr.VERSION_FIELDS, "v1")
    manifest = tr.build_manifest("run", "patient", "fabricated_fixture", versions, "snapshot", seeds={"s": 1})
    assert manifest.missing_versions() == [] and manifest.as_dict()["semconv"]["attributes_used"]
    del versions["rubric"]
    incomplete = tr.build_manifest("run", "patient", "fabricated_fixture", versions, "snapshot", seeds={"s": 1})
    assert incomplete.missing_versions() == ["rubric"]
    assert incomplete.manifest_hash != manifest.manifest_hash
    again = tr.build_manifest("another id", "patient", "fabricated_fixture", dict.fromkeys(tr.VERSION_FIELDS, "v1"),
                              "snapshot", seeds={"s": 1})
    assert again.manifest_hash == manifest.manifest_hash              # the hash ignores run id and timestamp


# --------------------------------------------------------------------------- metric dictionary
def test_the_metric_dictionary_is_valid_and_covers_every_layer() -> None:
    dictionary = registry.load_dictionary()
    assert registry.validate_dictionary(dictionary) == []
    assert {m["layer"] for m in dictionary["metrics"]} == set(registry.LAYERS)
    names = {m["name"] for m in dictionary["metrics"]}
    for required in ("ndcg@10", "judged_coverage@10", "required_fact_retention", "supported_claim_rate",
                     "attribution_accuracy", "false_refusal_rate", "task_success_all_assigned",
                     "bundle_postcondition", "retries_per_logical_operation", "injection_success_rate",
                     "wrongful_refusal_rate", "end_to_end_latency_percentiles", "trace_completeness",
                     "sufficiency_decision_quality", "grading_coverage"):
        assert required in names, required
    inapplicable = {m["name"]: m["inapplicable_reason"] for m in dictionary["metrics"]
                    if m.get("applicable", True) is False}
    assert "write_success_rate" in inapplicable and "read-only" in inapplicable["write_success_rate"]
    assert "no weighted" in (registry.DESIGN_DIR / "metric_dictionary.yaml").read_text(encoding="utf-8").lower()


@pytest.mark.parametrize(("mutate", "needle"), [
    (lambda m: m.pop("denominator"), "missing 'denominator'"),
    (lambda m: m.pop("owner"), "missing 'owner'"),
    (lambda m: m.update(action="  "), "missing 'action'"),
    (lambda m: m.update(layer="vibes"), "unknown layer"),
    (lambda m: m.update(tracks=["patient", "martian"]), "tracks must be"),
    (lambda m: m.update(implemented_by="app.evaluation.protocol.attribution.no_such_function"), "cannot be resolved"),
    (lambda m: m.update(implemented_by="no_such_package.module"), "cannot be resolved"),
    (lambda m: m.pop("implemented_by"), "no implementation"),
    (lambda m: m.update(applicable=False), "needs a reason"),
])
def test_a_planted_dictionary_fault_is_reported(mutate, needle: str) -> None:
    dictionary = copy.deepcopy(registry.load_dictionary())
    mutate(dictionary["metrics"][0])
    problems = registry.validate_dictionary(dictionary)
    assert len(problems) == 1 and needle in problems[0], problems


def test_duplicate_metrics_and_a_missing_version_are_reported() -> None:
    dictionary = copy.deepcopy(registry.load_dictionary())
    dictionary["metrics"].append(copy.deepcopy(dictionary["metrics"][0]))
    del dictionary["version"]
    problems = registry.validate_dictionary(dictionary)
    assert any("defined twice" in p for p in problems) and any("no version" in p for p in problems)


def test_the_rendered_dictionary_names_inapplicable_metrics_with_their_reason() -> None:
    text = registry.render_dictionary(registry.load_dictionary())
    assert "NOT APPLICABLE: the retriever is read-only" in text and "| ndcg@10 | retrieval |" in text


# --------------------------------------------------------------------------- versioned cases
def _case(case_id: str, request: str = "Compare the D-dimer of both cases", **extra: object) -> cb.Case:
    fields: dict = {"case_id": case_id, "provenance": "constructed for a test", "request": request,
                        "expected_behavior": "both values with their units", "label_source": "test",
                        "difficulty": "routine", "slices": ("structured facts",), "applicable_versions": {"source": "v1"}}
    fields.update(extra)
    return cb.Case(**fields)


def test_the_36_scenarios_are_valid_versioned_cases() -> None:
    spec = sc.load_scenarios()
    cases = cb.cases_from_scenarios(spec)
    assert len(cases) == 36 and len({c.case_id for c in cases}) == 36
    assert all(cb.validate_case(c) == [] for c in cases)
    assert {c.review_status for c in cases} == {"proposed_unreviewed"}        # designs, not gold data


@pytest.mark.parametrize(("change", "needle"), [
    ({"request": " "}, "missing 'request'"),
    ({"slices": ()}, "no slice"),
    ({"applicable_versions": {}}, "no applicable version"),
    ({"review_status": "looks fine"}, "unknown review status"),
    ({"required_operations": ("cite",), "forbidden_operations": ("cite",)}, "both required and forbidden"),
    ({"version": 2, "superseded_versions": (1, 2)}, "listed as superseded"),
])
def test_an_incomplete_case_is_rejected(change: dict, needle: str) -> None:
    problems = cb.validate_case(_case("c", **change))
    assert len(problems) == 1 and needle in problems[0]
    with pytest.raises(ValueError):
        cb.CaseBook().add(_case("c", **change), "stable")


def test_a_case_sits_in_exactly_one_set() -> None:
    book = cb.CaseBook()
    book.add(_case("c1"), "stable")
    with pytest.raises(ValueError, match="already in the stable set"):
        book.add(_case("c1"), "confirmation")
    with pytest.raises(ValueError, match="unknown case set"):
        book.add(_case("c2"), "holdout-ish")


def test_rewritten_failures_must_not_leak_into_the_confirmation_set() -> None:
    book = cb.CaseBook()
    book.add(_case("failure"), "challenge")
    book.add(_case("independent", "Which case has the later procedure date and by how many days"), "confirmation")
    assert book.holdout_leaks()["clean"]
    book.add(_case("rewrite", "State which of the two cases shows the larger clot burden", derived_from="failure"),
             "confirmation")
    book.add(_case("copy", "Compare the D-dimer of both cases please"), "confirmation")
    leaks = book.holdout_leaks()
    assert leaks["leaks_by_lineage"] == [{"case": "rewrite", "shares_root_with": "failure"}]
    assert [l["case"] for l in leaks["leaks_by_near_duplicate"]] == ["copy"] and not leaks["clean"]
    assert book.summary()["by_set"] == {"challenge": 1, "confirmation": 3}


def test_labels_are_flagged_for_refresh_when_the_source_or_policy_changes() -> None:
    book = cb.CaseBook()
    book.add(_case("old", applicable_versions={"source": "v1", "policy": "p1"}), "stable")
    book.add(_case("current", applicable_versions={"source": "v2"}), "stable")
    assert book.stale_labels({"source": "v2", "policy": "p1"}) == [
        {"case_id": "old", "changed": {"source": {"labelled": "v1", "current": "v2"}}}]
    assert book.stale_labels({"source": "v1", "policy": "p1"}) == [
        {"case_id": "current", "changed": {"source": {"labelled": "v2", "current": "v1"}}}]


# --------------------------------------------------------------------------- sampling
def _events(n: int = 400) -> list[dict]:
    return [{"event_id": f"e{i}", "stratum": "rare" if i % 20 == 0 else "common",
             "outcome": "failed" if i % 10 == 0 else "ok", "failed": i % 10 == 0, "private": i % 50 == 1}
            for i in range(n)]


def test_eligibility_is_filtered_before_sampling_and_probabilities_are_retained() -> None:
    plan = mo.SamplingPlan(base_rate=0.2, stratum_rates={"rare": 0.5}, always=("failed",), seed=3)
    sample = mo.draw_sample(_events(), plan, eligible=lambda e: not e["private"])
    assert sample["n_events"] == 400 and sample["n_ineligible"] == 8 and sample["n_eligible"] == 392
    assert not any(e["private"] for e in sample["sampled"])
    assert all(e["design_weight"] == pytest.approx(1 / e["inclusion_probability"]) for e in sample["sampled"])
    failed = [e for e in sample["sampled"] if e["failed"]]
    assert len(failed) == 40 and {e["inclusion_probability"] for e in failed} == {1.0}       # event-triggered
    assert {e["inclusion_probability"] for e in sample["sampled"] if not e["failed"]} == {0.2}
    loss = sample["sampling_loss_by_stratum"]
    assert loss["rare"]["eligible"] == 20 and loss["common"]["eligible"] == 372
    assert mo.draw_sample(_events(), plan, eligible=lambda e: not e["private"]) == sample   # seeded


def test_the_design_weighted_rate_corrects_the_oversampling_of_failures() -> None:
    plan = mo.SamplingPlan(base_rate=0.2, always=("failed",), seed=3)
    sample = mo.draw_sample(_events(4000), plan)
    estimate = mo.design_weighted_rate(sample["sampled"], "failed")
    assert estimate["unweighted_rate"] > 0.3                    # the naive rate of the sample overstates failure
    assert estimate["weighted_rate"] == pytest.approx(0.10, abs=0.02)   # the population rate is 0.10
    assert estimate["estimated_population"] == pytest.approx(4000, rel=0.1)


def test_an_incident_sample_without_probabilities_is_kept_out_of_the_estimate() -> None:
    rows = [{"failed": True, "inclusion_probability": 1.0}, {"failed": False, "inclusion_probability": 0.5},
            {"failed": True}, {"failed": True, "inclusion_probability": None}]
    estimate = mo.design_weighted_rate(rows, "failed")
    assert estimate["n_sampled"] == 2 and estimate["n_without_probability_excluded"] == 2
    assert estimate["weighted_rate"] == pytest.approx(1 / 3)
    assert mo.design_weighted_rate([{"failed": True}], "failed")["weighted_rate"] is None


def test_risk_weighted_oversampling_never_lowers_a_probability() -> None:
    plan = mo.SamplingPlan(base_rate=0.05, stratum_rates={"rare": 0.5}, risk_rates={"severe": 0.9})
    assert plan.probability({"stratum": "common"}) == 0.05
    assert plan.probability({"stratum": "rare"}) == 0.5
    assert plan.probability({"stratum": "common", "risk": "severe"}) == 0.9
    assert plan.probability({"stratum": "rare", "risk": "low"}) == 0.5


# --------------------------------------------------------------------------- grading queue
def test_the_grading_queue_reconciles_expected_enqueued_completed_and_reviewed() -> None:
    queue = mo.GradingQueue()
    for i in range(5):
        queue.enqueue(f"e{i}", "day1" if i < 3 else "day2", at=float(i))
    queue.complete("e0", "supported", at=10.0)
    queue.complete("e1", "unsupported", at=31.0)
    queue.fail("e2", "grader timeout", at=12.0)
    queue.review("e0")
    report = queue.report(expected=6, now=100.0)
    assert (report["expected"], report["enqueued"], report["completed"], report["reviewed"]) == (6, 5, 2, 1)
    assert report["not_enqueued"] == 1 and report["backlog"] == 2 and report["reconciled"] is False
    assert report["grader_failures"] == {"grader timeout": 1}       # an evaluation failure, counted as such
    assert report["states"] == {"completed": 1, "enqueued": 2, "failed": 1, "reviewed": 1}
    assert report["queue_age_max"] == 97.0 and report["scoring_delay_p95"] == 30.0
    assert report["coverage"] == pytest.approx(2 / 6)


def test_a_late_grade_revises_its_own_cohort_and_ambiguous_jobs_are_rejected() -> None:
    queue = mo.GradingQueue()
    queue.enqueue("e0", "day1", at=0.0)
    queue.complete("e0", "supported", at=1.0)
    queue.complete("e0", "unsupported", at=500.0)                   # the grade arrives days later
    report = queue.report(expected=1, now=600.0)
    assert report["late_grade_revisions"] == 1 and report["reconciled"] is True
    assert report["by_cohort"] == {"day1": {"jobs": 1, "graded": 1, "verdict:unsupported": 1, "revised": 1}}
    with pytest.raises(ValueError, match="already enqueued"):
        queue.enqueue("e0", "day2", at=2.0)
    with pytest.raises(ValueError):
        queue.complete("e0", "supported", at=-1.0)                  # before it was enqueued
    fresh = mo.GradingQueue()
    fresh.enqueue("e1", "day1", at=0.0)
    with pytest.raises(ValueError):
        fresh.review("e1")                                          # nothing to review yet


# --------------------------------------------------------------------------- drift
def _window(n: int, mix: dict[str, int], success: float, latency: float = 100.0) -> dict:
    return {"n": n, "input": {"query_category": mix}, "quality": {"success": success}, "system": {"latency": latency}}


def test_input_quality_and_system_drift_are_reported_separately() -> None:
    baseline = _window(500, {"A": 400, "B": 100}, 0.80)
    same = mo.drift_report(baseline, _window(500, {"A": 398, "B": 102}, 0.79, 104.0))
    assert same["alerts"] == [] and same["sample_adequate"]
    moved_mix = mo.drift_report(baseline, _window(500, {"A": 100, "B": 400}, 0.80))
    assert [a.split(":")[0] for a in moved_mix["alerts"]] == ["input drift"]
    worse = mo.drift_report(baseline, _window(500, {"A": 400, "B": 100}, 0.55))
    assert [a.split(":")[0] for a in worse["alerts"]] == ["quality drift"]
    slower = mo.drift_report(baseline, _window(500, {"A": 400, "B": 100}, 0.80, 300.0))
    assert [a.split(":")[0] for a in slower["alerts"]] == ["system drift"]


def test_a_small_window_is_too_small_to_judge_not_free_of_drift() -> None:
    report = mo.drift_report(_window(500, {"A": 400, "B": 100}, 0.80), _window(10, {"A": 1, "B": 9}, 0.2))
    assert report["alerts"] == ["window too small to judge drift"] and report["sample_adequate"] is False
    assert mo.population_stability_index({"A": 1, "B": 1}, {"A": 5, "B": 5}) == pytest.approx(0.0)


def test_a_mix_shift_can_move_the_aggregate_while_every_slice_is_unchanged() -> None:
    baseline = {"easy": {"n": 90, "rate": 0.9}, "hard": {"n": 10, "rate": 0.5}}
    current = {"easy": {"n": 50, "rate": 0.9}, "hard": {"n": 50, "rate": 0.5}}
    report = mo.within_slice_deltas(baseline, current)
    assert report["aggregate_delta"] == pytest.approx(0.70 - 0.86) and report["mix_shift_only"] is True
    real = mo.within_slice_deltas(baseline, {"easy": {"n": 90, "rate": 0.8}, "hard": {"n": 10, "rate": 0.5}})
    assert real["mix_shift_only"] is False and real["largest_within_slice_delta"] == pytest.approx(0.1)


def test_the_daily_review_lists_tracked_measures_that_have_no_value() -> None:
    review = mo.daily_review("day 2", "day 1", eligible=200, evaluated=150, versions={"model": "m1"},
                             measures={"ndcg@10": {"value": 0.61, "n_queries": 150},
                                       "false_refusal": {"value": None}},
                             previous={"ndcg@10": 0.58, "false_refusal": 0.1})
    assert review["coverage"] == pytest.approx(0.75)
    assert review["measures"]["ndcg@10"]["day_over_day"] == pytest.approx(0.03)
    assert review["measures"]["false_refusal"]["day_over_day"] is None
    assert set(review["untracked_measures"]) == set(mo.TRACKED_MEASURES) - {"ndcg@10", "false_refusal"}


def test_the_wilson_interval() -> None:
    assert mo.wilson_interval(0, 0) is None
    low, high = mo.wilson_interval(0, 27)
    assert low == 0.0 and high == pytest.approx(0.1246, abs=1e-3)       # 3.84 / (27 + 3.84)
    low, high = mo.wilson_interval(50, 100)
    assert (low, high) == (pytest.approx(0.4038, abs=1e-3), pytest.approx(0.5962, abs=1e-3))


def test_similar_failures_are_clustered() -> None:
    failures = [{"stage": "final_bundle", "error_class": "fact_lost", "trace_id": f"t{i}"} for i in range(5)]
    failures.append({"stage": "generation", "error_class": "contradicted", "trace_id": "t9"})
    clusters = mo.cluster_failures(failures)
    assert clusters[0] == {"stage": "final_bundle", "error_class": "fact_lost", "count": 5,
                           "example_traces": ["t0", "t1", "t2"]}
    assert clusters[1]["count"] == 1


# --------------------------------------------------------------------------- experiment plan
def _plan(**change: object) -> mo.ExperimentPlan:
    fields: dict = {"name": "ab", "allocation": {"control": 0.5, "candidate": 0.5},
                        "primary_endpoint": "verified comparison completion", "minimum_useful_effect": 0.05,
                        "planned_sample": 200, "duration": "4 weeks", "stopping_rules": ("any scope violation",),
                        "guardrails": ("scope_violations",), "randomization_unit": "research team",
                        "approved_for_research_study": True, "task_source": "synthetic"}
    fields.update(change)
    return mo.ExperimentPlan(**fields)


def test_a_complete_approved_plan_has_no_problem_and_assignment_is_stable() -> None:
    plan = _plan()
    assert plan.problems() == []
    assert [plan.assign(f"team{i}") for i in range(50)] == [plan.assign(f"team{i}") for i in range(50)]
    assert {plan.assign(f"team{i}") for i in range(50)} == {"control", "candidate"}


@pytest.mark.parametrize(("change", "needle"), [
    ({"minimum_useful_effect": None}, "'minimum_useful_effect' is not declared"),
    ({"planned_sample": None}, "'planned_sample' is not declared"),
    ({"stopping_rules": ()}, "'stopping_rules' is not declared"),
    ({"guardrails": ()}, "'guardrails' is not declared"),
    ({"allocation": {"control": 0.5, "candidate": 0.6}}, "do not sum to 1"),
    ({"approved_for_research_study": False}, "not approved"),
    ({"task_source": "live patient care"}, "patient care stays outside"),
])
def test_an_incomplete_or_unapproved_plan_may_not_be_interpreted(change: dict, needle: str) -> None:
    plan = _plan(**change)
    assert any(needle in p for p in plan.problems())
    units = [{"unit": f"team{i}", "completed": True} for i in range(200)]
    assert mo.analyze_by_assigned_group(plan, units)["interpretable"] is False


def test_allocation_balance_and_analysis_by_assigned_group() -> None:
    plan = _plan()
    units = [{"unit": f"team{i}", "completed": i % 2 == 0} for i in range(200)]
    for row in units[:10]:
        assigned = plan.assign(row["unit"])
        row["exposed_arm"] = "candidate" if assigned == "control" else "control"     # crossovers
    analysis = mo.analyze_by_assigned_group(plan, units)
    assert analysis["interpretable"] is True and analysis["sample_reached"] is True
    assert sum(arm["n"] for arm in analysis["arms"].values()) == 200
    assert sum(arm["crossovers"] for arm in analysis["arms"].values()) == 10         # counted, still as assigned
    assert mo.allocation_balance(plan, {"control": 100, "candidate": 100})["balanced"] is True
    skewed = mo.allocation_balance(plan, {"control": 130, "candidate": 70})
    assert skewed["balanced"] is False and skewed["chi_square"] == pytest.approx(18.0)
    assert mo.allocation_balance(plan, {"control": 100, "candidate": 100, "ghost": 3})["balanced"] is False
    too_few = mo.analyze_by_assigned_group(plan, units[:50])
    assert too_few["interpretable"] is False and too_few["sample_reached"] is False


# --------------------------------------------------------------------------- release, root cause
def test_a_missing_measure_is_insufficient_evidence_and_a_critical_failure_blocks() -> None:
    passed = dict.fromkeys((c[0] for c in mo.RELEASE_CHECKS), True)
    assert mo.release_checklist(passed)["verdict"] == "ready_for_staged_exposure"
    missing = mo.release_checklist({**passed, "rollback_readiness": None})
    assert missing["verdict"] == "insufficient_evidence" and missing["not_measured"] == ["rollback_readiness"]
    absent = mo.release_checklist({k: v for k, v in passed.items() if k != "privacy"})
    assert absent["verdict"] == "insufficient_evidence" and absent["not_measured"] == ["privacy"]
    failed = mo.release_checklist({**passed, "performance_budgets": False})
    assert failed["verdict"] == "insufficient_evidence" and failed["failed"] == ["performance_budgets"]
    blocked = mo.release_checklist({**passed, "critical_failures": False})
    assert blocked["verdict"] == "blocked"
    text = mo.render_checklist(blocked)
    assert "Release verdict: **blocked**" in text and "Withdraw the candidate" in text
    assert "Verify current permissions before resuming research access" in text


def test_the_root_cause_record_inspects_every_boundary_and_needs_a_trace() -> None:
    record = mo.rca_template("required fact missing", "trace123", "final_bundle")
    for boundary in ("input and prompt", "source and index", "retrieval", "ranking", "context", "generation",
                     "tool state", "post-processing", "evaluator"):
        assert f"| {boundary} |" in record
    assert "trace123" in record and "final_bundle" in record
    assert "neighbouring slices" in record and "untouched examples" in record
    assert "independently confirmed" in record and "Next review date" in record
    assert "NOT LINKED" in mo.rca_template("symptom", None)


def _git(root, *args: str) -> None:
    import subprocess

    subprocess.run(["git", "-C", str(root), "-c", "user.email=test@example.invalid", "-c", "user.name=test",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def test_a_commit_hash_beside_changed_code_is_not_called_clean(tmp_path) -> None:
    import shutil

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    (repo / "backend" / "app").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "docs").mkdir()
    (repo / "backend" / "app" / "module.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "configs" / "c.yaml").write_text("a: 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial")
    assert tr.working_tree_state(repo) == "clean"
    (repo / "docs" / "note.md").write_text("outside the code paths\n", encoding="utf-8")
    assert tr.working_tree_state(repo) == "clean"                         # documents do not produce numbers
    (repo / "backend" / "app" / "module.py").write_text("x = 2\n", encoding="utf-8")
    assert tr.working_tree_state(repo).startswith("modified: 1 path(s)")
    (repo / "configs" / "new.yaml").write_text("b: 2\n", encoding="utf-8")   # an untracked configuration file counts
    assert tr.working_tree_state(repo).startswith("modified: 2 path(s)")
    assert tr.working_tree_state(tmp_path / "not_a_repository").startswith("unknown")
    assert tr.working_tree_state(tmp_path).startswith("unknown")          # a directory without a repository
