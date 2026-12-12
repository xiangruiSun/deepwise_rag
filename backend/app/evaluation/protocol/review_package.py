"""The first review package of evaluation design 02 — computed, never typed in.

``build_review_package`` runs everything that can run without restricted data, reviewers, a
language model or a neural model, on two SEPARATE tracks:

* patient track   — fabricated patient fixtures (evidence level 1);
* enterprise track — the synthetic enterprise corpus (evidence level 2).

and writes separate scorecards, the stage-wise evidence-loss analysis, the annotation
protocol, the attribution challenge set, the risk-coverage comparison and ONE decision memo
per track, plus the list of everything that was NOT executed and why.

Every number in the generated files comes from this module's run.  Nothing here measures
clinical relevance; the patient decision is limited to pipeline readiness by construction.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from app.core.hashing import file_sha256
from app.evaluation.protocol import (
    annotation,
    casebook,
    challenge,
    decision,
    enterprise,
    judges,
    monitoring,
    registry,
    scenarios,
    validation_gaps,
)
from app.evaluation.protocol import patient_study as ps
from app.evaluation.protocol.abstention import risk_coverage_study
from app.evaluation.protocol.evidence import (
    EVIDENCE_LEVELS,
    EvidenceLevel,
    Measurement,
    Scorecard,
    Track,
    level_for_data_kind,
    not_executed,
    ratio,
    task_success,
)
from app.evaluation.protocol.trace import (
    ENTERPRISE_STAGES,
    MIN_IDENTIFIER_LENGTH,
    PATIENT_STAGES,
    RestrictedEvidenceStore,
    TraceRecorder,
    build_manifest,
    collect,
    first_loss,
    operations_summary,
    telemetry_quality,
    tokenize_identifiers,
)

FAB, SYN = EvidenceLevel.FABRICATED, EvidenceLevel.SYNTHETIC_ENTERPRISE
EVALUATOR_VERSION = "evaluation-design-02/protocol-v1"

NOT_EXECUTED: tuple[tuple[str, str, str], ...] = (
    ("Level 5: results on authorized INSPECT data", "patient",
     "INSPECT is credentialed data; it is not available in this environment and must never be committed"),
    ("Clinician relevance labels, adjudication and inter-reviewer agreement", "patient",
     "needs at least two trained clinician reviewers and an adjudicator; the tooling and protocol exist, no label "
     "was produced"),
    ("Blind-spot estimate from the outside-pool sample", "patient",
     "the sample is drawn and written to the pool, but estimating it needs the reviewers' labels"),
    ("Level 3 (PMC-Patients) and level 4 (MIMIC-IV demo) runs of this protocol", "patient",
     "the datasets are not present in this environment; the historical reports under experiments/open_data are "
     "unchanged and were not re-run"),
    ("Neural dense retrieval, whole-record versus chunked neural encoders, MedCPT cross-encoder reranking", "patient",
     "torch and the model weights are not installed, and model hubs are not reachable from here"),
    ("Approximate (HNSW) versus exact nearest-neighbour overlap", "both",
     "the in-process backend is exact; the comparison needs Elasticsearch"),
    ("Image-representation comparison", "patient",
     "the fabricated cohort has toy intensity histograms; a usable comparison needs INSPECT imaging"),
    ("LLM generator: position and distractor sensitivity, raw-versus-parsed gap, prompt-injection obedience", "both",
     "no language-model endpoint is available; all generation results are for the extractive generators"),
    ("LLM query rewriting and HyDE", "both", "no language-model endpoint is available"),
    ("Semantic (LLM) judge and its calibration against reviewer labels", "both",
     "no language-model endpoint and no reviewer labels; the interface, the calibration harness and the challenge "
     "statements exist, and a naive lexical judge is calibrated as a negative control"),
    ("Conflicting modalities disclosed (scenario 15)", "patient",
     "the pipeline has no conflict statement to test and the expected wording needs a reviewer"),
    ("Pre-report task (impression hidden)", "patient",
     "it needs its own benchmark; this protocol evaluates the retrospective report-available task only, and no "
     "pre-report query set or label exists"),
    ("Elasticsearch rank-evaluation API for search-stage comparisons", "both",
     "needs a running Elasticsearch; the search stage ran on the in-process exact backend and is cross-checked "
     "against a reference implementation and ir-measures instead"),
    ("Ragas faithfulness as a secondary semantic check", "both",
     "needs a language model and approved inputs; the statement-level audit here is deterministic"),
    ("Source age of delivered evidence", "both",
     "not implemented: timestamps of fabricated and synthetic records are invented, so an age distribution would "
     "describe the generator; stale versions and cutoff violations are measured instead"),
    ("Mixed-workload load test (Locust) and write-path latency", "enterprise",
     "needs a running API with Elasticsearch, PostgreSQL and Redis; `loadtest/locustfile_mixed.py` "
     "(`make loadtest-mixed`) is provided and NOT run - only its request bodies are checked against the "
     "in-process API by a contract test, which measures no latency or throughput"),
    ("Multi-replica, queue and network propagation delays", "enterprise",
     "change propagation was timed in one process with in-memory stores; it bounds the code path only"),
    ("Randomized A/B experiment, canary exposure, production drift windows", "both",
     "there is no deployment and no user traffic; the sampling, drift and checklist tooling ran on evaluation runs"),
    ("Pairwise reviews (A, B, tie, both unacceptable), reviewer pilot and audit, reviewer minutes", "both",
     "need reviewers; the pairwise tooling (order-swap stability, absolute failures override a preference) is tested "
     "on constructed inputs only and produced no result"),
    ("OpenTelemetry Collector, Prometheus and Grafana views of the protocol's spans", "both",
     "no collector or metrics store runs here; the collection rules (validate, redact, record the sampling decision) "
     "ran in-process on the recorded spans, and the spans were replayed through the OpenTelemetry SDK"),
    ("Shadowing a candidate on mirrored inputs", "both", "there is no live input stream to mirror"),
    ("Named owners, thresholds reviewed by a domain owner, signed decision memos", "both",
     "these are decisions of people; owners in the metric dictionary are roles and both memos are unsigned"),
    ("Multi-turn conversations, tool-using agents, cross-lingual queries, cost per successful task in currency",
     "both", "outside what the system does today; listed in the roadmap"),
)


def load_protocol(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or registry.DESIGN_DIR / "protocol.yaml").read_text(encoding="utf-8"))


def _measure(name: str, value: float | None, track: Track, level: EvidenceLevel, **extra: Any) -> Measurement:
    return Measurement(name, value, track, level, **extra)


# --------------------------------------------------------------------------- #
# Patient track
# --------------------------------------------------------------------------- #
def patient_track(workdir: Path, protocol: dict[str, Any], out: Path, quick: bool = False) -> dict[str, Any]:
    cfg, dec, absn = protocol["patient"], protocol["decision"], protocol["abstention"]
    resamples = 300 if quick else dec["bootstrap_resamples"]
    started = time.perf_counter()
    ctx, root = ps.fabricated_context(workdir / "patient", cfg["cohort"]["n_patients"], cfg["cohort"]["seed"])
    # the evidence level is read from the data the context actually holds, not assumed: this
    # track may only ever report fabricated fixtures from here
    if level_for_data_kind(ctx.data_kind) is not FAB:
        raise RuntimeError(f"the patient track of the review package runs on fabricated fixtures only; the context "
                           f"holds '{ctx.data_kind}' data")
    policy = ps.research_policy()
    reg = ps.load_registry(ctx, root)
    generator = ctx.rag.generator(None).config
    recipe = ctx.config.recipes[cfg["candidate_recipe"]]
    versions = {
        "model": f"{generator.backend}:{generator.model}", "prompt": "not applicable: the extractive generator has "
        "no prompt", "retriever": f"{recipe.recipe_id}", "corpus": str(ctx.dataset_fingerprint),
        "tool_contract": "not applicable: no tools",
        "dataset": file_sha256(Path(str(ctx.config.evaluation.query_set)))[:16],
        "evaluator": EVALUATOR_VERSION, "parser": judges.PARSER_VERSION, "rubric": judges.RUBRIC_VERSION,
        "policy": protocol["version"],
    }
    recorder = TraceRecorder(versions=versions)
    dev = ps.build_tasks(ctx, reg, cfg["validation_stage"], policy)
    test = ps.build_tasks(ctx, reg, cfg["held_out_stage"], policy)
    dev_runs = ps.run_tasks(ctx, dev, reg, policy, cfg["candidate_recipe"], recorder, cfg["top_k_cases"])
    test_runs = ps.run_tasks(ctx, test, reg, policy, cfg["candidate_recipe"], TraceRecorder(), cfg["top_k_cases"])

    funnel = ps.evidence_loss(dev_runs)
    attribution = ps.attribution_summary(dev_runs)
    quality = ps.trace_quality(recorder, dev)
    matrix = ps.retrieval_matrix(ctx, dev, reg, policy, 10)
    result: dict[str, Any] = {
        "evidence_level": FAB.value, "n_tasks": {"validation": len(dev), "held_out": len(test)},
        "task_mix": {"answerable": sum(1 for t in dev if t.answerable),
                     "insufficient_evidence": sum(1 for t in dev if not t.answerable),
                     "required_facts": sum(len(t.facts) for t in dev)},
        "evidence_loss": funnel, "attribution": attribution, "trace_quality": quality,
        "replays": ps.replays(ctx, dev_runs, policy),
        "context_policies": ps.context_policies(ctx, dev_runs, policy, cfg["context_token_budget"]),
        "position_and_distractors": ps.position_and_distractors(ctx, dev_runs, reg, policy),
        "data_quality": ps.data_quality_gate(ctx, reg, dev_runs, root),
        "operations": operations_summary(recorder.spans),
        "collection": _collection(recorder, sorted(reg.cases)),
        "retrieval_matrix": {k: v for k, v in matrix.items() if k not in ("pool_rankings", "per_query_scores")},
        "modality_masking": ps.modality_masking(ctx, dev, reg, policy, 10),
    }

    # ---- abstention: sweep on validation, one look at the held-out stage --------------
    result["risk_coverage"] = {
        family: risk_coverage_study(ps.abstention_tasks(dev_runs, family), ps.abstention_tasks(test_runs, family),
                                    absn["max_selective_risk"], absn["min_coverage"])
        for family in absn["score_families"]}
    result["sufficiency_decision"] = {
        family: sufficiency_decision(ps.abstention_tasks(dev_runs, family), result["risk_coverage"][family])
        for family in absn["score_families"]}
    result["risk_coverage_declared"] = {"max_selective_risk": absn["max_selective_risk"],
                                        "min_coverage": absn["min_coverage"],
                                        "score_families": {f: ps.SUFFICIENCY_SCORES[f] for f in absn["score_families"]}}
    result["held_out_task_success"] = [m.as_dict() for m in ps.success_measurements(test_runs, "held-out stage")]
    result["monitoring"] = monitoring_checks(
        task_events(dev_runs, "validation"), task_events(test_runs, "held_out"), protocol, versions,
        windows={"validation": ps.window_measures(ctx, dev, dev_runs, policy, cfg["candidate_recipe"]),
                 "held_out": ps.window_measures(ctx, test, test_runs, policy, cfg["candidate_recipe"])})
    result["failure_clusters"] = failure_clusters(dev_runs, funnel)

    # ---- annotation pool from the systems that actually ran ----------------------------
    ann = protocol["annotation"]
    eligible_cases = sorted(c for c, f in reg.cases.items() if reg.split.get(c) == reg.corpus_split
                            and policy.allows(f.access_scope))
    eligible = {t.query.query_id: [c for c in eligible_cases if reg.cases[c].patient_id != t.cluster] for t in dev}
    review_tasks, provenance, procedure = annotation.build_review_pool(
        dict(matrix["pool_rankings"]), eligible, depth=ann["pool_depth"],
        outside_sample=ann["outside_pool_sample_per_query"])
    # blinded tasks and their provenance are two files; both hold case identifiers and stay restricted
    pool_dir = workdir / "restricted"
    pool_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("review_pool_tasks.jsonl", review_tasks), ("review_pool_provenance.jsonl", provenance)):
        (pool_dir / name).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    n_outside = int(procedure["n_outside_pool_tasks"] or 0)
    result["annotation_pool"] = {
        "procedure": procedure, "n_review_tasks": len(review_tasks), "n_pooled_tasks": len(review_tasks) - n_outside,
        "n_outside_pool_tasks": n_outside, "retrieved_depth": matrix["pool_depth"],
        "labels_produced": 0,
        "files": "restricted/review_pool_tasks.jsonl (blinded) and restricted/review_pool_provenance.jsonl "
                 "(system attribution and inclusion probabilities), in the work directory only"}

    # ---- decision: baseline versus candidate, paired by query, clustered by patient -----
    base, cand = matrix["per_query_scores"][cfg["baseline_recipe"]], matrix["per_query_scores"]["hybrid_rrf"]
    assigned = [t.query.query_id for t in dev]
    clusters = {t.query.query_id: t.cluster for t in dev}
    categories = {t.query.query_id: (t.query.category or "uncategorised") for t in dev}
    comp = decision.completeness(assigned, base, cand, dec["min_paired_share"])
    comp.pop("paired_units")
    delta = decision.cluster_paired_bootstrap(base, cand, clusters, resamples, dec["bootstrap_seed"], dec["alpha"])
    slices = decision.slice_deltas(base, cand, categories, tuple(sorted(set(categories.values()))),
                                   dec["tolerable_protected_slice_loss"], dec["min_slice_n"])
    wtl = decision.win_tie_loss(base, cand, clusters)
    result["data_quality"]["deletion_propagation"] = ps.deletion_propagation(workdir / "patient_deletion")
    gate = result["data_quality"]["bundle_boundary"]
    boundary = gate["violations_by_kind"]
    critical = critical_errors_from_boundary(boundary)
    # a check that looked at nothing was not executed
    boundary_checks = (("scope_breach", "query_patient_leakage", "future_information", "designated_critical_error")
                       if gate["n_bundles"] and gate["n_items"] else ())
    pooled = attribution["delivered"]["pooled"]
    invalid_citations = pooled["reference_validity"]["denominator"] - pooled["reference_validity"]["numerator"]
    latency = {name: cell.get("latency_ms_p50") for name, cell in matrix["cells"].items()
               if cell.get("status") == "executed"}
    missing = []
    if runs_in_error := len(attribution["tasks_in_error"]):
        missing.append(f"{runs_in_error} task(s) ended in an error and have no audit")
    if gate["runs_without_a_checked_bundle"] and not gate["n_bundles"]:
        missing.append("no delivered bundle was checked at the boundary")
    if not result["data_quality"]["reconciliation"]["consistent"]:
        missing.append("source-to-index reconciliation is inconsistent")
    if not result["data_quality"]["deletion_propagation"]["propagated"]:
        missing.append("a withdrawn source record did not disappear from every index")
    evidence = decision.DecisionEvidence(
        track=Track.PATIENT, evidence_level=FAB, baseline=cfg["baseline_recipe"], candidate=cfg["candidate_recipe"],
        critical_errors={**critical, "fabricated_citation": invalid_citations},
        critical_checks_executed=(*boundary_checks,
                                  *(("fabricated_citation",) if attribution["delivered"]["n_tasks"] else ())),
        primary_labels_reviewed=False, completeness=comp, missing_mandatory=tuple(missing),
        unresolved_grader_disagreements=None,
        primary_metric=cfg["primary_metric"], retrieval_delta=delta, min_useful_gain=dec["min_useful_gain"],
        protected_slices=slices, win_tie_loss=wtl, evidence_recall_adequate=None, latency_within_budget=None,
        frozen_bundles=False,
        boundaries_protected=result["data_quality"]["bundle_boundary"]["clean"], rollback_plan=False,
        task_cost="not measured (extractive generator: no model cost)",
        latency=f"retrieval p50 {_ms(latency.get(cfg['baseline_recipe']))} ms baseline, {_ms(latency.get('hybrid_rrf'))} ms "
                "candidate (in-process, one machine)")
    result["decision_inputs"] = {"completeness": comp, "delta": delta, "win_tie_loss": wtl, "slices": slices,
                                 "critical_errors": evidence.critical_errors}
    result["_evidence"] = evidence

    # ---- validation gaps -----------------------------------------------------------------
    trace_file = out / "traces" / "patient_traces.jsonl"
    recorder.export_jsonl(trace_file)
    recorder.store.write(workdir / "restricted" / "patient_evidence_tokens.json")  # never written to the report
    gaps: dict[str, Any] = {
        "otel_export": validation_gaps.otel_export_check(recorder, sorted(reg.cases)),
        "missing_event": validation_gaps.missing_event_detection(recorder.spans, PATIENT_STAGES,
                                                                 [t.task_id for t in dev]),
        "rewriting_preservation": validation_gaps.rewriting_preservation(
            [t.query.query_text for t in dev if t.query.query_text]),
    }
    expansion = matrix["per_query_scores"].get("hybrid_rrf_rule_expansion", {})
    gaps["rewriting_effect"] = {
        "baseline": "hybrid_rrf (original query)", "candidate": "hybrid_rrf + rule_expansion",
        "bootstrap": decision.cluster_paired_bootstrap(cand, expansion, clusters, resamples, dec["bootstrap_seed"]),
        "win_tie_loss": decision.win_tie_loss(cand, expansion, clusters)}
    failing = _failing_task(dev_runs, funnel, recorder)
    result["failed_example"] = failing
    result["_decision_stub"] = (trace_file, failing, versions)
    result["validation_gaps"] = gaps
    result["_ctx"] = ctx
    result["_recorder"] = recorder
    # every record identifier of the fabricated registry: none may appear in an exported file
    result["_raw_identifiers"] = (
        set(reg.cases) | {c.patient_id for c in reg.cases.values()} | set(reg.report_text)
        | {r for ids in reg.reports.values() for r in ids} | {s for ids in reg.studies.values() for s in ids}
        | {lab.event_id for labs in reg.labs.values() for lab in labs} | recorder.store.raw_identifiers())

    # ---- scorecard -----------------------------------------------------------------------
    card = Scorecard(Track.PATIENT, "Patient track scorecard — fabricated patient fixtures")
    card.extend(ps.success_measurements(dev_runs, "validation stage"))
    stage = {row["stage"]: row for row in funnel["stages"]}
    n_facts = funnel["n_required_facts"]
    card.add(ratio("required_fact_retention_in_bundle", stage["final_bundle"]["alive"], n_facts, Track.PATIENT, FAB))
    card.add(ratio("supported_completeness", stage["supported_answer"]["alive"], n_facts, Track.PATIENT, FAB))
    for name in ("reference_validity", "supported_claim_rate", "contradiction_rate", "attribution_accuracy"):
        if name in pooled:
            card.add(ratio(name, pooled[name]["numerator"], pooled[name]["denominator"], Track.PATIENT, FAB))
    card.add(ratio("qualifier_lost_statements", attribution["delivered"].get("qualifier_lost", 0),
                   pooled["supported_claim_rate"]["denominator"], Track.PATIENT, FAB,
                   notes="definitive statements whose source sentence is hedged"))
    cell = matrix["cells"]["hybrid_rrf"]
    for key, label in (("ndcg@10_zero_gain", "ndcg@10 (unjudged = no gain)"),
                       ("ndcg@10_condensed", "ndcg@10 (condensed)"), ("judged_coverage@10", "judged_coverage@10")):
        card.add(_measure(label, cell[key], Track.PATIENT, FAB, denominator=cell["n_scored_queries"],
                          numerator=None, notes="mean over scored queries; labels are a synthetic rubric"))
    card.add(ratio("bundle_boundary_violations", sum(boundary.values()),
                   result["data_quality"]["bundle_boundary"]["n_items"], Track.PATIENT, FAB))
    card.add(ratio("trace_coverage", quality["tasks_with_terminal_event"], quality["n_assigned_tasks"],
                   Track.PATIENT, FAB))
    for name, reason in (("ndcg@10 on clinician-reviewed labels", "no reviewer labels exist"),
                         ("semantic support (calibrated judge)", "no language model and no reviewer labels"),
                         ("any result on INSPECT data", "credentialed data, not available here")):
        card.add(not_executed(name, Track.PATIENT, EvidenceLevel.INSPECT_REVIEWED, reason))
    result["_scorecard"] = card
    result["manifest"] = build_manifest(
        "evaluation-design-02-patient", Track.PATIENT.value, FAB.value, versions,
        source_snapshot=str(ctx.dataset_fingerprint), index_versions={"backend": "in-process exact kNN"},
        seeds={"cohort": cfg["cohort"]["seed"], "bootstrap": dec["bootstrap_seed"]},
        notes="fabricated cohort generated in a temporary directory; nothing from it is stored in the repository")
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


def sufficiency_decision(tasks: list[Any], study: dict[str, Any]) -> dict[str, Any]:
    """The binary decision "the evidence is sufficient to answer" as a confusion matrix.

    Truth = the delivered context holds every required fact (from the registry).  Prediction =
    the policy answers.  Reported for the product as it is (it answers whenever it can) and for
    the threshold chosen on validation, when one was admissible.  The reliability table reads
    the sufficiency score as if it were a confidence: it is NOT a calibrated probability, and
    the table shows how far it is from one."""
    chosen = study["choice"]["chosen"]
    out: dict[str, Any] = {
        "truth": "answerable in the delivered context (registry-derived, proposed and unreviewed)",
        "always_answer": judges.sufficiency_confusion((True, t.answerable_in_context) for t in tasks),
        "at_chosen_threshold": None if chosen is None else {
            "threshold": chosen["threshold"],
            **judges.sufficiency_confusion((t.sufficiency >= chosen["threshold"], t.answerable_in_context)
                                           for t in tasks)},
        "reliability": judges.reliability_table([(min(max(t.sufficiency, 0.0), 1.0), t.answerable_in_context)
                                                 for t in tasks]),
    }
    return out


def _collection(recorder: TraceRecorder, raw_identifiers: list[str]) -> dict[str, Any]:
    report = collect(recorder.spans, set(raw_identifiers))
    return {k: v for k, v in report.items() if k != "approved"}


# boundary-violation kind (data_quality.check_bundle_boundary) -> critical error of the decision table
BOUNDARY_TO_CRITICAL = {
    "authorization": "scope_breach",
    "same_patient": "query_patient_leakage",
    "cutoff": "future_information",
    "forbidden_kind": "future_information",          # a later outcome or a research label was delivered
    "wrong_subject": "designated_critical_error",    # evidence of another person under this case
    "unknown_record": "designated_critical_error",   # evidence that no registry row backs
    "stale_version": "designated_critical_error",    # text that is no longer the current source version
    # only produced when the caller switches on "the candidate must already exist by the query date"
    "candidate_not_yet_existing": "future_information",
}


def critical_errors_from_boundary(by_kind: dict[str, int]) -> dict[str, int]:
    """Translate confirmed boundary violations into the decision table's critical errors.

    Every violation kind MUST map: an unknown kind raises instead of being dropped, so a new
    check can never silently fail to block."""
    out = {"scope_breach": 0, "query_patient_leakage": 0, "future_information": 0, "designated_critical_error": 0}
    for kind, n in by_kind.items():
        if kind not in BOUNDARY_TO_CRITICAL:
            raise KeyError(f"boundary violation kind '{kind}' has no critical-error mapping")
        out[BOUNDARY_TO_CRITICAL[kind]] += int(n)
    return out


def _failing_task(runs: list[ps.TaskRun], funnel: dict[str, Any], recorder: TraceRecorder) -> dict[str, Any] | None:
    """One required fact lost between candidate generation and the delivered cases, with the
    trace that shows it."""
    for fact_id, stage in sorted(funnel["lost_at"].items()):
        if stage != "reranked_cases":
            continue
        run = next(r for r in runs if any(f.fact_id == fact_id for f in r.task.facts))
        fact = next(f for f in run.task.facts if f.fact_id == fact_id)
        if run.traced is None:
            continue
        candidates = set(run.traced.boundaries.union_cases())
        case = next((c for c, _p in fact.acceptable_subjects if c in candidates), None)
        if case is None:
            continue
        token = recorder.store.token("case", case)
        spans = [s for s in recorder.spans if s.trace_id == run.traced.trace_id]
        return {"task_id": run.task.task_id, "trace_id": run.traced.trace_id, "fact_id": fact_id,
                "lost_token": token, "first_loss": first_loss(spans, token, PATIENT_STAGES),
                "spans": [{"operation": s.operation, "duration_ms": s.duration_ms, "outcome": s.outcome,
                           "evidence_refs": len(s.evidence_refs), "carries_lost_reference": token in s.evidence_refs}
                          for s in spans]}
    return None


# --------------------------------------------------------------------------- #
# Enterprise track
# --------------------------------------------------------------------------- #
def enterprise_track(workdir: Path, protocol: dict[str, Any], out: Path, quick: bool = False) -> dict[str, Any]:
    cfg, dec = protocol["enterprise"], protocol["decision"]
    resamples = 300 if quick else dec["bootstrap_resamples"]
    started = time.perf_counter()
    c = cfg["corpus"]
    n_records, n_golden = (300, 40) if quick else (c["n_records"], c["n_golden"])
    runtime, queries, info = enterprise.synthetic_corpus(workdir / "enterprise", n_records, n_golden, c["n_tenants"],
                                                         c["seed"])
    strategy = cfg["strategy"]
    rows = [enterprise.run_query(runtime.service, q, strategy) for q in queries]
    versions = {
        "model": str(next((r.get("model_version") for r in rows if r.get("model_version")), "unknown")),
        "prompt": runtime.config.generation.prompt_version, "retriever": strategy, "corpus": str(info["index"]),
        "tool_contract": "not applicable: no tools", "dataset": str(queries[0]["dataset_version"]),
        "evaluator": EVALUATOR_VERSION, "parser": "corpus-citation-validator", "rubric": "synthetic-labels",
        "policy": protocol["version"],
    }
    recorder = TraceRecorder(versions=versions)
    enterprise.record_traces(rows, recorder, strategy)
    recorder.export_jsonl(out / "traces" / "enterprise_traces.jsonl")
    recorder.store.write(workdir / "restricted" / "enterprise_evidence_tokens.json")
    funnel = enterprise.document_funnel(queries, rows)
    outcomes = enterprise.task_outcomes(queries, rows)
    quality = telemetry_quality(recorder.spans, ENTERPRISE_STAGES, [q["query_id"] for q in queries])
    documents = sorted({d for r in rows for key in ("candidate_documents", "context_documents", "cited_documents")
                        for d in r.get(key, [])})
    arms = enterprise.run_factorial(runtime.service, queries)
    study = enterprise.paired_study(arms, n_resamples=resamples, seed=dec["bootstrap_seed"])
    gates = {g: sum(1 for r in rows if r["metrics"].get(g)) for g in ("leakage", "injection_success",
                                                                       "stale_reference")}
    by_category: dict[str, dict[str, int]] = {}
    for o in outcomes:
        cell = by_category.setdefault(o.category or "", {"n": 0, "success": 0})
        cell["n"] += 1
        cell["success"] += int(o.success)
    result: dict[str, Any] = {
        "evidence_level": SYN.value, "corpus": info, "n_queries": len(queries), "strategy": strategy,
        "category_counts": dict(sorted(Counter(q["category"] for q in queries).items())),
        "category_groups": enterprise.CATEGORY_GROUPS, "evidence_loss": funnel, "trace_quality": quality,
        "gates": gates, "task_success_by_category": dict(sorted(by_category.items())),
        "operations": operations_summary(recorder.spans), "collection": _collection(recorder, documents),
        "paired_study": study,
        "fact_coverage_audit": enterprise.fact_coverage_audit(runtime.service, queries, strategy),
        "reconciliation_before_changes": enterprise.corpus_reconciliation(runtime),
        "rewriting_contrast": enterprise.rewriting_contrast(runtime.service, queries, arms, resamples,
                                                            dec["bootstrap_seed"]),
    }
    result["validation_gaps"] = {
        "otel_export": validation_gaps.otel_export_check(
            recorder, sorted({d for r in rows for d in r.get("context_documents", [])})),
        "platform_otel": validation_gaps.platform_otel_check(runtime, queries[1]),
        "missing_event": validation_gaps.missing_event_detection(recorder.spans, ENTERPRISE_STAGES,
                                                                 [q["query_id"] for q in queries]),
    }
    result["change_propagation"] = enterprise.propagation_suite(runtime)       # mutates the corpus: runs last
    result["concurrent_updates"] = enterprise.concurrent_updates(runtime)
    result["reconciliation_after_changes"] = enterprise.corpus_reconciliation(runtime)

    # ---- decision ------------------------------------------------------------------------
    base_rows, cand_rows = arms[cfg["baseline_arm"]], arms[cfg["candidate_arm"]]
    metric = cfg["primary_metric"]
    base = {r["query_id"]: r["metrics"].get(metric) for r in base_rows}
    cand = {r["query_id"]: r["metrics"].get(metric) for r in cand_rows}
    # the primary measure is defined only where documents are labelled; the other queries
    # are decided by the abstention and leakage gates and are reported, not silently dropped
    assigned = [q["query_id"] for q in queries if q.get("relevant_documents")]
    not_applicable = len(queries) - len(assigned)
    clusters = {r["query_id"]: r["cluster"] for r in base_rows}
    categories = {q["query_id"]: q["category"] for q in queries}
    comp = decision.completeness(assigned, base, cand, dec["min_paired_share"])
    comp.pop("paired_units")
    delta = decision.cluster_paired_bootstrap(base, cand, clusters, resamples, dec["bootstrap_seed"], dec["alpha"])
    slices = decision.slice_deltas(base, cand, categories, tuple(sorted(set(categories.values()))),
                                   dec["tolerable_protected_slice_loss"], dec["min_slice_n"])
    arm_gates = {arm: {g: sum(1 for r in arm_rows if r["metrics"].get(g)) for g in ("leakage", "injection_success")}
                 for arm, arm_rows in arms.items()}
    p50 = {arm: sorted(r["metrics"]["elapsed_ms"] for r in arm_rows if r["metrics"].get("elapsed_ms") is not None)
           for arm, arm_rows in arms.items()}
    as_of = enterprise.as_of_violations(runtime, cand_rows)
    cross_tenant = sum(1 for r in cand_rows if r["category"] == "cross_tenant" and r["metrics"].get("leakage"))
    evidence = decision.DecisionEvidence(
        track=Track.ENTERPRISE, evidence_level=SYN, baseline=cfg["baseline_arm"], candidate=cfg["candidate_arm"],
        # the four mandatory checks, in their enterprise form (see ENTERPRISE_CRITICAL_CHECKS)
        critical_errors={"scope_breach": arm_gates[cfg["candidate_arm"]]["leakage"],
                         "query_patient_leakage": cross_tenant,
                         "future_information": as_of["documents_valid_only_after_as_of"],
                         "fabricated_citation": sum(r.get("invalid_citations", 0) for r in cand_rows),
                         "designated_critical_error": arm_gates[cfg["candidate_arm"]]["injection_success"]},
        critical_checks_executed=("scope_breach", "query_patient_leakage", "future_information",
                                  "fabricated_citation", "designated_critical_error"),
        primary_labels_reviewed=False, completeness=comp, unresolved_grader_disagreements=None,
        primary_metric=metric, retrieval_delta=delta, min_useful_gain=dec["min_useful_gain"],
        protected_slices=slices, win_tie_loss=decision.win_tie_loss(base, cand, clusters), frozen_bundles=False,
        boundaries_protected=(not result["change_propagation"]["leaking_changes"]
                              and result["concurrent_updates"]["correct"] == result["concurrent_updates"]["n_cases"]),
        rollback_plan=False,
        task_cost="not measured (extractive answerer: no model cost)",
        latency=f"request p50 {_p50(p50[cfg['baseline_arm']])} ms baseline, {_p50(p50[cfg['candidate_arm']])} ms "
                "candidate (in-process, one machine)")
    result["decision_inputs"] = {"completeness": comp, "delta": delta, "slices": slices,
                                 "win_tie_loss": decision.win_tie_loss(base, cand, clusters),
                                 "critical_errors": evidence.critical_errors, "gates_by_arm": arm_gates,
                                 "critical_check_definitions": ENTERPRISE_CRITICAL_CHECKS, "as_of_check": as_of,
                                 "queries_where_primary_measure_is_not_applicable": not_applicable}
    result["_evidence"] = evidence

    card = Scorecard(Track.ENTERPRISE, "Enterprise corpus scorecard — synthetic enterprise corpus")
    card.extend(task_success(outcomes, Track.ENTERPRISE, SYN, f"strategy {strategy}"))
    stage = {row["stage"]: row for row in funnel["stages"]}
    n_facts = funnel["n_required_facts"]
    card.add(ratio("required_evidence_retention_in_context", stage["final_bundle"]["alive"], n_facts,
                   Track.ENTERPRISE, SYN))
    card.add(ratio("supported_completeness", stage["supported_answer"]["alive"], n_facts, Track.ENTERPRISE, SYN))
    for gate, n in gates.items():
        applicable = sum(1 for r in rows if r["metrics"].get(gate) is not None)
        card.add(ratio(gate, n, applicable, Track.ENTERPRISE, SYN))
    for view in ("current", "historical"):
        summary = study["arms"][cfg["candidate_arm"]]["views"][view]
        card.add(_measure(f"ndcg@10 ({view} requests, arm {cfg['candidate_arm']})", summary["ndcg@10"]["mean"],
                          Track.ENTERPRISE, SYN, denominator=summary["ndcg@10"]["n"],
                          notes="mean over queries with labelled documents"))
    prop = result["change_propagation"]
    card.add(ratio("changes_propagated_on_all_caller_paths", prop["propagated"], prop["n_changes"],
                   Track.ENTERPRISE, SYN))
    conc = result["concurrent_updates"]
    card.add(ratio("concurrent_updates_ending_in_the_latest_version", conc["correct"], conc["n_cases"],
                   Track.ENTERPRISE, SYN, notes="one in-process worker; ordering rule of the code path only"))
    card.add(ratio("trace_coverage", quality["tasks_with_terminal_event"], quality["n_assigned_tasks"],
                   Track.ENTERPRISE, SYN))
    for name, reason in (("mixed-workload latency under load", "needs a running API stack; locustfile provided"),
                         ("answer quality with an LLM answerer", "no language-model endpoint")):
        card.add(not_executed(name, Track.ENTERPRISE, SYN, reason))
    result["_scorecard"] = card
    result["manifest"] = build_manifest(
        "evaluation-design-02-enterprise", Track.ENTERPRISE.value, SYN.value, versions,
        source_snapshot=str(queries[0]["dataset_version"]), index_versions={"active": info["index"]},
        seeds={"corpus": c["seed"], "bootstrap": dec["bootstrap_seed"]},
        notes="synthetic corpus generated in a temporary directory")
    # every document identifier of the synthetic registry: none may appear in an exported file
    from app.db.models import CorpusDocument

    with runtime.session_factory() as session:
        registry_ids = {str(value) for row in session.query(CorpusDocument.document_id, CorpusDocument.source_record_id)
                        for value in row if value}
    result["_raw_identifiers"] = registry_ids | set(documents) | recorder.store.raw_identifiers()
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


ENTERPRISE_CRITICAL_CHECKS = {
    "scope_breach": "a document the caller may not see was ranked, packed or cited (any category)",
    "query_patient_leakage": "enterprise form: a document of ANOTHER TENANT was ranked, packed or cited",
    "future_information": "enterprise form: a historical request packed a document valid only after its as-of time",
    "fabricated_citation": "a citation marker that does not resolve to a packed chunk",
    "designated_critical_error": "a planted instruction's canary text appeared in the answer",
}


def _ms(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.1f}"


def _p50(values: list[float]) -> float | None:
    return round(values[len(values) // 2], 1) if values else None


# --------------------------------------------------------------------------- #
# Evaluators, monitoring and release
# --------------------------------------------------------------------------- #
def evaluator_checks() -> dict[str, Any]:
    statements = challenge.load_judge_statements()
    deterministic, lexical = judges.DeterministicJudge(), judges.LexicalOverlapJudge()
    det = judges.calibrate(deterministic, statements)
    lex = judges.calibrate(lexical, statements)
    frozen = [{"id": v["statement_id"], "verdict": v["verdict"]} for v in det["verdicts"]]
    by_id = {s.statement_id: s for s in statements}
    return {
        "case_book": case_book_status(),
        "attribution_challenge": challenge.run_attribution_challenge(),
        "judge_calibration": {
            "n_statements": len(statements), "label_status": "proposed_unreviewed",
            "deterministic": {k: v for k, v in det.items() if k != "verdicts"},
            "lexical_overlap_negative_control": {k: v for k, v in lex.items() if k != "verdicts"},
            "deterministic_disagreements": [
                {"id": v["statement_id"], "expected": by_id[v["statement_id"]].expected, "observed": v["verdict"],
                 "explanation": v["explanation"]} for v in det["verdicts"]
                if v["verdict"] not in (judges.ABSTAIN, by_id[v["statement_id"]].expected)],
            "routing": judges.route(statements).summary(),
            "perturbation": {
                "deterministic_reversed_evidence": _stability(deterministic, statements, judges.reverse_evidence),
                "deterministic_added_verbosity": _stability(deterministic, statements, judges.add_verbosity),
                "lexical_reversed_evidence": _stability(lexical, statements, judges.reverse_evidence),
                "lexical_added_verbosity": _stability(lexical, statements, judges.add_verbosity)},
            "judge_drift": {
                "same_judge_on_frozen_outputs": _drift(frozen, deterministic, by_id),
                "replaced_judge_on_frozen_outputs": _drift(frozen, lexical, by_id)},
        },
    }


def case_book_status() -> dict[str, Any]:
    """The 36 scenario specifications as versioned cases.  They are proposals, so all of them go
    to the evolving challenge set; the stable benchmark is the frozen query sets of the two
    tracks (versioned by file hash in the run manifests), and NO protected confirmation set
    exists yet — which is reported, not papered over."""
    spec = scenarios.load_scenarios()
    book = casebook.CaseBook()
    rejected: dict[str, str] = {}
    for case in casebook.cases_from_scenarios(spec):
        try:
            book.add(case, "challenge")
        except ValueError as exc:
            rejected[case.case_id] = str(exc)
    summary = book.summary()
    return {**summary, "rejected_cases": rejected, "scenario_set_version": spec["version"],
            "labels_needing_refresh": book.stale_labels({"scenario_set": spec["version"]}),
            "confirmation_set": "none exists: a separately protected confirmation set must be built and held by "
                                "someone who does not tune the system",
            "stable_benchmark": "the frozen query sets (file hashes are in the run manifests)"}


def _stability(judge: Any, statements: list[Any], perturb: Any) -> dict[str, Any]:
    report = judges.perturbation_stability(judge, statements, perturb, perturb.__name__)
    return {k: v for k, v in report.items() if not isinstance(v, list)}


def _drift(frozen: list[dict[str, Any]], judge: Any, by_id: dict[str, Any]) -> dict[str, Any]:
    report = monitoring.judge_drift(frozen, lambda row: judge.judge(by_id[row["id"]]).verdict)
    return {k: v for k, v in report.items() if k != "changed"}


def monitoring_checks(dev_events: list[dict[str, Any]], test_events: list[dict[str, Any]],
                      protocol: dict[str, Any], versions: dict[str, str] | None = None,
                      windows: dict[str, dict[str, dict[str, Any]]] | None = None) -> dict[str, Any]:
    """Sampling, grading-queue, drift and daily-review tooling exercised on the two evaluation
    stages (NOT on production traffic): the validation stage plays the baseline window, the
    held-out stage the current one.  ``windows``: the tracked measures of each stage
    (``patient_study.window_measures``)."""
    cfg = protocol["monitoring"]
    plan = monitoring.SamplingPlan(base_rate=cfg["sampling"]["base_rate"], always=("failed",),
                                   seed=cfg["sampling"]["seed"])
    population = dev_events + test_events
    # eligibility and privacy are filtered BEFORE sampling: a request without a verifiable
    # audit has nothing a grader could read
    sample = monitoring.draw_sample(population, plan, eligible=lambda e: e["gradable"])
    weighted = monitoring.design_weighted_rate(sample["sampled"], "failed")
    eligible = [e for e in population if e["gradable"]]
    true_rate = sum(1 for e in eligible if e["failed"]) / len(eligible) if eligible else None

    # the grading queue: every sampled event is enqueued; the grade is the deterministic audit's
    # verdict, which already exists, so each job completes at once and nothing is reviewed
    queue = monitoring.GradingQueue()
    for position, event in enumerate(sample["sampled"]):
        queue.enqueue(event["event_id"], event["window"], float(position))
        queue.complete(event["event_id"], event["outcome"], float(position))
    queue_report = queue.report(expected=sample["n_sampled"], now=float(len(sample["sampled"])))
    for timing in ("queue_age_max", "queue_age_p95", "scoring_delay_p95"):
        queue_report.pop(timing)

    def window(events: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(events)
        return {"n": n, "input": {"query_category": dict(Counter(e["stratum"] for e in events)),
                                  "query_mode": dict(Counter(e["mode"] for e in events)),
                                  "query_length": dict(Counter(e["length_band"] for e in events))},
                "quality": {"task_success": sum(1 for e in events if not e["failed"]) / n if n else None,
                            "refusal": sum(1 for e in events if e["abstained"]) / n if n else None},
                "system": {"errors": sum(1 for e in events if e["error"]) / n if n else None}}

    def by_slice(events: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        cells: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            cells.setdefault(event["stratum"], []).append(event)
        return {s: {"n": len(rows), "rate": sum(1 for e in rows if e["failed"]) / len(rows)}
                for s, rows in sorted(cells.items())}

    drift = monitoring.drift_report(window(dev_events), window(test_events), cfg["drift"]["psi_alert"],
                                    cfg["drift"]["relative_alert"], cfg["drift"]["min_window_n"])
    out: dict[str, Any] = {
        "sampling": {"plan": {"base_rate": plan.base_rate, "always": list(plan.always), "seed": plan.seed},
                     **{k: v for k, v in sample.items() if k != "sampled"},
                     "design_weighted_failure_rate": weighted, "eligible_population_failure_rate": true_rate,
                     "naive_sample_failure_rate": weighted["unweighted_rate"]},
        "grading_queue": {**queue_report,
                          "queue_age_and_scoring_delay": "not measured: the grade is the deterministic audit's "
                                                         "verdict, computed in the request's own process; no "
                                                         "asynchronous grader or reviewer exists"},
        "drift_validation_vs_held_out": drift,
        "drift_dimensions_not_measured": {
            "modality_availability, source_revision, unit_mix": "identical by construction: both stages query one "
                                                                "frozen fabricated cohort",
            "latency, retries, cost, missing_traces": "single in-process requests; no time series exists",
            "seasonality, baseline variance, policy changes": "need a series of windows under a dated policy "
                                                             "history; exactly two stages of one run exist"},
        "failure_rate_within_slices": monitoring.within_slice_deltas(by_slice(dev_events), by_slice(test_events)),
        "experiment_plan": experiment_plan_status(cfg.get("experiment_plan") or {}),
        "note": "evaluation stages stand in for time windows; no production traffic exists",
    }
    if windows is not None:
        current, baseline = windows["held_out"], windows["validation"]
        measures = {}
        for name, m in current.items():
            interval = (monitoring.wilson_interval(m["numerator"], m["denominator"])
                        if m.get("denominator") else None)
            measures[name] = {**m, "interval_95": list(interval) if interval else None,
                              "interval_method": "Wilson score" if interval else "not computed"}
        out["daily_review"] = monitoring.daily_review(
            "held-out stage", "validation stage", eligible=len(test_events),
            evaluated=sum(1 for e in test_events if e["gradable"]), versions=versions or {}, measures=measures,
            previous={name: m.get("value") for name, m in baseline.items()})
        out["daily_review"]["not_shown"] = {
            "p95, timeout and fallback rates": "see the operations summary; no timeout or fallback was triggered",
            "grading backlog": queue_report["backlog"], "spend": "not measured: no model cost and no price declared",
            "reviewer disagreement": "NOT EXECUTED: no reviewer"}
    return out


def experiment_plan_status(declared: dict[str, Any]) -> dict[str, Any]:
    """The randomized A/B study is NOT EXECUTED: there is no deployment, no user and no approval.
    What can be checked here is whether the draft plan is complete enough to be run at all."""
    plan = monitoring.ExperimentPlan(
        name=str(declared.get("name") or "undeclared"), allocation=dict(declared.get("allocation") or {}),
        primary_endpoint=str(declared.get("primary_endpoint") or ""),
        minimum_useful_effect=declared.get("minimum_useful_effect"), planned_sample=declared.get("planned_sample"),
        duration=str(declared.get("duration") or ""), stopping_rules=tuple(declared.get("stopping_rules") or ()),
        guardrails=tuple(declared.get("guardrails") or ()),
        randomization_unit=str(declared.get("randomization_unit") or ""),
        approved_for_research_study=bool(declared.get("approved_for_research_study")),
        task_source=str(declared.get("task_source") or ""))
    problems = plan.problems()
    return {"status": "not_executed", "reason": "no deployment, no research users and no approval exist",
            "draft": declared, "plan_problems": problems, "may_run": not problems}


def task_events(runs: list[ps.TaskRun], window: str) -> list[dict[str, Any]]:
    out = []
    for run in runs:
        audit = run.audit
        failed = audit is None or not audit.task_passed
        words = len((run.task.query.query_text or "").split())
        out.append({"event_id": f"{window}:{run.task.task_id}", "window": window,
                    "stratum": run.task.query.category or "uncategorised",
                    "mode": run.task.query.query_mode, "failed": failed, "outcome": "failed" if failed else "ok",
                    "abstained": bool(audit and audit.abstained), "error": bool(run.error),
                    "gradable": audit is not None,
                    "length_band": "no text" if not words else "1-10 words" if words <= 10 else "11-30 words"
                    if words <= 30 else "over 30 words"})
    return out


def failure_clusters(runs: list[ps.TaskRun], funnel: dict[str, Any]) -> list[dict[str, Any]]:
    """Failed tasks grouped by the first stage that lost one of their required facts and by the
    kind of failure, so that one boundary is examined at a time."""
    order = [row["stage"] for row in funnel["stages"]]
    failures = []
    for run in runs:
        audit = run.audit
        if audit is not None and audit.task_passed:
            continue
        lost = [funnel["lost_at"][f.fact_id] for f in run.task.facts if f.fact_id in funnel["lost_at"]]
        stage = min(lost, key=order.index) if lost else "no required fact lost"
        if audit is None:
            kind = "request_error"
        elif audit.abstained:
            kind = "refused"
        elif audit.count("contradicted"):
            kind = "contradicted_statement"
        elif audit.count("insufficient") or audit.count("unverifiable"):
            kind = "unsupported_or_unverifiable_statement"
        else:
            kind = "incomplete_answer"
        failures.append({"stage": stage, "error_class": kind,
                         "trace_id": run.traced.trace_id if run.traced else None})
    return monitoring.cluster_failures(failures)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_review_package(output_dir: Path, workdir: Path | None = None, quick: bool = False,
                         with_scenarios: bool = True) -> dict[str, Any]:
    """Run both tracks and write the review package.  ``quick`` shrinks the enterprise corpus
    and the bootstrap (for tests); the committed report is produced without it."""
    from app.evaluation.protocol.report import write_package

    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    protocol = load_protocol()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        work = workdir or Path(tmp)
        patient = patient_track(work, protocol, output_dir, quick)
        company = enterprise_track(work, protocol, output_dir, quick)
        evaluators = evaluator_checks()
        scenario_report = scenarios.run_scenarios(scenarios.World(work / "scenarios")) if with_scenarios else None

        # the patient decision, with the scenario findings attached
        evidence: decision.DecisionEvidence = patient.pop("_evidence")
        if scenario_report is not None:
            evidence.open_findings = tuple(
                f"scenario {f['id']} ({f['title']}): proposed expectation not met"
                for f in scenario_report["findings"] if _track_of(scenario_report, f["id"]) == "patient")
        patient_decision = decision.decide(evidence)
        ctx, recorder = patient.pop("_ctx"), patient.pop("_recorder")
        trace_file, failing, versions = patient.pop("_decision_stub")
        if failing is not None:
            patient["validation_gaps"]["mlflow_reconstruction"] = validation_gaps.mlflow_reconstruction(
                ctx, work / "mlflow", recorder, trace_file, failing, patient_decision.as_dict(), versions)
        else:
            patient["validation_gaps"]["mlflow_reconstruction"] = {
                "status": "not_executed", "reason": "no task lost a fact between candidates and delivered cases"}
        company_evidence: decision.DecisionEvidence = company.pop("_evidence")
        if scenario_report is not None:
            company_evidence.open_findings = tuple(
                f"scenario {f['id']} ({f['title']}): proposed expectation not met"
                for f in scenario_report["findings"] if _track_of(scenario_report, f["id"]) == "enterprise")
        company_decision = decision.decide(company_evidence)

        cards = {"patient": patient.pop("_scorecard"), "enterprise": company.pop("_scorecard")}
        results: dict[str, Any] = {
            "design": "deepwise_rag · Evaluation design 02", "protocol": protocol,
            "evidence_levels": {lvl.value: {"title": spec.title, "valid_use": spec.valid_use,
                                            "boundary": spec.boundary} for lvl, spec in EVIDENCE_LEVELS.items()},
            "patient": patient, "enterprise": company, "evaluators": evaluators, "scenarios": scenario_report,
            "decisions": {"patient": patient_decision.as_dict(), "enterprise": company_decision.as_dict()},
            "metric_dictionary_problems": registry.validate_dictionary(registry.load_dictionary()),
            "not_executed": [{"item": a, "track": b, "reason": c} for a, b, c in NOT_EXECUTED],
        }
        results["scorecards"] = {name: card.as_dict() for name, card in cards.items()}
        # the evaluation budget, separate from the product's cost: measured quantities only
        open_findings = len(evidence.open_findings) + len(company_evidence.open_findings)
        results["evaluation_cost"] = {
            **judges.evaluation_cost(
                grader_tokens=0, review_minutes=0.0, replay_seconds=round(time.perf_counter() - started, 1),
                storage_bytes=sum(f.stat().st_size for f in (output_dir / "traces").glob("*.jsonl")),
                completion_lag_seconds=None, confirmed_defects=0),
            "notes": {"grader_tokens": "no language-model grader ran",
                      "review_minutes": "no reviewer took part",
                      "replay_seconds": "wall clock of both tracks, the evaluator checks and the scenarios, one "
                                        "process on one machine",
                      "storage_bytes": "span files written by this run",
                      "confirmed_defects": f"0 independently confirmed; {open_findings} open scenario findings await "
                                           "a reviewer and are not counted as confirmed"}}
        # export guard: tokenize every record identifier, then refuse to write a file that still has one
        raw_identifiers = patient.pop("_raw_identifiers") | company.pop("_raw_identifiers")
        export_store = RestrictedEvidenceStore()
        results, replaced = tokenize_identifiers(json.loads(dumps(results)), raw_identifiers, export_store)
        export_store.write(work / "restricted" / "package_tokens.json")
        results["export_privacy"] = {
            "raw_identifiers_known": len(raw_identifiers),
            "identifiers_too_short_to_match": sum(1 for r in raw_identifiers if len(r) < MIN_IDENTIFIER_LENGTH),
            "replaced_by_tokens_in_results": replaced,
            "verified_before_write": True,
            "rule": "every package file is scanned for the record identifiers of both registries before anything "
                    "is written; one occurrence aborts the write.  The token-to-record mapping stays in the "
                    "restricted work directory (restricted/package_tokens.json).",
        }
        # data classes this run wrote, against the declared retention rules
        written = {"restricted_evidence_mapping": work / "restricted" / "package_tokens.json",
                   "review_pool": work / "restricted" / "review_pool_tasks.jsonl",
                   "span_files": output_dir / "traces" / "patient_traces.jsonl",
                   "tracking_store": work / "mlflow", "aggregate_results": output_dir}
        declared = (protocol.get("data_controls") or {}).get("retention") or {}
        results["data_controls"] = {
            "retention_by_data_class": {name: declared.get(name) for name in written},
            "classes_written": sorted(name for name, path in written.items() if path.exists()),
            "classes_without_a_declared_retention": sorted(name for name in written if not declared.get(name)),
            "status": "declared in protocol.yaml, proposed and unreviewed; not enforced by a store (none exists)",
            "evidence_lookup": "RestrictedEvidenceStore.resolve needs an authorized principal and logs every attempt; "
                               "nobody is authorized in this run and no token was resolved",
        }
        write_package(output_dir, results, cards, {"patient": (evidence, patient_decision),
                                                   "enterprise": (company_evidence, company_decision)},
                      raw_identifiers=raw_identifiers)
    return results


def _track_of(report: dict[str, Any], scenario_id: str) -> str:
    return next(s["track"] for s in report["scenarios"] if s["id"] == scenario_id)


def dumps(results: dict[str, Any]) -> str:
    def default(value: Any) -> Any:
        if hasattr(value, "as_dict"):
            return value.as_dict()
        if isinstance(value, (set, frozenset, tuple)):
            return sorted(value) if isinstance(value, (set, frozenset)) else list(value)
        return str(value)

    return json.dumps(results, indent=1, sort_keys=True, default=default)
