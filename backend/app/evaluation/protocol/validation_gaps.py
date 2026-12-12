"""The two "documented validation gap" items that are feasible offline (design section 12).

1. The optional OpenTelemetry and MLflow paths are EXERCISED, not just configured: spans are
   exported through the OpenTelemetry SDK, the platform's own span code is run against an
   in-memory exporter, a suite is logged through the experiment runner's MLflow path, and
   then ONE failed comparison is reconstructed link by link (decision -> runs -> failed query
   -> trace -> stage of first loss -> dataset and scorer versions).  One deliberately removed
   event must be detected.
2. Query rewriting: the original query against the constrained (rule-based) expansion, with
   preservation checks.  LLM rewriting and HyDE need a language model: NOT executed.

Both optional packages are optional here too: without them a check returns
``status: not_executed`` with the reason, never a silent pass.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from app.evaluation.protocol.trace import Span, TraceRecorder, export_to_otel, first_loss, telemetry_quality


def _not_executed(reason: str) -> dict[str, Any]:
    return {"status": "not_executed", "reason": reason}


def _memory_tracer(name: str) -> tuple[Any, Any] | None:
    """A tracer on a LOCAL provider (the process-global provider is left alone)."""
    try:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    except ImportError:
        return None
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(name), exporter


# --------------------------------------------------------------------------- #
# OpenTelemetry
# --------------------------------------------------------------------------- #
def otel_export_check(recorder: TraceRecorder, raw_values: list[str] | None = None) -> dict[str, Any]:
    """Export the recorded spans through the OpenTelemetry SDK and inspect what left the
    process: span count, parent links, GenAI attribute names, and — the privacy check — that
    no raw identifier behind an evidence token (nor any of ``raw_values``) appears anywhere in
    an exported span."""
    made = _memory_tracer("inspect_rag.protocol")
    if made is None:
        return _not_executed("opentelemetry-sdk is not installed (optional dependency)")
    tracer, exporter = made
    emitted = export_to_otel(recorder.spans, tracer)
    exported = exporter.get_finished_spans()
    raw = {r for r in recorder.store.raw_identifiers() if len(r) >= 6} | set(raw_values or [])
    leaks = 0
    haystack_size = 0
    for span in exported:
        text = json.dumps({"name": span.name, "attributes": dict(span.attributes or {})}, default=str)
        haystack_size += len(text)
        leaks += sum(1 for value in raw if value in text)
    traces = {s.context.trace_id for s in exported}
    children = [s for s in exported if s.parent is not None]
    return {
        "status": "executed", "recorded_spans": len(recorder.spans), "emitted": emitted, "exported": len(exported),
        "recorded_traces": len(recorder.by_trace()), "exported_traces": len(traces),
        "child_spans_with_parent_link": len(children),
        "spans_with_genai_operation_name": sum(1 for s in exported if "gen_ai.operation.name" in (s.attributes or {})),
        "spans_with_evidence_refs": sum(1 for s in exported if (s.attributes or {}).get("inspect_rag.evidence_refs")),
        "raw_identifiers_checked": len(raw), "raw_identifier_occurrences": leaks, "exported_bytes": haystack_size,
        "complete": emitted == len(exported) == len(recorder.spans) and len(traces) == len(recorder.by_trace()),
        "private": leaks == 0,
    }


def platform_otel_check(runtime: Any, query: dict[str, Any]) -> dict[str, Any]:
    """Run ONE corpus request with the platform's own span code (``app.corpus.telemetry``)
    attached to an in-memory exporter, and compare the exported spans with the stage timings
    the response reports."""
    from app.corpus import telemetry
    from app.corpus.retrieval import AuthContext
    from app.corpus.service import QueryRequest

    made = _memory_tracer("inspect_rag.corpus")
    if made is None or telemetry._trace is None:
        return _not_executed("opentelemetry is not installed (optional dependency)")
    tracer, exporter = made
    previous = telemetry._tracer
    telemetry._tracer = tracer
    try:
        auth = AuthContext(query["tenant_id"], "protocol", frozenset({"public", *(query.get("groups") or [])}))
        answer = runtime.service.answer_sync(auth, QueryRequest(query=query["question"]), use_cache=False)
    finally:
        telemetry._tracer = previous
    names = sorted({s.name.removeprefix("corpus.") for s in exporter.get_finished_spans()})
    timed = sorted(answer["timings_ms"])
    text = json.dumps([dict(s.attributes or {}) for s in exporter.get_finished_spans()], default=str)
    return {"status": "executed", "exported_spans": len(exporter.get_finished_spans()), "span_names": names,
            "timed_stages": timed, "stages_without_span": sorted(set(timed) - set(names)),
            "query_text_in_span_attributes": query["question"] in text,
            "complete": not set(timed) - set(names)}


def missing_event_detection(spans: list[Span], stages: tuple[tuple[str, bool], ...], assigned: list[str],
                            operation: str = "bundle_selection") -> dict[str, Any]:
    """Remove ONE mandatory event on purpose and require the telemetry check to name it."""
    victim = next((s for s in spans if s.operation == operation), None)
    if victim is None:
        return _not_executed(f"no '{operation}' span was recorded")
    before = telemetry_quality(spans, stages, assigned)
    after = telemetry_quality([s for s in spans if s is not victim], stages, assigned)
    flagged = after["traces_missing_mandatory_spans"].get(victim.trace_id, [])
    return {"status": "executed", "removed": {"operation": operation, "task_id": victim.task_id},
            "reconstructable_before": before["reconstructable"], "reconstructable_after": after["reconstructable"],
            "reported_missing": flagged, "detected": operation in flagged and not after["reconstructable"]}


# --------------------------------------------------------------------------- #
# MLflow: log a comparison through the runner, then reconstruct one failed decision
# --------------------------------------------------------------------------- #
def mlflow_reconstruction(ctx: Any, workdir: Path, recorder: TraceRecorder, trace_file: Path,
                          failing_task: dict[str, Any], decision: dict[str, Any], versions: dict[str, str],
                          suite_runs: tuple[str, ...] = ("S01", "S03")) -> dict[str, Any]:
    """(a) the experiment runner's own MLflow path logs two runs of the smoke suite into a
    local tracking store; (b) the decision is logged as one more run that links them, the
    trace file, the dataset and scorer versions; (c) starting from the tracking store ALONE,
    the chain decision -> runs -> failed task -> trace -> stage of first loss is walked back.

    ``failing_task``: ``{"task_id", "trace_id", "lost_token", "fact_id"}`` of one task the
    candidate failed.  Every link is reported as resolved or broken."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # the store is local; nothing is sent anywhere
    os.environ.setdefault("DO_NOT_TRACK", "true")
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        return _not_executed("mlflow is not installed (optional dependency)")
    from app.core.config import load_experiment_suite
    from app.evaluation.protocol.trace import PATIENT_STAGES, load_spans
    from app.evaluation.runner import ExperimentRunner

    uri = f"sqlite:///{(workdir / 'mlflow.db').resolve()}"
    artifacts = workdir / "mlflow_artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    previous_uri = ctx.settings.mlflow_tracking_uri
    ctx.settings.mlflow_tracking_uri = uri
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(uri)
    try:
        suite = load_experiment_suite("experiments/smoke.yaml", ctx.settings.config_dir)
        suite = suite.model_copy(update={"evaluation": ctx.config.evaluation})
        if client.get_experiment_by_name(suite.suite_id) is None:
            client.create_experiment(suite.suite_id, artifact_location=artifacts.resolve().as_uri())
        summary = ExperimentRunner(ctx, workdir / "experiments").run_suite(suite, only=list(suite_runs), force=True)
        experiment = client.get_experiment_by_name(suite.suite_id)
        if experiment is None:
            return {"status": "executed", "reconstructable": False, "broken_link": "runner did not create the suite"}
        runner_runs = client.search_runs([experiment.experiment_id])
        logged = {r.data.params.get("experiment_id"): r for r in runner_runs}
        # (b) the decision record
        name = "protocol_decisions"
        if client.get_experiment_by_name(name) is None:
            client.create_experiment(name, artifact_location=artifacts.resolve().as_uri())
        mlflow.set_experiment(name)
        with mlflow.start_run(run_name="decision") as run:
            mlflow.log_params({"decision": decision.get("decision"), "scope": str(decision.get("scope"))[:240],
                               "baseline_run": logged[suite_runs[0]].info.run_id if suite_runs[0] in logged else "",
                               "candidate_run": logged[suite_runs[-1]].info.run_id if suite_runs[-1] in logged
                               else "", **{f"version.{k}": v for k, v in versions.items()}})
            mlflow.set_tags({"failed_task": failing_task["task_id"], "failed_trace": failing_task["trace_id"],
                             "failed_fact": failing_task["fact_id"], "lost_token": failing_task["lost_token"]})
            mlflow.log_artifact(str(trace_file), "traces")
            mlflow.log_dict(decision, "decision.json")
            decision_run_id = run.info.run_id
        # (c) walk back from the tracking store alone
        chain: dict[str, Any] = {}
        record = client.get_run(decision_run_id)
        chain["decision"] = record.data.params.get("decision")
        for side in ("baseline_run", "candidate_run"):
            linked = record.data.params.get(side)
            found = client.get_run(linked) if linked else None
            chain[side] = {"experiment_id": found.data.params.get("experiment_id"),
                           "recipe": found.data.params.get("recipe"),
                           "config_hash": found.data.params.get("config_hash"),
                           "metrics_logged": len(found.data.metrics)} if found else None
        local = Path(mlflow.artifacts.download_artifacts(run_id=decision_run_id, artifact_path="traces",
                                                         dst_path=str(workdir / "reconstructed")))
        spans = load_spans(next(local.glob("*.jsonl")))
        trace = [s for s in spans if s.trace_id == record.data.tags.get("failed_trace")]
        chain["trace_spans"] = len(trace)
        chain["task_id"] = trace[0].task_id if trace else None
        loss = first_loss(trace, record.data.tags.get("lost_token", ""), PATIENT_STAGES) if trace else {}
        chain["stage_of_first_loss"] = loss
        chain["dataset_version"] = record.data.params.get("version.dataset")
        chain["scorer_version"] = record.data.params.get("version.evaluator")
        links = {"decision": bool(chain["decision"]), "baseline_run": chain["baseline_run"] is not None,
                 "candidate_run": chain["candidate_run"] is not None, "trace": bool(trace),
                 "task": chain["task_id"] == failing_task["task_id"],
                 "stage_of_first_loss": bool(loss.get("last_present")) and bool(loss.get("first_absent")),
                 "dataset_version": bool(chain["dataset_version"]), "scorer_version": bool(chain["scorer_version"])}
        return {"status": "executed", "tracking_store": "local SQLite file", "runner_runs_logged": len(runner_runs),
                "runner_run_status": {r["experiment_id"]: r["status"] for r in summary.get("runs", [])},
                "chain": chain, "links": links, "reconstructable": all(links.values()),
                "broken_links": sorted(k for k, ok in links.items() if not ok)}
    finally:
        ctx.settings.mlflow_tracking_uri = previous_uri


# --------------------------------------------------------------------------- #
# Query rewriting: preservation checks
# --------------------------------------------------------------------------- #
_NEGATION = re.compile(r"\b(no|not|without|negative for|absence of|rule out|ruled out)\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_LATERALITY = re.compile(r"\b(left|right|bilateral)\b", re.IGNORECASE)


def rewriting_preservation(queries: list[str]) -> dict[str, Any]:
    """Does the constrained rewrite keep the original query verbatim, and does the text it adds
    introduce a negation, a number or a laterality the user did not write?  (The rule-based
    rewriter only appends synonyms; the check exists so that an LLM rewriter can be held to
    the same contract.)"""
    from app.core.config import QueryEnhancementConfig
    from app.retrieval.query_enhancement import QueryEnhancer

    enhancer = QueryEnhancer()
    config = QueryEnhancementConfig(method="rule_expansion")
    rows = []
    for text in queries:
        out = enhancer.enhance(text, config)
        rewritten = out.lexical_query
        added = rewritten[len(text):] if rewritten.startswith(text) else rewritten
        rows.append({"changed": rewritten != text, "original_preserved": rewritten.startswith(text),
                     "added_constraint": bool(_NEGATION.search(added) or _NUMBER.search(added)
                                              or _LATERALITY.search(added)),
                     "expansions": len(out.expansions)})
    return {"n_queries": len(rows), "rewritten": sum(1 for r in rows if r["changed"]),
            "original_kept_verbatim": sum(1 for r in rows if r["original_preserved"]),
            "rewrites_adding_a_negation_number_or_laterality": sum(1 for r in rows if r["added_constraint"]),
            "method": "rule_expansion",
            "not_executed": {"llm_rewrite": "needs a language-model endpoint; none is available",
                             "hyde": "needs a language-model endpoint; none is available"}}
