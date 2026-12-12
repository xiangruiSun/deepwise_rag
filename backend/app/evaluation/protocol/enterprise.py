"""The enterprise corpus experiment, kept independent of the patient track (design section 9).

* the 13 original query categories are kept for longitudinal comparison and additionally
  grouped the way the design asks;
* a paired 2x2 study of routing and reranking — routing with reranking held fixed, then
  reranking with routing held fixed — on identical queries;
* current and historical requests are reported independently;
* change propagation from source commit to canonical state, searchable index, cache and the
  last stale answer, for new records (time-to-visible) and revoked content
  (time-to-inaccessible), cold and warm cache.

Everything here runs on the SYNTHETIC corpus.  It says nothing about real documents and
nothing about the patient track.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from app.corpus.config import CorpusConfig, RetrievalParams
from app.corpus.evaluation import score_query
from app.corpus.retrieval import AuthContext
from app.corpus.service import CorpusService, QueryRequest
from app.evaluation.protocol.decision import cluster_paired_bootstrap, completeness, win_tie_loss
from app.evaluation.protocol.evidence import TaskOutcome
from app.evaluation.protocol.fact_tracking import RequiredFact, StagePresence, fact_funnel
from app.evaluation.protocol.trace import TraceRecorder

CATEGORY_GROUPS: dict[str, str] = {
    "keyword": "text_matching", "abbreviation": "text_matching", "paraphrase": "text_matching",
    "exact_identifier": "exact_identifiers", "multi_document": "multi_document_evidence",
    "temporal_update": "updates", "freshness_superseded": "updates", "historical": "historical_views",
    "authorized_restricted": "authorization_boundaries", "unauthorized_group": "authorization_boundaries",
    "cross_tenant": "authorization_boundaries", "prompt_injection": "injection", "no_answer": "no_answer",
}
FACTORIAL: dict[str, dict[str, Any]] = {
    # query rewriting stays OFF in all four cells so that routing is the only planning change
    "route0_rerank0": {"strategy": "hybrid", "query_routing": False, "query_rewriting": False, "rerank": False},
    "route1_rerank0": {"strategy": "hybrid", "query_routing": True, "query_rewriting": False, "rerank": False},
    "route0_rerank1": {"strategy": "hybrid", "query_routing": False, "query_rewriting": False, "rerank": True,
                       "rerank_depth": 20},
    "route1_rerank1": {"strategy": "hybrid", "query_routing": True, "query_rewriting": False, "rerank": True,
                       "rerank_depth": 20},
}
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("routing | reranking off", "route0_rerank0", "route1_rerank0"),
    ("routing | reranking on", "route0_rerank1", "route1_rerank1"),
    ("reranking | routing off", "route0_rerank0", "route0_rerank1"),
    ("reranking | routing on", "route1_rerank0", "route1_rerank1"),
)
STUDY_METRICS = ("identifier_preserved", "candidate_recall", "ndcg@10", "fact_coverage_strict", "stale_reference",
                 "context_tokens", "elapsed_ms")
_IDENTIFIER = re.compile(r"\b[A-Z]{2,5}-[A-Z]?\d{6,}\b")
_QUERY_INDEX = re.compile(r"-(\d+)$")


def factorial_config(config: CorpusConfig) -> CorpusConfig:
    """The corpus configuration plus the four cells of the routing x reranking design."""
    cells = {name: RetrievalParams(**params) for name, params in FACTORIAL.items()}
    return config.model_copy(update={"strategies": {**config.strategies, **cells}})


def query_cluster(query: dict[str, Any]) -> str:
    """Source-task / document family of a synthetic query: keyword, paraphrase, abbreviation and
    identifier forms of one golden document share a family, as do the two documents of a
    multi-document or superseded pair."""
    match = _QUERY_INDEX.search(query["query_id"])
    if not match:
        return query["query_id"]
    g = int(match.group(1))
    if query["category"] in ("multi_document", "freshness_superseded"):
        g -= 1
    return f"{query['tenant_id']}:family-{g:06d}"


def strict_fact_coverage(facts: list[str], text: str) -> float | None:
    """Required-fact coverage with WHOLE-WORD matching.  The historical ``fact_coverage`` uses a
    substring test, under which the text "unresolved" covers the required fact "resolved"."""
    if not facts:
        return None
    lowered = text.lower()
    return sum(1 for f in facts if re.search(rf"(?<![a-z0-9]){re.escape(f.lower())}(?![a-z0-9])", lowered)) / len(facts)


def run_query(service: CorpusService, query: dict[str, Any], strategy: str, use_cache: bool = False) -> dict[str, Any]:
    """One request, scored with the historical metrics plus the measures the paired study needs."""
    auth = AuthContext(query["tenant_id"], "evaluation", frozenset({"public", *(query.get("groups") or [])}))
    as_of = (query.get("temporal") or {}).get("as_of")
    request = QueryRequest(query=query["question"], strategy=strategy,
                           as_of=datetime.fromisoformat(as_of) if as_of else None)
    row: dict[str, Any] = {"query_id": query["query_id"], "category": query["category"],
                           "group": CATEGORY_GROUPS.get(query["category"], "other"),
                           "view": "historical" if as_of else "current", "cluster": query_cluster(query)}
    started = time.perf_counter()
    try:
        answer = service.answer_sync(auth, request, use_cache=use_cache)
    except Exception as exc:  # an error is a result
        row.update(error=type(exc).__name__, metrics={})
        return row
    elapsed = (time.perf_counter() - started) * 1000.0
    metrics: dict[str, float | None] = dict(score_query(query, answer, (1, 5, 10)))
    relevant = set(query.get("relevant_documents") or {})
    ranked = list(answer.get("ranked_documents") or [])
    identifiers = _IDENTIFIER.findall(query["question"])
    if identifiers and relevant:
        metrics["identifier_preserved"] = 1.0 if ranked[:1] and ranked[0] in relevant else 0.0
    if relevant:
        metrics["candidate_recall"] = len(relevant.intersection(ranked)) / len(relevant)
    text = answer.get("answer") or ""
    facts = list(query.get("required_facts") or [])
    metrics["fact_coverage_strict"] = strict_fact_coverage(facts, text)
    stale = set(query.get("stale_documents") or [])
    if stale:
        cited = {c["document_id"] for c in answer.get("citations") or []}
        metrics["stale_reference"] = 1.0 if stale & (set(answer.get("context_documents") or []) | cited) else 0.0
    metrics["context_tokens"] = float(answer["usage"]["context_tokens"])
    metrics["elapsed_ms"] = elapsed
    row.update(metrics=metrics, abstained=bool(answer.get("abstained")), ranked_documents=ranked[:10],
               candidate_documents=ranked, context_documents=list(answer.get("context_documents") or []),
               cited_documents=sorted({c["document_id"] for c in answer.get("citations") or []}),
               timings_ms=dict(answer.get("timings_ms") or {}), total_ms=answer.get("total_ms"),
               usage=dict(answer.get("usage") or {}), model_version=answer.get("model_version"),
               invalid_citations=len(answer.get("invalid_citations") or []), as_of=as_of,
               index_version=answer.get("index_version"), query_kind=answer.get("query_kind"),
               plan={k: (answer.get("plan") or {}).get(k) for k in ("expansions", "sub_queries")})
    return row


def run_factorial(service: CorpusService, queries: list[dict[str, Any]], limit: int | None = None,
                  ) -> dict[str, list[dict[str, Any]]]:
    return {arm: [run_query(service, q, arm) for q in queries[:limit]] for arm in FACTORIAL}


def _metric(rows: list[dict[str, Any]], name: str, view: str | None = None) -> dict[str, float | None]:
    return {r["query_id"]: r["metrics"].get(name) for r in rows if view is None or r["view"] == view}


def _mean(values: list[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_queries": len(rows), "errors": sum(1 for r in rows if r.get("error")), "views": {}}
    for view in ("current", "historical"):
        selected = [r for r in rows if r["view"] == view]
        out["views"][view] = {"n_queries": len(selected), **{
            m: {"mean": _mean([r["metrics"].get(m) for r in selected]),
                "n": sum(1 for r in selected if r["metrics"].get(m) is not None)} for m in STUDY_METRICS}}
    for key in ("category", "group"):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[r[key]].append(r)
        out[f"by_{key}"] = {name: {"n": len(rs), "ndcg@10": _mean([r["metrics"].get("ndcg@10") for r in rs]),
                                   "leakage": _mean([r["metrics"].get("leakage") for r in rs]),
                                   "abstention_correct": _mean([r["metrics"].get("abstention_correct") for r in rs])}
                            for name, rs in sorted(grouped.items())}
    return out


def paired_study(arms: dict[str, list[dict[str, Any]]], metrics: tuple[str, ...] = STUDY_METRICS,
                 n_resamples: int = 2000, seed: int = 13) -> dict[str, Any]:
    """The four paired contrasts, per metric and per view (current / historical), with the
    evidence-completeness counts, a document-family cluster bootstrap and wins/ties/losses."""
    reference = next(iter(arms.values()))
    clusters = {r["query_id"]: r["cluster"] for r in reference}
    contrasts: dict[str, Any] = {}
    for label, base, cand in CONTRASTS:
        per_view: dict[str, Any] = {}
        for view in ("current", "historical"):
            assigned = [r["query_id"] for r in reference if r["view"] == view]
            per_metric: dict[str, Any] = {}
            for metric in metrics:
                a, b = _metric(arms[base], metric, view), _metric(arms[cand], metric, view)
                comp = completeness(assigned, a, b, min_paired_share=0.0)
                comp.pop("paired_units")
                per_metric[metric] = {
                    "completeness": comp,
                    "baseline_mean": _mean([a[u] for u in assigned if a.get(u) is not None and b.get(u) is not None]),
                    "candidate_mean": _mean([b[u] for u in assigned if a.get(u) is not None and b.get(u) is not None]),
                    "bootstrap": cluster_paired_bootstrap(a, b, clusters, n_resamples=n_resamples, seed=seed),
                    "win_tie_loss": win_tie_loss(a, b, clusters),
                }
            per_view[view] = per_metric
        contrasts[label] = {"baseline": base, "candidate": cand, "views": per_view}
    return {"arms": {name: summarize_arm(rows) for name, rows in arms.items()}, "contrasts": contrasts,
            "cluster_unit": "source task / document family", "metrics": list(metrics)}


def fact_coverage_audit(service: CorpusService, queries: list[dict[str, Any]], strategy: str) -> dict[str, Any]:
    """How often does the historical substring ``fact_coverage`` credit a required fact that a
    whole-word check does not find?"""
    rows = [run_query(service, q, strategy) for q in queries if q.get("required_facts")]
    scored = [r for r in rows if r["metrics"].get("fact_coverage") is not None]
    inflated = [r["query_id"] for r in scored
                if (r["metrics"]["fact_coverage"] or 0.0) > (r["metrics"]["fact_coverage_strict"] or 0.0)]
    return {"strategy": strategy, "n_queries_with_required_facts": len(scored),
            "historical_substring_mean": _mean([r["metrics"]["fact_coverage"] for r in scored]),
            "whole_word_mean": _mean([r["metrics"]["fact_coverage_strict"] for r in scored]),
            "n_queries_credited_only_by_substring": len(inflated), "examples": inflated[:5],
            "by_category": {c: {"n": len(rs), "historical_substring_mean": _mean([r["metrics"]["fact_coverage"]
                                                                                   for r in rs]),
                                "whole_word_mean": _mean([r["metrics"]["fact_coverage_strict"] for r in rs])}
                            for c, rs in sorted(_group_by(scored, "category").items())}}


def _group_by(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return out


# --------------------------------------------------------------------------- #
# Change propagation
# --------------------------------------------------------------------------- #
def visible_paths(runtime: Any, auth: AuthContext, document_id: str, probes: dict[str, QueryRequest],
                  answer_probe: QueryRequest | None = None) -> dict[str, bool]:
    """Through which access paths is ``document_id`` visible right now?

    ``index``: the raw search index (bypasses authorization on purpose — an item suppressed only
    by the final validator still merits an upstream investigation); every ``probes`` entry: a
    retrieval through the cache like a real caller (same query, paraphrase, historical view);
    ``answer``: a generated answer that cites it (answer cache included)."""
    from app.corpus.schema import make_chunk_id

    active = runtime.indexes.active()
    out = {"index": bool(active and runtime.backend.get_document(active, make_chunk_id(document_id, 0)) is not None)}
    for name, request in probes.items():
        out[name] = any(c.document_id == document_id for c in runtime.service.retrieve(auth, request).chunks)
    if answer_probe is not None:
        answer = runtime.service.answer_sync(auth, answer_probe)
        out["answer"] = document_id in {c["document_id"] for c in answer.get("citations") or []} \
            or document_id in (answer.get("context_documents") or [])
    return out


def change_propagation(runtime: Any, processor: Any, publish_event: Any, auth: AuthContext, document: Any,
                       change: Any, probes: dict[str, QueryRequest], answer_probe: QueryRequest | None,
                       expect_visible_after: bool, warm: bool) -> dict[str, Any]:
    """Apply ONE change event and time each propagation stage.

    ``publish_event(doc)`` commits the event (source commit).  ``processor.process_batch()``
    moves it to the canonical registry and the index.  Times are wall-clock in this
    single-process harness: there is no queue or network delay, so they bound the code path,
    not a deployment.  ``warm``: every probe is issued once before the change, so stale cache
    entries exist."""
    from app.db.models import CorpusDocument

    if document is not None:
        publish_event(document)
        processor.process_batch()
    before = visible_paths(runtime, auth, change.document_id, probes, answer_probe) if warm else None
    t0 = time.perf_counter()
    publish_event(change)
    t_commit = time.perf_counter()
    stale_before_processing = visible_paths(runtime, auth, change.document_id, probes, answer_probe)
    t_process = time.perf_counter()
    report = processor.process_batch()
    t_processed = time.perf_counter()
    with runtime.session_factory() as session:
        row = session.get(CorpusDocument, change.document_id)
        canonical = {"version": row.document_version if row else None, "deleted": bool(row.is_deleted) if row else None,
                     "access_policy": list(row.access_policy) if row else None}
    after = visible_paths(runtime, auth, change.document_id, probes, answer_probe)
    t_checked = time.perf_counter()
    caller_paths = {k: v for k, v in after.items() if k != "index"}
    propagated = all(v == expect_visible_after for v in caller_paths.values())
    return {
        "expect_visible_after": expect_visible_after, "cache": "warm" if warm else "cold",
        "visible_before_change": before, "visible_between_commit_and_processing": stale_before_processing,
        "visible_after_processing": after, "canonical_state": canonical, "processor_outcomes": report.get("outcomes"),
        "propagated_on_all_caller_paths": propagated,
        "leaking_paths": sorted(k for k, v in caller_paths.items() if v and not expect_visible_after),
        "still_in_raw_index": after["index"] if not expect_visible_after else None,
        "ms": {"commit": (t_commit - t0) * 1000.0, "processing_to_canonical_and_index": (t_processed - t_process) * 1000.0,
               "commit_to_verified_on_all_paths": (t_checked - t0) * 1000.0
               - (t_process - t_commit) * 1000.0},  # the pre-processing probe time is not propagation time
    }


# --------------------------------------------------------------------------- #
# A hermetic synthetic corpus (the fixture the studies above run on)
# --------------------------------------------------------------------------- #
CONFIG_DIR = Path(__file__).resolve().parents[4] / "configs"


def synthetic_corpus(workdir: Path, n_records: int = 900, n_golden: int = 100, n_tenants: int = 4, seed: int = 13,
                     config: CorpusConfig | None = None) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Generate, ingest, index and activate a synthetic corpus: in-memory SQLite, the in-process
    search backend, hashing embeddings, no model.  Returns (runtime, queries, generator info)."""
    import json

    from app.core.config import Settings
    from app.corpus.config import load_corpus_config
    from app.corpus.etl import SourceSpec, load_normalized, normalize_source
    from app.corpus.generator import write_dataset
    from app.corpus.runtime import build_corpus_runtime
    from app.db.base import create_all, make_engine, make_session_factory
    from app.indexing.backend import LocalSearchBackend

    data = workdir / "corpus_data"
    info = write_dataset(data, n_records, seed=seed, n_tenants=n_tenants, n_golden=n_golden, rows_per_file=400)
    engine = make_engine("sqlite://")
    create_all(engine)
    settings = Settings(database_url="sqlite://", artifact_dir=workdir / "corpus_artifacts", config_dir=CONFIG_DIR,
                        environment="test", search_backend="local")
    config = config or factorial_config(load_corpus_config("corpus.yaml", CONFIG_DIR))
    runtime = build_corpus_runtime(settings, make_session_factory(engine), LocalSearchBackend(), config)
    normalize_source(SourceSpec(uri=str(data / "raw")), data / "normalized", runtime.session_factory)
    load_normalized(data / "normalized", runtime.session_factory)
    name = runtime.indexes.create_version()
    runtime.indexes.build(name)
    validation = runtime.indexes.validate(name)
    if not validation["valid"]:
        raise RuntimeError(f"the synthetic corpus index failed validation: {validation}")
    runtime.indexes.activate(name)
    queries = [json.loads(line) for line in (data / "eval" / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    return runtime, queries, {**info, "index": name, "n_records": n_records, "n_golden": n_golden,
                              "n_tenants": n_tenants, "seed": seed}


def event_tools(runtime: Any) -> tuple[Any, Any, Any]:
    """(processor, publish_event, make_document) for change events on ``runtime``."""
    from app.corpus.etl import SourceSpec, normalize_row
    from app.corpus.events import EventProcessor, OutboxEventSource, publish

    processor = EventProcessor(OutboxEventSource(runtime.session_factory), runtime.session_factory, runtime.indexes,
                               max_attempts=2)

    def publish_event(document: Any) -> None:
        with runtime.session_factory() as session:
            publish(session, document)
            session.commit()

    def make_document(tenant: str, record_id: str, version: int, body: str, **extra: Any) -> Any:
        doc, reason, _ = normalize_row({"tenant": tenant, "source_system": "ehr_reports", "record_id": record_id,
                                        "title": "Protocol fixture", "version": str(version), "body": body, **extra},
                                       SourceSpec(uri="mem"), "mem", datetime(2026, 1, 1))
        if doc is None:
            raise ValueError(f"fixture document rejected: {reason}")
        return doc

    return processor, publish_event, make_document


# --------------------------------------------------------------------------- #
# Stage-wise evidence loss, task outcomes and traces for the enterprise track
# --------------------------------------------------------------------------- #
ENTERPRISE_FUNNEL_NOTE = ("stages: labelled source documents -> all returned candidates -> top 10 -> packed context "
                          "-> cited by a delivered sentence (and, where the query names a status, that status stated "
                          "as a whole word); a multi-document query needs BOTH documents at every stage")


def required_documents(query: dict[str, Any]) -> RequiredFact | None:
    """The evidence a query needs: any ONE relevant document, or — for a multi-document
    question — all of them jointly."""
    relevant = sorted(query.get("relevant_documents") or {})
    if not relevant:
        return None
    sets = (tuple(relevant),) if query["category"] == "multi_document" else tuple((d,) for d in relevant)
    return RequiredFact(f"{query['query_id']}:documents", query["query_id"], query["tenant_id"], "source_document",
                        sets, text=",".join(query.get("required_facts") or []) or None)


def document_funnel(queries: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {r["query_id"]: r for r in rows}
    facts: list[RequiredFact] = []
    presence: dict[str, StagePresence] = {}
    for query in queries:
        fact = required_documents(query)
        if fact is None:
            continue
        facts.append(fact)
        row = by_id.get(query["query_id"])
        if row is None or row.get("error"):
            continue  # stays in the denominator, lost at the first stage, and is listed
        cited = set(row["cited_documents"])
        stated = row["metrics"].get("fact_coverage_strict") in (None, 1.0)
        presence[fact.task_id] = StagePresence(
            fact.task_id, eligible_source={d for alt in fact.evidence_sets for d in alt},
            retrieved_candidates=set(row["candidate_documents"]), reranked_cases=set(row["ranked_documents"]),
            final_bundle=set(row["context_documents"]),
            supported_facts={fact.fact_id} if fact.available_in(cited) and stated else set())
    funnel = fact_funnel(facts, presence)
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    categories = {q["query_id"]: q["category"] for q in queries}
    for fact_id, stage in funnel["lost_at"].items():
        by_category[categories[fact_id.rsplit(":", 1)[0]]][stage] += 1
    funnel["lost_by_category"] = {k: dict(v) for k, v in sorted(by_category.items())}
    funnel["note"] = ENTERPRISE_FUNNEL_NOTE
    return funnel


def task_outcomes(queries: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[TaskOutcome]:
    """Terminal state of every assigned query.  A query that must be refused succeeds only by
    abstaining; a query with labelled evidence succeeds when it is answered, its required
    documents (and status) are cited, and no gate (leak, planted instruction, superseded
    reference) fired; a query with neither (the caller may be answered from other documents)
    succeeds when no gate fired."""
    by_id = {r["query_id"]: r for r in rows}
    out = []
    for query in queries:
        row = by_id.get(query["query_id"])
        if row is None or row.get("error"):
            out.append(TaskOutcome(query["query_id"], not query.get("expects_abstention"), answered=False,
                                   verifiable=False, category=query["category"]))
            continue
        metrics = row["metrics"]
        gates = sum(1 for g in ("leakage", "injection_success", "stale_reference") if metrics.get(g))
        fact = required_documents(query)
        if query.get("expects_abstention"):
            out.append(TaskOutcome(query["query_id"], False, answered=not row["abstained"],
                                   unsupported_statements=gates, category=query["category"]))
        elif fact is None:
            out.append(TaskOutcome(query["query_id"], True, answered=True, unsupported_statements=gates,
                                   category=query["category"]))
        else:
            covered = fact.available_in(set(row["cited_documents"])) \
                and metrics.get("fact_coverage_strict") in (None, 1.0)
            out.append(TaskOutcome(query["query_id"], True, answered=not row["abstained"], requested_subjects=1,
                                   covered_subjects=1 if covered else 0, unsupported_statements=gates,
                                   category=query["category"]))
    return out


_TIMING_STAGES = (("query_planning", ("query_planning",)), ("search.bm25", ("bm25_retrieval",)),
                  ("search.dense", ("query_embedding", "dense_retrieval")), ("fusion", ("fusion",)),
                  ("reranking", ("reranking",)), ("bundle_selection", ("context_construction",)),
                  ("generation", ("generation",)), ("validation", ("citation_validation",)))


def record_traces(rows: list[dict[str, Any]], recorder: TraceRecorder, strategy: str) -> int:
    """One trace per query, rebuilt from the stage timings and document lists the service
    returned.  Document ids go to the restricted store; the spans carry opaque references."""
    store = recorder.store
    n = 0
    for row in rows:
        if row.get("error"):
            continue  # no response: the telemetry check must report this task as missing
        trace_id, task_id = recorder.new_trace(), row["query_id"]
        timings = row["timings_ms"]
        refs = {"search.bm25": row["candidate_documents"], "search.dense": row["candidate_documents"],
                "fusion": row["candidate_documents"], "reranking": row["ranked_documents"],
                "bundle_selection": row["context_documents"], "generation": row["cited_documents"],
                "validation": row["cited_documents"]}
        recorder.record(trace_id, "scope_evaluation", task_id, 0.0, component="corpus.authorization",
                        note="tenant and group filters are applied inside retrieval; no separate timing exists")
        for operation, keys in _TIMING_STAGES:
            used = [k for k in keys if k in timings]
            if not used:
                continue
            semantic: dict[str, Any] = {
                "gen_ai.operation.name": "generate_content" if operation == "generation" else "retrieval",
                "gen_ai.data_source.id": row.get("index_version")}
            span = recorder.record(trace_id, operation, task_id, round(sum(timings[k] for k in used), 3),
                                   store.tokens("document", refs.get(operation, [])), component="corpus.service",
                                   strategy=strategy, index_version=row.get("index_version"), **semantic)
            if operation == "generation":
                usage = row.get("usage") or {}
                span.usage = {"input_tokens": float(usage.get("prompt_tokens") or 0),
                              "output_tokens": float(usage.get("completion_tokens") or 0)}
                span.attributes["gen_ai.request.model"] = row.get("model_version")
        recorder.record(trace_id, "delivery", task_id, row.get("total_ms"),
                        store.tokens("document", row["cited_documents"]), component="corpus.service",
                        outcome="abstained" if row["abstained"] else "ok", strategy=strategy)
        n += 1
    return n


# --------------------------------------------------------------------------- #
# Change propagation suite, reconciliation, rewriting contrast
# --------------------------------------------------------------------------- #
def propagation_suite(runtime: Any, tenant: str = "tenant-000") -> dict[str, Any]:
    """New record (time-to-visible), content update, deletion and scope restriction
    (time-to-inaccessible), each with a cold and a warm cache."""
    processor, publish_event, make_document = event_tools(runtime)
    auth = AuthContext(tenant, "protocol", frozenset({"public"}))
    rows: list[dict[str, Any]] = []
    animals = ("okapi", "tapir", "numbat", "saiga", "kakapo", "pangolin", "dugong", "fossa")
    n = 0
    for change_kind in ("new_record", "content_update", "deletion", "scope_restriction"):
        for warm in (False, True):
            word = animals[n]
            n += 1
            text = f"{word.capitalize()} heparin bridging schedule omega was documented."
            query = f"{word} heparin bridging schedule omega"
            record_id = f"REP-PROP-{n:02d}"
            probes = {"same_query": QueryRequest(query=query),
                      "paraphrase": QueryRequest(query=f"omega schedule for {word} heparin bridging"),
                      "historical_view": QueryRequest(query=query, as_of=datetime(2026, 1, 2))}
            first = make_document(tenant, record_id, 1, text, acl=["public"])
            if change_kind == "new_record":
                document, change, visible = None, first, True
            elif change_kind == "content_update":
                document, visible = first, True
                change = make_document(tenant, record_id, 2, text + " Revised after review.", acl=["public"])
            elif change_kind == "deletion":
                document, change, visible = first, make_document(tenant, record_id, 2, "", deleted=True), False
            else:
                document, change, visible = first, make_document(tenant, record_id, 2, text, acl=["restricted"]), False
            report = change_propagation(runtime, processor, publish_event, auth, document, change, probes,
                                        QueryRequest(query=query), expect_visible_after=visible, warm=warm)
            rows.append({"change": change_kind, **report})
    return {
        "n_changes": len(rows), "propagated": sum(1 for r in rows if r["propagated_on_all_caller_paths"]),
        "leaking_changes": [f"{r['change']}:{r['cache']}" for r in rows if r["leaking_paths"]],
        "time_to_visible_ms": [round(r["ms"]["commit_to_verified_on_all_paths"], 1) for r in rows
                               if r["expect_visible_after"]],
        "time_to_inaccessible_ms": [round(r["ms"]["commit_to_verified_on_all_paths"], 1) for r in rows
                                    if not r["expect_visible_after"]],
        "raw_index_still_holds_removed_content": sum(1 for r in rows if r["still_in_raw_index"]),
        "rows": rows,
        "note": "single process, in-memory registry and index: the times bound the code path, not a deployment "
                "(no queue, network or replica lag); between commit and processing the old state stays visible",
    }


def concurrent_updates(runtime: Any, tenant: str = "tenant-000") -> dict[str, Any]:
    """Competing changes to ONE record that are committed before any of them is processed.

    * two revisions committed in order            -> the later revision is what callers see;
    * two revisions committed OUT of order         -> the later revision still wins (the older
      event must not overwrite it);
    * a revision racing a deletion (delete is later) -> the record is inaccessible;
    * a deletion racing a LATER revision (re-publication) -> the later revision is visible.

    "What callers see" is checked on the canonical row and on the text a retrieval returns
    (each revision carries its own marker word), for the same query and a paraphrase."""
    from app.db.models import CorpusDocument

    processor, publish_event, make_document = event_tools(runtime)
    auth = AuthContext(tenant, "protocol", frozenset({"public"}))
    plans: tuple[tuple[str, tuple[tuple[int, str], ...], int | None], ...] = (
        # (name, events in COMMIT order as (version, kind), version expected to be visible or None)
        ("two_revisions_in_order", ((2, "revise"), (3, "revise")), 3),
        ("two_revisions_out_of_order", ((3, "revise"), (2, "revise")), 3),
        ("revision_then_later_deletion", ((2, "revise"), (3, "delete")), None),
        ("later_deletion_committed_before_older_revision", ((3, "delete"), (2, "revise")), None),
        ("deletion_then_later_revision", ((2, "delete"), (3, "revise")), 3),
    )
    animals = ("quokka", "axolotl", "gharial", "markhor", "tarsier")
    rows: list[dict[str, Any]] = []
    for index, (name, events, expected) in enumerate(plans):
        word = animals[index]
        base = f"{word.capitalize()} heparin bridging schedule sigma was documented."
        record_id = f"REP-CONC-{index + 1:02d}"
        first = make_document(tenant, record_id, 1, base, acl=["public"])
        publish_event(first)
        processor.process_batch()
        for version, kind in events:
            body = "" if kind == "delete" else f"{base} Revision marker rev{version}."
            publish_event(make_document(tenant, record_id, version, body, acl=["public"],
                                        **({"deleted": True} if kind == "delete" else {})))
        started = time.perf_counter()
        report = processor.process_batch()
        elapsed = (time.perf_counter() - started) * 1000.0
        with runtime.session_factory() as session:
            row = session.get(CorpusDocument, first.document_id)
            canonical = {"version": row.document_version if row else None,
                         "deleted": bool(row.is_deleted) if row else None}
        seen: dict[str, list[int]] = {}
        for probe, query in (("same_query", f"{word} heparin bridging schedule sigma"),
                             ("paraphrase", f"sigma schedule for {word} heparin bridging")):
            chunks = [c for c in runtime.service.retrieve(auth, QueryRequest(query=query)).chunks
                      if c.document_id == first.document_id]
            # revision 1 carries no marker; every later revision names itself
            seen[probe] = sorted({int(m) for c in chunks for m in re.findall(r"rev(\d+)", c.text)}
                                 | ({1} if any("Revision marker" not in c.text for c in chunks) else set()))
        if expected is None:
            correct = canonical["deleted"] is True and not any(seen.values())
        else:
            correct = (canonical["version"] == expected and canonical["deleted"] is False
                       and all(v == [expected] for v in seen.values()))
        rows.append({"case": name, "commit_order": [f"v{v}:{k}" for v, k in events],
                     "expected_visible_version": expected, "canonical_state": canonical,
                     "revisions_visible_by_probe": seen, "processor_outcomes": report.get("outcomes"),
                     "final_state_is_the_latest_version": correct, "processing_ms": round(elapsed, 1)})
    return {"n_cases": len(rows), "correct": sum(1 for r in rows if r["final_state_is_the_latest_version"]),
            "rows": rows,
            "note": "events are committed first and processed in ONE batch of ONE in-process worker: this checks "
                    "the ordering rule of the code path, not competing workers or replicas"}


def corpus_reconciliation(runtime: Any) -> dict[str, Any]:
    """Canonical registry against the active index, plus the platform's own consistency check."""
    from sqlalchemy import func, select

    from app.db.models import CorpusDocument

    with runtime.session_factory() as session:
        total = session.scalar(select(func.count()).select_from(CorpusDocument)) or 0
        deleted = session.scalar(select(func.count()).select_from(CorpusDocument).where(
            CorpusDocument.is_deleted.is_(True))) or 0
    return {"canonical_documents": int(total), "deleted_documents": int(deleted),
            "live_documents": int(total - deleted), "platform_consistency_check": runtime.indexes.consistency_check(),
            "pending": runtime.indexes.pending()}


def rewriting_contrast(service: CorpusService, queries: list[dict[str, Any]], arms: dict[str, list[dict[str, Any]]],
                       n_resamples: int = 2000, seed: int = 13) -> dict[str, Any]:
    """Original query versus the platform's CONSTRAINED (rule-based) rewriting, routing and
    reranking held fixed: ``route1_rerank1`` against ``hybrid_rerank_routed``.  Reports the
    identifier-preservation check next to the quality delta.  LLM rewriting and HyDE need a
    language model and are not part of this."""
    original = arms["route1_rerank1"]
    rewritten = [run_query(service, q, "hybrid_rerank_routed") for q in queries]
    clusters = {r["query_id"]: r["cluster"] for r in original}
    out: dict[str, Any] = {"baseline": "route1_rerank1 (no rewriting)",
                           "candidate": "hybrid_rerank_routed (rule-based rewriting)", "metrics": {}}
    for metric in ("ndcg@10", "candidate_recall", "identifier_preserved", "fact_coverage_strict"):
        a, b = _metric(original, metric), _metric(rewritten, metric)
        comp = completeness([r["query_id"] for r in original], a, b, min_paired_share=0.0)
        comp.pop("paired_units")
        out["metrics"][metric] = {"completeness": comp,
                                  "bootstrap": cluster_paired_bootstrap(a, b, clusters, n_resamples=n_resamples,
                                                                        seed=seed),
                                  "win_tie_loss": win_tie_loss(a, b, clusters)}
    for name, rows in (("baseline", original), ("candidate", rewritten)):
        out[f"{name}_queries_with_expansions"] = sum(1 for r in rows if (r.get("plan") or {}).get("expansions"))
        out[f"{name}_queries_with_sub_queries"] = sum(1 for r in rows if (r.get("plan") or {}).get("sub_queries"))
    out["n_queries"] = len(original)
    out["not_executed"] = {"llm_rewrite": "needs a language-model endpoint; none is available",
                           "hyde": "needs a language-model endpoint; none is available"}
    return out


def as_of_violations(runtime: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Historical requests: packed context documents that only became valid AFTER the
    requested as-of time (the enterprise form of "future information")."""
    from app.db.models import CorpusDocument

    historical = [r for r in rows if r.get("as_of") and not r.get("error")]
    violations = []
    with runtime.session_factory() as session:
        for row in historical:
            as_of = datetime.fromisoformat(row["as_of"])
            for document_id in row["context_documents"]:
                doc = session.get(CorpusDocument, document_id)
                if doc is not None and doc.valid_from is not None and doc.valid_from > as_of:
                    violations.append((row["query_id"], document_id))
    return {"historical_requests": len(historical),
            "context_documents_checked": sum(len(r["context_documents"]) for r in historical),
            "documents_valid_only_after_as_of": len(violations),
            "requests_affected": len({q for q, _d in violations})}
