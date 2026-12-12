"""Observation of the patient-track pipeline at its stage boundaries (design section 2).

``ObservedRetrievalService`` is a thin subclass that records which documents and cases
survived each retrieval stage; it changes no ranking decision.  ``trace_patient_request``
runs one research request (scope -> retrieval -> bundle -> generation -> validation ->
delivery), keeps the raw model answer next to the delivered one and writes one span per
boundary with tokenised evidence references, so a reviewer can find the first loss.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from app.core.config import RetrievalRecipe
from app.core.security import AccessPolicy
from app.evaluation.protocol.trace import TraceRecorder
from app.rag.evidence import EvidenceBundle
from app.rag.generators import Generator
from app.rag.pipeline import RagPipeline, scope_guard
from app.ranking.aggregation import CaseCandidate, RetrievedDocument
from app.retrieval.service import RetrievalService
from app.schemas.rag import RagAnswer, RagRequest
from app.schemas.search import SearchRequest, SearchResponse


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


@dataclass
class StageBoundaries:
    """Identifiers that survived each retrieval boundary, in the order actually produced."""

    branch_documents: dict[str, list[tuple[str, str]]] = field(default_factory=dict)  # branch -> [(case, source)]
    # branch -> [(document id, source id, chunk index)]: the SAME passage found by two branches
    # can only be merged by document-level fusion when both carry the same document id
    branch_passages: dict[str, list[tuple[str, str, int]]] = field(default_factory=dict)
    fused: list[tuple[str, str]] = field(default_factory=list)
    reranked: list[tuple[str, str]] = field(default_factory=list)
    aggregated_cases: list[str] = field(default_factory=list)
    ranked_cases: list[str] = field(default_factory=list)
    delivered_cases: list[str] = field(default_factory=list)

    def branch_cases(self, branch: str) -> list[str]:
        return _unique([case for case, _source in self.branch_documents.get(branch, [])])

    def shared_passages(self) -> dict[str, int]:
        """Passages (source record, chunk) found by EVERY branch, and how many of them the
        branches hold under one common document id (only those can be merged by fusion)."""
        if len(self.branch_passages) < 2:
            return {"passages_found_by_all_branches": 0, "of_which_share_one_document_id": 0}
        passages = [{(s, c) for _d, s, c in docs} for docs in self.branch_passages.values()]
        shared = set.intersection(*passages)
        ids = [{(s, c): d for d, s, c in docs} for docs in self.branch_passages.values()]
        same_id = sum(1 for key in shared if len({m[key] for m in ids}) == 1)
        return {"passages_found_by_all_branches": len(shared), "of_which_share_one_document_id": same_id}

    def union_cases(self) -> list[str]:
        return _unique([case for docs in self.branch_documents.values() for case, _source in docs])

    def stage_cases(self) -> dict[str, list[str]]:
        return {"candidates": self.union_cases() or self.ranked_cases,
                "fused": _unique([c for c, _ in self.fused]),
                "reranked": _unique([c for c, _ in self.reranked]),
                "aggregated": list(self.aggregated_cases), "ranked": list(self.ranked_cases),
                "delivered": list(self.delivered_cases)}


class ObservedRetrievalService(RetrievalService):
    """Records stage boundaries of the last ``search`` call.  Evaluation use only (not
    thread-safe); the ranking itself is produced by the unmodified parent class."""

    last: StageBoundaries

    @classmethod
    def wrap(cls, service: RetrievalService) -> ObservedRetrievalService:
        observed = cls.__new__(cls)
        observed.__dict__.update(service.__dict__)
        observed.last = StageBoundaries()
        return observed

    def search(self, request: SearchRequest, policy: AccessPolicy, recipe: RetrievalRecipe | None = None,
               query_id: str | None = None) -> SearchResponse:
        self.last = StageBoundaries()
        response = super().search(request, policy, recipe, query_id)
        self.last.delivered_cases = [r.case_id for r in response.results]
        return response

    def _fuse_documents(self, state: Any, branch_docs: dict[str, list[RetrievedDocument]]) -> list[RetrievedDocument]:
        self.last.branch_documents = {name: [(d.case_id, d.source_id) for d in docs]
                                      for name, docs in branch_docs.items()}
        self.last.branch_passages = {name: [(d.document_id, d.source_id, d.chunk_index) for d in docs]
                                     for name, docs in branch_docs.items()}
        fused = super()._fuse_documents(state, branch_docs)
        self.last.fused = [(d.case_id, d.source_id) for d in fused]
        return fused

    def _rerank(self, state: Any, documents: list[RetrievedDocument]) -> list[RetrievedDocument]:
        reranked = super()._rerank(state, documents)
        self.last.reranked = [(d.case_id, d.source_id) for d in reranked]
        return reranked

    def _rank_cases(self, state: Any, features: Any, candidates: list[CaseCandidate]
                    ) -> list[tuple[str, float | None, str]]:
        self.last.aggregated_cases = [c.case_id for c in candidates]
        ranked = super()._rank_cases(state, features, candidates)
        self.last.ranked_cases = [case_id for case_id, _score, _type in ranked]
        return ranked


class _CapturingGenerator(Generator):
    """Keeps a copy of the raw answer exactly as the generator returned it (before citation
    verification and post-processing), so raw and delivered answers can be compared."""

    def __init__(self, inner: Generator) -> None:
        super().__init__(inner.config)
        self.inner = inner
        self.raw: RagAnswer | None = None

    def generate(self, bundle: EvidenceBundle) -> RagAnswer:
        answer = self.inner.generate(bundle)
        self.raw = copy.deepcopy(answer)
        return answer


@dataclass
class TracedRequest:
    task_id: str
    trace_id: str
    response: SearchResponse | None
    boundaries: StageBoundaries
    bundle: EvidenceBundle | None
    raw_answer: RagAnswer | None
    answer: RagAnswer
    scope_reasons: list[str]

    @property
    def abstained(self) -> bool:
        return self.answer.status == "insufficient_evidence"


_LATENCY_STAGES = (  # span operation -> StageTimer keys of the retrieval service
    ("query_representation", ("query_parsing", "query_representation", "filter_construction", "eligibility")),
    ("search.bm25", ("bm25",)), ("search.dense", ("query_embedding", "vector_search")),
    ("search.structured", ("structured_retrieval", "laboratory_similarity", "image_similarity")),
    ("fusion", ("fusion",)), ("reranking", ("reranking",)), ("case_aggregation", ("aggregation",)),
    ("case_ranking", ("multimodal_fusion", "result_assembly")),
)


def trace_patient_request(rag: RagPipeline, observed: ObservedRetrievalService, request: RagRequest,
                          policy: AccessPolicy, recorder: TraceRecorder, task_id: str,
                          recipe: RetrievalRecipe | None = None) -> TracedRequest:
    """Run one request through the real pipeline and record a span per stage boundary."""
    store, trace_id = recorder.store, recorder.new_trace()

    def refs(cases: list[str], records: list[str] | None = None) -> list[str]:
        return store.tokens("case", cases) + store.tokens("record", records or [])

    started = time.perf_counter()
    reasons = scope_guard(request.question)
    recorder.record(trace_id, "scope_evaluation", task_id, round((time.perf_counter() - started) * 1000.0, 3),
                    component="rag.scope_guard",
                    outcome="abstained" if reasons else "ok", allowed_scopes=len(policy.allowed_scopes),
                    out_of_scope_rules=len(reasons))
    response: SearchResponse | None = None
    boundaries = StageBoundaries()
    if not reasons and request.search is not None:
        response = observed.search(request.search, policy, recipe)
        boundaries = observed.last
        latency = response.latency_ms
        stage_refs: dict[str, list[str]] = {
            "query_representation": refs([request.search.case_id] if request.search.case_id else []),
            "search.bm25": refs(boundaries.branch_cases("bm25"),
                                _unique([s for _c, s in boundaries.branch_documents.get("bm25", [])])),
            "search.dense": refs(boundaries.branch_cases("dense"),
                                 _unique([s for _c, s in boundaries.branch_documents.get("dense", [])])),
            "fusion": refs(_unique([c for c, _ in boundaries.fused]), _unique([s for _, s in boundaries.fused])),
            "reranking": refs(_unique([c for c, _ in boundaries.reranked]),
                              _unique([s for _, s in boundaries.reranked])),
            "case_aggregation": refs(boundaries.aggregated_cases),
            "case_ranking": refs(boundaries.delivered_cases,
                                 _unique([e.source_id for r in response.results for e in r.evidence])),
        }
        for operation, keys in _LATENCY_STAGES:
            used = [k for k in keys if k in latency]
            if not used and operation not in ("query_representation", "case_ranking"):
                continue  # this recipe has no such stage
            semantic: dict[str, Any] = {"gen_ai.operation.name": "retrieval",
                                        "gen_ai.data_source.id": response.recipe_id}
            recorder.record(trace_id, operation, task_id, round(sum(latency[k] for k in used), 3),
                            stage_refs.get(operation, []), component="retrieval", recipe_id=response.recipe_id,
                            recipe_hash=response.recipe_hash, **semantic,
                            n_refs=len(stage_refs.get(operation, [])),
                            eligible_cases=response.total_eligible_cases)

    key = request.generation_key or rag.config.generation.key
    capture = _CapturingGenerator(rag.generator(request.generation_key))
    rag._generators[key] = capture
    try:
        answer = rag.answer(request, policy, search_response=response)
    finally:
        rag._generators[key] = capture.inner
    bundle = None
    if not reasons and (response is None or response.results):
        bundle = rag.build_bundle(request, policy, response)
    meta = answer.generation_metadata
    stage_ms = meta.get("latency_ms") or {}
    if bundle is not None:
        recorder.record(trace_id, "bundle_selection", task_id, stage_ms.get("context_assembly"),
                        refs(bundle.all_case_ids, [i.record_id for i in bundle.items]), component="rag.evidence",
                        context_tokens=bundle.token_count, truncated=bundle.truncated, items=len(bundle.items))
    raw = capture.raw
    if raw is not None and bundle is not None:
        sources = bundle.by_source_id()
        cited = _unique([sources[s].record_id for c in raw.claims() for s in c.citations if s in sources])
        generation: dict[str, Any] = {
            "gen_ai.operation.name": "generate_content",
            "gen_ai.provider.name": str(meta.get("backend") or capture.config.backend),
            "gen_ai.request.model": str(meta.get("model") or capture.config.model)}
        span = recorder.record(trace_id, "generation", task_id, stage_ms.get("generation"),
                               refs(_unique([sources[s].case_id for c in raw.claims() for s in c.citations
                                             if s in sources]), cited),
                               component="rag.generator", claims=len(raw.claims()), **generation)
        span.usage = {"input_tokens": float(meta.get("input_tokens") or 0),
                      "output_tokens": float(meta.get("output_tokens") or 0)}
    delivered_records = _unique([c.record_id for c in answer.citations])
    delivered_cases = _unique([c.case_id for c in answer.citations])
    report = meta.get("citation_report") or {}
    if raw is not None:
        recorder.record(trace_id, "validation", task_id, stage_ms.get("citation_verification"),
                        refs(delivered_cases, delivered_records), component="rag.citations",
                        outcome="ok" if report.get("all_citations_valid", True) else "error",
                        citations_checked=report.get("citations_checked", 0),
                        invalid_citations=len(report.get("invalid_citations") or []),
                        removed_claims=report.get("removed_claims", 0))
    recorder.record(trace_id, "delivery", task_id, (stage_ms.get("total") if isinstance(stage_ms, dict) else None),
                    refs(delivered_cases, delivered_records), component="rag.pipeline",
                    outcome="abstained" if answer.status == "insufficient_evidence" else "ok",
                    claims=len(answer.claims()), parse_error=bool(meta.get("parse_error")),
                    abstained_before_generation=bool(meta.get("abstained_before_generation")))
    return TracedRequest(task_id, trace_id, response, boundaries, bundle, raw, answer, reasons)
