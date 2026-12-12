"""Auditable request traces, the common event contract and run manifests (design sections 2, 11).

Spans use OpenTelemetry-GenAI attribute names (``gen_ai.*``) for model and retrieval
operations plus ``inspect_rag.*`` application attributes.  The recorder works without any
OpenTelemetry backend: spans are kept in memory and can be written as JSON Lines; when the
OpenTelemetry SDK is installed ``export_to_otel`` replays them into a real tracer.

Span attributes hold bounded labels, counts, versions and *tokenised* evidence references
only.  Raw identifiers live in a ``RestrictedEvidenceStore`` that stays inside the research
environment; a trace link is never a payload link.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.hashing import stable_hash


# Attribute names follow the OpenTelemetry GenAI semantic conventions.  The conventions are
# still evolving: the version a deployment adopts must be pinned in the run manifest.
def _semconv_version() -> str:
    try:
        from importlib.metadata import version

        return version("opentelemetry-semantic-conventions")
    except Exception:  # package absent: the attribute names are still the ones listed below
        return "not installed: attribute names only"


SEMCONV = {
    "conventions": "opentelemetry-semantic-conventions (GenAI attributes, status: development)",
    "pinned_version": _semconv_version(),  # the installed package version, recorded in every run manifest
    "attributes_used": ["gen_ai.operation.name", "gen_ai.provider.name", "gen_ai.request.model",
                        "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
                        "gen_ai.data_source.id"],
}

# One research request of the patient track, in causal order.  ``mandatory`` stages must
# produce a span in every answered trace; the others depend on the recipe.
PATIENT_STAGES: tuple[tuple[str, bool], ...] = (
    ("scope_evaluation", True), ("query_representation", True), ("search.bm25", False), ("search.dense", False),
    ("search.structured", False), ("fusion", False), ("reranking", False), ("case_aggregation", False),
    ("case_ranking", True), ("bundle_selection", True), ("generation", True), ("validation", True),
    ("delivery", True),
)
ENTERPRISE_STAGES: tuple[tuple[str, bool], ...] = (
    ("scope_evaluation", True), ("query_planning", True), ("search.bm25", False), ("search.dense", False),
    ("fusion", False), ("reranking", False), ("bundle_selection", True), ("generation", True),
    ("validation", True), ("delivery", True),
)

STAGES_SKIPPED_BY_ABSTENTION = ("query_representation", "query_planning", "case_ranking", "bundle_selection",
                                "generation", "validation")

# Common event contract (design section 11).  Every span/event must carry these; the span id
# is the event id.  ``error_class`` is required when the outcome is an error; usage and
# evidence references may legitimately be empty (a stage without tokens or evidence).
REQUIRED_FIELDS = ("event_type", "component", "occurred_at", "ingested_at", "outcome", "duration_ms",
                   "trace_id", "span_id", "operation", "operation_id", "attempt", "task_id",
                   "sampling_probability")
ID_FIELDS = ("event_id", "trace_id", "span_id", "parent_span_id", "operation_id", "attempt", "turn_id",
             "conversation_id", "task_id", "session_id")
VERSION_FIELDS = ("model", "prompt", "retriever", "corpus", "tool_contract", "dataset", "evaluator", "parser",
                  "rubric", "policy")


class RestrictedEvidenceStore:
    """Token -> raw identifier.  Tokens go into spans; the mapping never leaves the research
    environment (it is written under the scope-restricted artifact directory only).

    Data controls of the design: a lookup needs an AUTHORIZED principal and every attempt is
    audited (granted or not); ``forget`` propagates the deletion of a record to the mapping, so
    derived review material that still carries the token can no longer be resolved."""

    def __init__(self, salt: str | None = None, authorized: frozenset[str] | set[str] | None = None) -> None:
        self.salt = salt or uuid.uuid4().hex
        self.authorized = frozenset(authorized or ())
        self.access_log: list[dict[str, Any]] = []
        self._raw: dict[str, str] = {}

    def token(self, kind: str, raw_id: str) -> str:
        digest = hashlib.sha256(f"{self.salt}:{kind}:{raw_id}".encode()).hexdigest()[:16]
        token = f"{kind}:{digest}"
        self._raw[token] = raw_id
        return token

    def tokens(self, kind: str, raw_ids: list[str]) -> list[str]:
        return [self.token(kind, r) for r in raw_ids]

    def resolve(self, token: str, principal: str | None = None, purpose: str = "") -> str | None:
        """The raw identifier behind ``token`` for an authorized principal, else ``None``.
        Authorization is checked on EACH lookup and each attempt is written to the access log
        (which holds the token, never the raw identifier)."""
        granted = principal is not None and principal in self.authorized
        found = granted and token in self._raw
        self.access_log.append({"at": time.time(), "principal": principal, "token": token, "purpose": purpose,
                                "granted": granted, "found": found})
        return self._raw[token] if found else None

    def forget(self, raw_id: str) -> list[str]:
        """Deletion propagation: drop every token of a deleted record.  Returns the tokens that
        no longer resolve, so that spans and review items carrying them can be purged
        (``purge_evidence``)."""
        gone = sorted(t for t, raw in self._raw.items() if raw == raw_id)
        for token in gone:
            del self._raw[token]
        return gone

    def raw_identifiers(self) -> set[str]:
        """For privacy scans inside the restricted environment only."""
        return set(self._raw.values())

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"salt": self.salt, "tokens": self._raw}, indent=2, sort_keys=True),
                        encoding="utf-8")


@dataclass
class SpanEvent:
    name: str
    occurred_at: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    operation: str  # stage name, e.g. "search.bm25"
    component: str
    task_id: str
    attempt: int = 1
    operation_id: str = ""
    turn_id: str | None = None
    conversation_id: str | None = None
    session_id: str | None = None
    event_type: str = "span"
    occurred_at: float = 0.0  # epoch seconds
    ingested_at: float | None = None
    duration_ms: float | None = None
    outcome: str = "ok"  # ok | error | abstained | skipped
    error_class: str | None = None
    usage: dict[str, float] = field(default_factory=dict)
    evidence_refs: list[str] = field(default_factory=list)  # tokens that SURVIVED this boundary, in order
    sampling_probability: float = 1.0
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class TraceRecorder:
    """Collects the spans of evaluation requests.  One trace per request; one task may span
    several traces (turns) and is linked through ``task_id``."""

    def __init__(self, store: RestrictedEvidenceStore | None = None, versions: dict[str, str] | None = None) -> None:
        self.store = store or RestrictedEvidenceStore()
        self.versions = dict(versions or {})
        self.spans: list[Span] = []
        self._stack: list[Span] = []

    def new_trace(self) -> str:
        return uuid.uuid4().hex

    @contextmanager
    def span(self, trace_id: str, operation: str, task_id: str, component: str = "application",
             attempt: int = 1, **attributes: Any) -> Iterator[Span]:
        parent = self._stack[-1].span_id if self._stack and self._stack[-1].trace_id == trace_id else None
        span = Span(trace_id=trace_id, span_id=uuid.uuid4().hex[:16], parent_span_id=parent, operation=operation,
                    component=component, task_id=task_id, attempt=attempt,
                    operation_id=stable_hash([trace_id, operation], 16), occurred_at=time.time(),
                    attributes=dict(attributes))
        started = time.perf_counter()
        self._stack.append(span)
        try:
            yield span
        except Exception as exc:
            span.outcome, span.error_class = "error", type(exc).__name__
            raise
        finally:
            self._stack.pop()
            if span.duration_ms is None:
                span.duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            span.ingested_at = time.time()
            self.spans.append(span)

    def record(self, trace_id: str, operation: str, task_id: str, duration_ms: float | None,
               evidence_refs: list[str] | None = None, component: str = "application", outcome: str = "ok",
               parent_span_id: str | None = None, attempt: int = 1, **attributes: Any) -> Span:
        """Record a stage that was timed elsewhere (e.g. by the service's own ``StageTimer``)."""
        now = time.time()
        span = Span(trace_id=trace_id, span_id=uuid.uuid4().hex[:16], parent_span_id=parent_span_id,
                    operation=operation, component=component, task_id=task_id, attempt=attempt,
                    operation_id=stable_hash([trace_id, operation], 16), occurred_at=now, ingested_at=now,
                    duration_ms=duration_ms, outcome=outcome, evidence_refs=list(evidence_refs or []),
                    attributes=dict(attributes))
        self.spans.append(span)
        return span

    def by_trace(self) -> dict[str, list[Span]]:
        out: dict[str, list[Span]] = {}
        for span in self.spans:
            out.setdefault(span.trace_id, []).append(span)
        return out

    def export_jsonl(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for span in self.spans:
                fh.write(json.dumps({**span.as_dict(), "versions": self.versions}, sort_keys=True, default=str) + "\n")
        return len(self.spans)


def load_spans(path: Path) -> list[Span]:
    spans: list[Span] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row.pop("versions", None)
        row["events"] = [SpanEvent(**e) for e in row.get("events") or []]
        spans.append(Span(**row))
    return spans


def export_to_otel(spans: list[Span], tracer: Any) -> int:
    """Replay recorded spans into an OpenTelemetry tracer (parent links kept through context).

    Attributes are restricted to scalars; evidence tokens are exported as a string array, raw
    identifiers never are.  Returns the number of spans emitted."""
    from opentelemetry import trace as otel_trace

    emitted = 0
    for _trace_id, group in _group(spans).items():
        root = next((s for s in group if s.parent_span_id is None), group[0])
        start = int(min(s.occurred_at for s in group) * 1e9)
        with tracer.start_as_current_span(f"inspect_rag.{root.operation}", start_time=start) as parent:
            _set_attributes(parent, root)
            emitted += 1
            ctx = otel_trace.set_span_in_context(parent)
            for span in group:
                if span is root:
                    continue
                begin = int(span.occurred_at * 1e9)
                child = tracer.start_span(f"inspect_rag.{span.operation}", context=ctx, start_time=begin)
                _set_attributes(child, span)
                child.end(end_time=begin + int((span.duration_ms or 0.0) * 1e6))
                emitted += 1
    return emitted


def _set_attributes(otel_span: Any, span: Span) -> None:
    otel_span.set_attribute("gen_ai.operation.name", span.operation)
    otel_span.set_attribute("inspect_rag.task_id", span.task_id)
    otel_span.set_attribute("inspect_rag.trace_id", span.trace_id)
    otel_span.set_attribute("inspect_rag.outcome", span.outcome)
    otel_span.set_attribute("inspect_rag.attempt", span.attempt)
    otel_span.set_attribute("inspect_rag.evidence_refs", list(span.evidence_refs))
    for key, value in span.attributes.items():
        if isinstance(value, (str, int, float, bool)):
            otel_span.set_attribute(key if key.startswith("gen_ai.") else f"inspect_rag.{key}", value)
    for key, value in span.usage.items():
        otel_span.set_attribute(f"gen_ai.usage.{key}", value)


def _group(spans: list[Span]) -> dict[str, list[Span]]:
    out: dict[str, list[Span]] = {}
    for span in spans:
        out.setdefault(span.trace_id, []).append(span)
    return out


# --------------------------------------------------------------------------- #
# Telemetry quality (design sections 3 and 11)
# --------------------------------------------------------------------------- #
def telemetry_quality(spans: list[Span], stages: tuple[tuple[str, bool], ...],
                      assigned_task_ids: list[str] | None = None,
                      terminal_operation: str = "delivery") -> dict[str, Any]:
    """Reconcile recorded spans with what should exist.

    * missing mandatory spans — per trace, the mandatory stages that produced no span;
    * orphan spans — a parent id that does not exist in the same trace;
    * duplicate events — the same (trace, operation, attempt) recorded twice;
    * schema completeness — share of required fields present over all spans;
    * coverage — assigned tasks that reached a terminal ``delivery`` event.

    A trace with a missing mandatory span is an EVALUATION failure (the evidence is not
    reconstructable), reported separately from product failures.
    """
    traces = _group(spans)
    mandatory = [name for name, required in stages if required]
    missing: dict[str, list[str]] = {}
    orphans: list[str] = []
    duplicates: list[dict[str, Any]] = []
    present = total = n_abstained = 0
    for trace_id, group in traces.items():
        operations = {s.operation for s in group}
        abstained = any(s.operation == terminal_operation and s.outcome == "abstained" for s in group)
        n_abstained += int(abstained)
        # a request that ended in a justified abstention legitimately skips the later stages
        gaps = [name for name in mandatory if name not in operations
                and not (abstained and name in STAGES_SKIPPED_BY_ABSTENTION)]
        if gaps:
            missing[trace_id] = gaps
        ids = {s.span_id for s in group}
        orphans.extend(s.span_id for s in group if s.parent_span_id and s.parent_span_id not in ids)
        counts = Counter((s.operation, s.attempt) for s in group)
        duplicates.extend({"trace_id": trace_id, "operation": op, "attempt": attempt, "count": n}
                          for (op, attempt), n in counts.items() if n > 1)
        for span in group:
            row = span.as_dict()
            for name in REQUIRED_FIELDS:
                total += 1
                present += int(row.get(name) not in (None, ""))
            if span.outcome == "error":  # conditional field of the contract
                total += 1
                present += int(bool(span.error_class))
    # ambiguous joins: one span id used twice, or one task recorded under several traces at the
    # same attempt (which trace is THE trace of the task?)
    span_ids = Counter(s.span_id for s in spans)
    task_traces: dict[tuple[str, int], set[str]] = {}
    for s in spans:
        if s.operation == terminal_operation:
            task_traces.setdefault((s.task_id, s.attempt), set()).add(s.trace_id)
    ambiguous = ([{"span_id": i, "count": n} for i, n in sorted(span_ids.items()) if n > 1]
                 + [{"task_id": t, "attempt": a, "traces": len(ts)} for (t, a), ts in sorted(task_traces.items())
                    if len(ts) > 1])
    attempts: dict[tuple[str, str], int] = {}
    for s in spans:  # a logical operation = one operation of one trace, however often attempted
        key = (s.trace_id, s.operation)
        attempts[key] = max(attempts.get(key, 1), s.attempt)
    logical = set(attempts)
    retries = sum(n - 1 for n in attempts.values())
    terminal_tasks = {s.task_id for s in spans if s.operation == terminal_operation}
    assigned = list(assigned_task_ids) if assigned_task_ids is not None else sorted({s.task_id for s in spans})
    unreconciled = sorted(t for t in assigned if t not in terminal_tasks)
    delays = sorted((s.ingested_at - s.occurred_at) * 1000.0 for s in spans if s.ingested_at is not None)
    return {
        "n_spans": len(spans), "n_traces": len(traces), "n_assigned_tasks": len(assigned),
        "tasks_with_terminal_event": len([t for t in assigned if t in terminal_tasks]),
        "tasks_without_terminal_event": unreconciled,
        "trace_coverage": (len(assigned) - len(unreconciled)) / len(assigned) if assigned else None,
        "traces_missing_mandatory_spans": missing,
        "abstained_traces": n_abstained,
        "orphan_spans": orphans,
        "duplicate_events": duplicates,
        "ambiguous_joins": ambiguous,
        "logical_operations": len(logical),
        "retries": retries,
        "retries_per_logical_operation": (retries / len(logical)) if logical else None,
        "schema_completeness": present / total if total else None,
        "ingestion_delay_ms_p95": delays[min(len(delays) - 1, int(0.95 * len(delays)))] if delays else None,
        "reconstructable": not missing and not orphans and not duplicates and not unreconciled and not ambiguous,
    }


def _percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile of a sorted list."""
    return values[min(len(values) - 1, max(0, int(q * len(values) + 0.999999) - 1))] if values else None


def operations_summary(spans: list[Span], terminal_operation: str = "delivery") -> dict[str, Any]:
    """Single-request operations measures read from the traces (design section 11, operations).

    One request = one trace; its end-to-end time is the duration of the terminal span.  These
    are single-request numbers of an in-process run — never a throughput or saturation result.
    A measure the system cannot produce is reported as ``None`` with the reason."""
    terminal = [s for s in spans if s.operation == terminal_operation]
    times = sorted(float(s.duration_ms) for s in terminal if s.duration_ms is not None)
    traces = _group(spans)
    errors = sum(1 for group in traces.values() if any(s.outcome == "error" for s in group))
    tokens_in = sum(s.usage.get("input_tokens", 0.0) for s in spans)
    tokens_out = sum(s.usage.get("output_tokens", 0.0) for s in spans)
    return {
        "n_requests": len(traces), "n_with_end_to_end_time": len(times),
        "end_to_end_ms": {"p50": _percentile(times, 0.50), "p95": _percentile(times, 0.95),
                          "p99": _percentile(times, 0.99)},
        "requests_with_an_error_span": errors,
        "abstained": sum(1 for s in terminal if s.outcome == "abstained"),
        "tokens_in": tokens_in, "tokens_out": tokens_out,
        "context_tokens_per_request": (tokens_in / len(traces)) if traces else None,
        "not_measured": {
            "time_to_first_token": "no streaming path was exercised",
            "requests_and_tokens_per_second": "single requests in one process; no load was applied",
            "queue_depth": "no queue exists in the in-process harness",
            "timeouts_and_fallbacks": "no timeout or fallback path was triggered or instrumented",
            "cost_per_request": "the extractive generators have no model cost; no price is declared",
        },
        "scope": "single requests, one process, one machine",
    }


# --------------------------------------------------------------------------- #
# Collection stage (design section 11, responsibility 2)
# --------------------------------------------------------------------------- #
SENSITIVE_ATTRIBUTE_KEYS = ("query", "query_text", "question", "text", "content", "patient_id", "case_id",
                            "document_id", "record_id", "user", "user_id", "email")


def collect(spans: list[Span], raw_identifiers: set[str] | None = None,
            sensitive_keys: tuple[str, ...] = SENSITIVE_ATTRIBUTE_KEYS) -> dict[str, Any]:
    """What a collector does before a span may leave the application: validate the required
    fields, redact sensitive attributes, record the sampling decision and route.

    * a span that lacks a required field is REJECTED (kept out of the approved stream, counted);
    * an attribute whose key is sensitive, or whose value contains a raw identifier, is
      replaced by ``"[redacted]"`` — the span itself is kept;
    * an evidence reference that is not an opaque token (``kind:digest``) is treated as a raw
      identifier and redacted.

    Returns the approved spans (copies; the input is not modified) and the counts."""
    raw = {r for r in (raw_identifiers or set()) if r}
    approved: list[Span] = []
    rejected: list[dict[str, Any]] = []
    redacted_attributes = redacted_refs = 0
    sampling: Counter[str] = Counter()
    for span in spans:
        row = span.as_dict()
        missing = [name for name in REQUIRED_FIELDS if row.get(name) in (None, "")]
        if span.outcome == "error" and not span.error_class:
            missing.append("error_class")
        if missing:
            rejected.append({"span_id": span.span_id, "operation": span.operation, "missing": missing})
            continue
        attributes: dict[str, Any] = {}
        for key, value in span.attributes.items():
            text = value if isinstance(value, str) else json.dumps(value, default=str)
            if key.rsplit(".", 1)[-1] in sensitive_keys or any(r in text for r in raw):
                attributes[key] = "[redacted]"
                redacted_attributes += 1
            else:
                attributes[key] = value
        refs = []
        for ref in span.evidence_refs:
            kind, _, digest = ref.partition(":")
            opaque = bool(kind) and len(digest) == 16 and all(c in "0123456789abcdef" for c in digest)
            if not opaque or ref in raw:
                refs.append("[redacted]")
                redacted_refs += 1
            else:
                refs.append(ref)
        sampling[f"{span.sampling_probability:g}"] += 1
        approved.append(Span(**{**row, "attributes": attributes, "evidence_refs": refs,
                                "events": list(span.events)}))
    return {"approved": approved, "n_received": len(spans), "n_approved": len(approved), "n_rejected": len(rejected),
            "rejected": rejected[:10], "redacted_attributes": redacted_attributes,
            "redacted_evidence_references": redacted_refs,
            "sampling_decisions": dict(sorted(sampling.items()))}


def first_loss(spans: list[Span], token: str, stages: tuple[tuple[str, bool], ...]) -> dict[str, Any]:
    """Where did one evidence reference disappear?  Walks the stages of ONE trace in causal
    order and returns the last stage that still carried the token and the first that did not."""
    order = {name: i for i, (name, _required) in enumerate(stages)}
    carrying = sorted((s for s in spans if s.evidence_refs), key=lambda s: order.get(s.operation, len(order)))
    last_present: str | None = None
    for span in carrying:
        if token in span.evidence_refs:
            last_present = span.operation
        elif last_present is not None:
            return {"token": token, "last_present": last_present, "first_absent": span.operation}
    if last_present is None:
        return {"token": token, "last_present": None, "first_absent": carrying[0].operation if carrying else None}
    return {"token": token, "last_present": last_present, "first_absent": None}


def purge_evidence(spans: list[Span], tokens: set[str] | list[str]) -> tuple[list[Span], int]:
    """Copies of ``spans`` without the evidence references in ``tokens`` (a deleted record must
    disappear from derived review material too) and the number of references removed."""
    gone = set(tokens)
    removed = 0
    out: list[Span] = []
    for span in spans:
        kept = [ref for ref in span.evidence_refs if ref not in gone]
        removed += len(span.evidence_refs) - len(kept)
        out.append(replace(span, evidence_refs=kept, attributes=dict(span.attributes)))
    return out, removed


_WORD = re.compile(r"[A-Za-z0-9_\-]+")
_PART = re.compile(r"[A-Za-z0-9_]+")
MIN_IDENTIFIER_LENGTH = 6  # shorter strings are not treated as identifiers (they would match ordinary words)


def _identifier_set(raw_identifiers: set[str]) -> set[str]:
    return {r for r in raw_identifiers if len(r) >= MIN_IDENTIFIER_LENGTH}


def _swap_identifiers(text: str, raw: set[str], swap: Any) -> str:
    """Apply ``swap`` to every raw identifier in ``text``: whole hyphenated words first, then
    their hyphen-separated parts (a chunk id is a document id plus ``-00001``)."""

    def word(match: re.Match[str]) -> str:
        whole = match.group(0)
        if whole in raw:
            return str(swap(whole))
        return _PART.sub(lambda m: str(swap(m.group(0))) if m.group(0) in raw else m.group(0), whole)

    return _WORD.sub(word, text)


def tokenize_identifiers(value: Any, raw_identifiers: set[str], store: RestrictedEvidenceStore,
                         kind: str = "record") -> tuple[Any, int]:
    """A copy of a JSON-like ``value`` in which every raw identifier (in a string value or a
    key) is replaced by its opaque token, and the number of replacements.  Used on everything
    that is exported from the restricted environment."""
    raw = _identifier_set(raw_identifiers)
    count = 0

    def swap(identifier: str) -> str:
        nonlocal count
        count += 1
        return store.token(kind, identifier)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {(_swap_identifiers(k, raw, swap) if isinstance(k, str) else k): walk(v) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(v) for v in node]
        if isinstance(node, str):
            return _swap_identifiers(node, raw, swap)
        return node

    return walk(value), count


def raw_identifier_occurrences(texts: dict[str, str], raw_identifiers: set[str]) -> dict[str, int]:
    """``{file name: occurrences}`` of raw identifiers in rendered export files; only files with
    at least one occurrence are listed."""
    raw = _identifier_set(raw_identifiers)
    hits: list[str] = []

    def note(identifier: str) -> str:
        hits.append(identifier)
        return identifier

    out: dict[str, int] = {}
    for name, body in texts.items():
        hits.clear()
        _swap_identifiers(body, raw, note)
        if hits:
            out[name] = len(hits)
    return out


# --------------------------------------------------------------------------- #
# Run manifest
# --------------------------------------------------------------------------- #
@dataclass
class RunManifest:
    """Everything that must be frozen to tell a scoring change from a behaviour change."""

    run_id: str
    track: str
    evidence_level: str
    created_at: str
    git_commit: str | None
    source_snapshot: str | None  # dataset fingerprint / corpus generator version
    index_versions: dict[str, Any]
    versions: dict[str, str]  # model, prompt, retriever, corpus, dataset, evaluator, parser, rubric, policy ...
    seeds: dict[str, int]
    hardware: dict[str, Any]
    semconv: dict[str, Any] = field(default_factory=lambda: dict(SEMCONV))
    notes: str = ""
    working_tree: str = "unknown: not checked"  # does ``git_commit`` name the code and configuration that ran?

    def missing_versions(self) -> list[str]:
        return [name for name in VERSION_FIELDS if not self.versions.get(name)]

    @property
    def manifest_hash(self) -> str:
        payload = asdict(self)
        payload.pop("created_at")
        payload.pop("run_id")
        return stable_hash(payload, 16)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "manifest_hash": self.manifest_hash, "missing_versions": self.missing_versions()}

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


CODE_PATHS = ("backend/app", "configs")


def working_tree_state(repo_root: Path | None = None) -> str:
    """``clean`` when no file under the code and configuration paths differs from the commit
    (tracked changes and untracked files both count), ``modified: ...`` otherwise, and
    ``unknown: ...`` when git cannot be asked.  A commit hash beside a modified tree does not
    identify what ran, so the release checklist does not accept it as reproducible."""
    from app.core.config import REPO_ROOT

    root = repo_root or REPO_ROOT
    try:
        done = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", *CODE_PATHS],
                              capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unknown: git status failed ({type(exc).__name__})"
    changed = [line for line in done.stdout.splitlines() if line.strip()]
    if not changed:
        return "clean"
    return f"modified: {len(changed)} path(s) under {' and '.join(CODE_PATHS)} differ from the commit"


def build_manifest(run_id: str, track: str, evidence_level: str, versions: dict[str, str],
                   source_snapshot: str | None, index_versions: dict[str, Any] | None = None,
                   seeds: dict[str, int] | None = None, notes: str = "") -> RunManifest:
    from app.evaluation.runner import git_commit

    return RunManifest(
        run_id=run_id, track=track, evidence_level=evidence_level,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"), git_commit=git_commit(),
        source_snapshot=source_snapshot, index_versions=dict(index_versions or {}), versions=dict(versions),
        seeds=dict(seeds or {}),
        hardware={"machine": platform.machine(), "platform": platform.platform(),
                  "python": platform.python_version()},
        notes=notes, working_tree=working_tree_state(),
    )
