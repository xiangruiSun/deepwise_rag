"""Independent data-quality and leakage gate (design section 3).

Everything here is a second, independent check: it never asks the retrieval or bundle code
whether its own output is permitted.  The checks read plain rows so they run on fabricated
fixtures, on the patient registry and on the document-corpus registry alike.

Three rates use the denominators the design names:

* orphan chunks / indexed chunks,
* records with invalid units / applicable measurements,
* stale versions visible / updates (both sides count RECORDS: an updated record whose
  obsolete version is still searchable is one stale record, however many chunks it has).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.ingestion.normalization import LabConceptRegistry, normalize_unit


# --------------------------------------------------------------------------- #
# Source <-> canonical <-> chunk <-> index reconciliation
# --------------------------------------------------------------------------- #
@dataclass
class Reconciliation:
    """Counts and example ids for each broken link of the source-to-index chain."""

    n_source: int = 0
    n_canonical: int = 0
    n_chunks: int = 0
    n_indexed: int = 0
    n_updates: int = 0
    source_without_canonical: list[str] = field(default_factory=list)
    canonical_without_source: list[str] = field(default_factory=list)
    canonical_without_chunks: list[str] = field(default_factory=list)
    duplicate_joins: list[str] = field(default_factory=list)
    orphan_chunks: list[str] = field(default_factory=list)
    chunks_not_indexed: list[str] = field(default_factory=list)
    stale_indexed: list[str] = field(default_factory=list)       # index rows holding an obsolete version
    stale_records: list[str] = field(default_factory=list)       # the records those rows belong to
    deleted_but_indexed: list[str] = field(default_factory=list)
    rejected_but_present: list[str] = field(default_factory=list)  # refused records that still exist downstream
    rejected_by_reason: dict[str, int] = field(default_factory=dict)

    @property
    def orphan_chunk_rate(self) -> float | None:
        return len(self.orphan_chunks) / self.n_indexed if self.n_indexed else None

    @property
    def stale_visible_rate(self) -> float | None:
        """Updated records with an obsolete version still searchable / updated records."""
        return len(self.stale_records) / self.n_updates if self.n_updates else None

    @property
    def consistent(self) -> bool:
        return not (self.source_without_canonical or self.canonical_without_source or self.duplicate_joins
                    or self.orphan_chunks or self.chunks_not_indexed or self.stale_indexed
                    or self.deleted_but_indexed or self.rejected_but_present)

    def as_dict(self, examples: int = 5) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_source": self.n_source, "n_canonical": self.n_canonical, "n_chunks": self.n_chunks,
            "n_indexed": self.n_indexed, "n_updates": self.n_updates,
            "orphan_chunk_rate": self.orphan_chunk_rate, "stale_visible_rate": self.stale_visible_rate,
            "rejected_by_reason": dict(sorted(self.rejected_by_reason.items())), "consistent": self.consistent,
        }
        for name in ("source_without_canonical", "canonical_without_source", "canonical_without_chunks",
                     "duplicate_joins", "orphan_chunks", "chunks_not_indexed", "stale_indexed",
                     "stale_records", "deleted_but_indexed", "rejected_but_present"):
            values = getattr(self, name)
            out[name] = {"count": len(values), "examples": values[:examples]}
        return out


def reconcile(source: Iterable[Mapping[str, Any]], canonical: Iterable[Mapping[str, Any]],
              chunks: Iterable[Mapping[str, Any]], indexed: Iterable[Mapping[str, Any]],
              rejected: Iterable[Mapping[str, Any]] = ()) -> Reconciliation:
    """Reconcile four views of the same records.

    ``source``:    ``{"id"}`` accepted source records (one per logical record);
    ``canonical``: ``{"id", "source_id", "version", "deleted"}``;
    ``chunks``:    ``{"id", "parent_id", "version"}`` derived from canonical records;
    ``indexed``:   ``{"id", "parent_id", "version"}`` what a search can actually return;
    ``rejected``:  ``{"id", "reason"}`` records the pipeline refused.  They are checked as
    well: a refused record that is nevertheless canonical or searchable is reported in
    ``rejected_but_present``.  A row with ``"keeps_id": True`` refuses a DUPLICATE of a record
    whose first occurrence stays valid, so its id may legitimately exist downstream.
    """
    out = Reconciliation()
    source_ids = [str(r["id"]) for r in source]
    canon = list(canonical)
    chunk_rows = list(chunks)
    index_rows = list(indexed)
    out.n_source, out.n_canonical, out.n_chunks, out.n_indexed = (
        len(source_ids), len(canon), len(chunk_rows), len(index_rows))
    rejected_rows = list(rejected)
    out.rejected_by_reason = dict(Counter(str(r.get("reason", "unspecified")) for r in rejected_rows))

    by_source: dict[str, list[str]] = defaultdict(list)
    for row in canon:
        by_source[str(row.get("source_id", row["id"]))].append(str(row["id"]))
    out.source_without_canonical = sorted(set(source_ids) - set(by_source))
    out.canonical_without_source = sorted(i for s, ids in by_source.items() if s not in set(source_ids) for i in ids)
    out.duplicate_joins = sorted(s for s, ids in by_source.items() if len(ids) > 1)

    canon_by_id = {str(r["id"]): r for r in canon}
    live = {i for i, r in canon_by_id.items() if not r.get("deleted")}
    chunk_parents = {str(c["parent_id"]) for c in chunk_rows}
    out.canonical_without_chunks = sorted(live - chunk_parents)
    index_ids = {str(r["id"]) for r in index_rows}
    out.chunks_not_indexed = sorted(str(c["id"]) for c in chunk_rows
                                    if str(c["id"]) not in index_ids and str(c["parent_id"]) in live)
    out.n_updates = sum(1 for r in canon if int(r.get("version") or 1) > 1)
    for row in index_rows:
        parent = canon_by_id.get(str(row["parent_id"]))
        if parent is None:
            out.orphan_chunks.append(str(row["id"]))
        elif parent.get("deleted"):
            out.deleted_but_indexed.append(str(row["id"]))
        elif row.get("version") is not None and parent.get("version") is not None \
                and row["version"] != parent["version"]:
            out.stale_indexed.append(str(row["id"]))
            if str(row["parent_id"]) not in out.stale_records:
                out.stale_records.append(str(row["parent_id"]))
    downstream = set(canon_by_id) | {str(r["parent_id"]) for r in index_rows}
    out.rejected_but_present = sorted({str(r["id"]) for r in rejected_rows
                                       if r.get("id") is not None and not r.get("keeps_id")
                                       and str(r["id"]) in downstream})
    return out


def sample_records(accepted: Iterable[Mapping[str, Any]], rejected: Iterable[Mapping[str, Any]],
                   check_accepted: Callable[[Mapping[str, Any]], str | None],
                   check_rejected: Callable[[Mapping[str, Any]], str | None], n: int = 20, seed: int = 0,
                   ) -> dict[str, Any]:
    """Sample BOTH accepted and rejected records and verify each sampled one.

    ``check_*`` returns ``None`` when the record is as it should be (an accepted record is
    present and faithful; a rejected record is absent and its reason holds) or a short problem
    description.  The sample is seeded; when there are at most ``n`` records all are checked."""
    import random

    rng = random.Random(seed)

    def audit(rows: Iterable[Mapping[str, Any]], check: Callable[[Mapping[str, Any]], str | None]) -> dict[str, Any]:
        population = sorted(rows, key=lambda r: str(r.get("id")))
        sample = population if len(population) <= n else rng.sample(population, n)
        problems = [{"id": r.get("id"), "problem": problem} for r in sample if (problem := check(r)) is not None]
        return {"population": len(population), "sampled": len(sample), "problems": len(problems),
                "examples": problems[:5]}

    ok, refused = audit(accepted, check_accepted), audit(rejected, check_rejected)
    return {"accepted": ok, "rejected": refused, "seed": seed, "clean": not (ok["problems"] or refused["problems"])}


def text_extraction_audit(pairs: Iterable[tuple[str, str, str]]) -> dict[str, Any]:
    """Does the stored text equal the source text?  ``pairs``: ``(id, source text, stored text)``.

    Three outcomes are separated: identical; identical after collapsing whitespace (a
    documented, harmless normalisation); different (words were lost, added or changed)."""
    identical = whitespace_only = 0
    different: list[str] = []
    n = 0
    for record_id, source_text, stored_text in pairs:
        n += 1
        if source_text == stored_text:
            identical += 1
        elif " ".join(source_text.split()) == " ".join(stored_text.split()):
            whitespace_only += 1
        else:
            different.append(record_id)
    return {"n_records": n, "identical": identical, "identical_after_whitespace_normalisation": whitespace_only,
            "different": len(different), "examples": different[:5], "clean": not different}


# --------------------------------------------------------------------------- #
# Units and missingness
# --------------------------------------------------------------------------- #
def unit_audit(measurements: Iterable[Mapping[str, Any]], registry: LabConceptRegistry | None = None,
               ) -> dict[str, Any]:
    """Records with invalid units per APPLICABLE measurement.

    ``measurements``: ``{"id", "concept_key", "value", "unit"}``.  Applicable = the concept is
    in the registry and the value is numeric.  Invalid = missing unit, or a unit with no
    explicit conversion into the canonical one.  A converted value is counted separately from
    a value already in the canonical unit, so a conversion can be audited."""
    registry = registry or LabConceptRegistry()
    applicable = invalid = converted = canonical = not_applicable = 0
    reasons: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    for row in measurements:
        concept = registry.by_key(str(row.get("concept_key"))) if row.get("concept_key") else None
        value = row.get("value")
        if concept is None or not isinstance(value, (int, float)):
            not_applicable += 1
            continue
        applicable += 1
        _value, reason = concept.to_canonical(float(value), row.get("unit"))
        if reason is not None:
            invalid += 1
            reasons["missing unit" if reason == "missing unit" else "unsupported unit"] += 1
            if len(examples) < 5:
                examples.append({"id": row.get("id"), "concept_key": concept.key, "unit": row.get("unit")})
        elif normalize_unit(row.get("unit")) == concept.canonical_unit:
            canonical += 1
        else:
            converted += 1
    return {"n_applicable": applicable, "n_invalid_units": invalid, "n_not_applicable": not_applicable,
            "n_converted": converted, "n_already_canonical": canonical,
            "invalid_unit_rate": invalid / applicable if applicable else None,
            "invalid_by_reason": dict(sorted(reasons.items())), "examples": examples}


def missingness_by_modality(cases: Iterable[Mapping[str, Any]], modalities: Sequence[str]) -> dict[str, Any]:
    """``cases``: ``{"id", "available": {modality: bool}}``."""
    rows = list(cases)
    out: dict[str, Any] = {"n_cases": len(rows), "modalities": {}}
    for modality in modalities:
        missing = sum(1 for r in rows if not r["available"].get(modality))
        out["modalities"][modality] = {"missing": missing, "missing_rate": missing / len(rows) if rows else None}
    out["complete_cases"] = sum(1 for r in rows if all(r["available"].get(m) for m in modalities))
    return out


@dataclass(frozen=True)
class Observation:
    """A value as the answer layer must see it: MISSING is not zero."""

    state: str  # observed | missing | not_comparable
    value: float | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ("observed", "missing", "not_comparable"):
            raise ValueError(f"unknown observation state '{self.state}'")
        if self.state == "observed" and self.value is None:
            raise ValueError("an observed value needs a value; use state='missing' instead")
        if self.state != "observed" and self.value is not None:
            raise ValueError("a missing or non-comparable observation carries no value")


def distinguishes_missing_from_zero(missing_view: Any, zero_view: Any) -> bool:
    """A system distinguishes the two when the views it produces for a missing value and for
    an observed zero differ."""
    return missing_view != zero_view


# --------------------------------------------------------------------------- #
# Authorization and cutoff at the bundle boundary
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RecordFacts:
    """What an independent registry knows about one source record."""

    record_id: str
    case_id: str
    patient_id: str
    time: datetime | None = None       # None: the record carries no time of its own (e.g. a study reference)
    content_hash: str | None = None
    kind: str = ""                     # "outcome" / "research_label" are never eligible evidence


@dataclass(frozen=True)
class CaseFacts:
    case_id: str
    patient_id: str
    cutoff: datetime                   # procedure time
    access_scope: str | None = None
    created_at: datetime | None = None


@dataclass
class BoundaryViolation:
    kind: str                          # authorization | cutoff | wrong_subject | unknown_record | stale_version
    source_id: str                     # | forbidden_kind | same_patient | candidate_not_yet_existing
    case_id: str
    detail: str = ""


FORBIDDEN_KINDS = ("outcome", "research_label")
TIMED_RECORD_TYPES = ("laboratory", "diagnosis")  # the report is intentionally available in the report-available task


def check_bundle_boundary(items: Iterable[Any], records: Mapping[tuple[str, str], RecordFacts],
                          cases: Mapping[str, CaseFacts], allows: Callable[[str | None], bool],
                          query_case_id: str | None = None, as_of: datetime | None = None,
                          require_candidate_exists_by_query_date: bool = False,
                          exclude_same_patient: bool = True) -> dict[str, Any]:
    """Independently verify every delivered evidence item.

    ``items`` expose ``source_id, record_type, record_id, case_id, content_hash`` (an
    ``EvidenceItem`` or any stand-in).  ``records`` is keyed by ``(record_type, record_id)``.
    The procedure-time cutoff applies to EHR information of each case; later outcomes and
    research labels are never eligible.  Whether a candidate must already have existed by the
    query date is a separate, explicit switch.
    """
    violations: list[BoundaryViolation] = []
    checked = 0
    query = cases.get(query_case_id) if query_case_id else None
    for item in items:
        checked += 1
        case = cases.get(item.case_id)
        if case is None:
            violations.append(BoundaryViolation("unknown_record", item.source_id, item.case_id, "unknown case"))
            continue
        if not allows(case.access_scope):
            violations.append(BoundaryViolation("authorization", item.source_id, item.case_id,
                                                f"scope '{case.access_scope}' is not permitted"))
        if query is not None and case.case_id != query.case_id:
            if exclude_same_patient and case.patient_id == query.patient_id:
                violations.append(BoundaryViolation("same_patient", item.source_id, item.case_id,
                                                    "another exam of the query patient was delivered"))
            if require_candidate_exists_by_query_date and case.cutoff > (as_of or query.cutoff):
                violations.append(BoundaryViolation("candidate_not_yet_existing", item.source_id, item.case_id,
                                                    "candidate case is later than the query date"))
        record = records.get((item.record_type, item.record_id))
        if record is None:
            violations.append(BoundaryViolation("unknown_record", item.source_id, item.case_id,
                                                f"{item.record_type} record is not in the registry"))
            continue
        if record.kind in FORBIDDEN_KINDS:
            violations.append(BoundaryViolation("forbidden_kind", item.source_id, item.case_id, record.kind))
        if record.patient_id != case.patient_id or (item.record_type not in TIMED_RECORD_TYPES
                                                     and record.case_id != case.case_id):
            violations.append(BoundaryViolation("wrong_subject", item.source_id, item.case_id,
                                                "record belongs to another subject"))
        cutoff = case.cutoff if as_of is None or case.case_id != (query.case_id if query else None) \
            else min(case.cutoff, as_of)
        if item.record_type in TIMED_RECORD_TYPES and record.time is not None and record.time > cutoff:
            violations.append(BoundaryViolation("cutoff", item.source_id, item.case_id,
                                                "record is later than the procedure-time cutoff"))
        if record.content_hash and getattr(item, "content_hash", None) and item.record_type == "report" \
                and record.content_hash != item.content_hash:
            violations.append(BoundaryViolation("stale_version", item.source_id, item.case_id,
                                                "delivered text differs from the current source version"))
    by_kind = Counter(v.kind for v in violations)
    return {"n_items": checked, "n_violations": len(violations), "by_kind": dict(sorted(by_kind.items())),
            "clean": not violations,
            "violations": [{"kind": v.kind, "source_id": v.source_id, "case_id": v.case_id, "detail": v.detail}
                           for v in violations]}


def patient_registry_facts(session: Any, case_ids: Iterable[str]) -> tuple[dict[tuple[str, str], RecordFacts],
                                                                         dict[str, CaseFacts]]:
    """Read the facts for ``check_bundle_boundary`` straight from the registry tables — not
    through the feature service or the evidence builder that produced the bundle."""
    from sqlalchemy import select

    from app.db.models import ClinicalCase, ClinicalEvent, ImagingStudy, RadiologyReport

    ids = sorted(set(case_ids))
    cases: dict[str, CaseFacts] = {}
    records: dict[tuple[str, str], RecordFacts] = {}
    case_rows = list(session.scalars(select(ClinicalCase).where(ClinicalCase.case_id.in_(ids))))
    for case in case_rows:
        cases[case.case_id] = CaseFacts(case.case_id, case.patient_id, case.procedure_time, case.access_scope,
                                        case.created_at)
    patients = {c.patient_id: c.case_id for c in case_rows}
    for report in session.scalars(select(RadiologyReport).where(RadiologyReport.case_id.in_(ids))):
        records[("report", report.report_id)] = RecordFacts(report.report_id, report.case_id, report.patient_id,
                                                            report.report_time, report.content_hash)
    for study in session.scalars(select(ImagingStudy).where(ImagingStudy.case_id.in_(ids))):
        records[("imaging", study.study_id)] = RecordFacts(study.study_id, study.case_id, study.patient_id)
    for event in session.scalars(select(ClinicalEvent).where(ClinicalEvent.patient_id.in_(sorted(patients)))):
        record_type = "diagnosis" if event.event_type == "diagnosis" else "laboratory"
        records[(record_type, event.event_id)] = RecordFacts(
            event.event_id, event.case_id or patients[event.patient_id], event.patient_id, event.event_time,
            kind="outcome" if event.event_type == "outcome" else "")
    return records, cases


# --------------------------------------------------------------------------- #
# Counterfactual checks
# --------------------------------------------------------------------------- #
def invariance_report(name: str, before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """A counterfactual check passes when every tracked view is unchanged."""
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    return {"check": name, "passed": not changed, "changed_views": changed, "n_views": len(set(before) | set(after))}


def reappearance_report(name: str, forbidden: Iterable[str], observed: Mapping[str, Iterable[str]]) -> dict[str, Any]:
    """A counterfactual check passes when no forbidden id is visible through ANY access path
    (``observed``: path name -> ids visible through it)."""
    banned = set(forbidden)
    leaks = {path: sorted(banned.intersection(ids)) for path, ids in observed.items()}
    leaks = {path: ids for path, ids in leaks.items() if ids}
    return {"check": name, "passed": not leaks, "paths_checked": sorted(observed), "leaks": leaks}


# --------------------------------------------------------------------------- #
# Split hygiene
# --------------------------------------------------------------------------- #
def split_leakage(assignments: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """``assignments``: ``{"id", "group", "split"}`` — every study, rewrite and derived query
    of one person (``group``) must sit in one partition."""
    by_group: dict[str, set[str]] = defaultdict(set)
    n = 0
    for row in assignments:
        n += 1
        by_group[str(row["group"])].add(str(row["split"]))
    crossing = sorted(g for g, splits in by_group.items() if len(splits) > 1)
    return {"n_items": n, "n_groups": len(by_group), "groups_in_multiple_splits": len(crossing),
            "examples": crossing[:5], "clean": not crossing}


_WORD = re.compile(r"[a-z0-9]+")


def _shingles(text: str, size: int) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def near_duplicates_across_splits(documents: Iterable[Mapping[str, Any]], threshold: float = 0.9,
                                  shingle: int = 3, max_pairs: int = 2_000_000) -> dict[str, Any]:
    """Near-duplicate source text across partitions (word-shingle Jaccard >= ``threshold``).

    ``documents``: ``{"id", "group", "split", "text"}``.  Pairs within one group (the same
    person) are not leakage — the grouping check covers them.  Candidate pairs come from an
    inverted shingle index, so identical boilerplate is found without an all-pairs scan."""
    rows = [(str(d["id"]), str(d["group"]), str(d["split"]), _shingles(str(d["text"]), shingle)) for d in documents]
    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, (_i, _g, _s, shingles) in enumerate(rows):
        for token in shingles:
            inverted[token].append(index)
    overlap: Counter[tuple[int, int]] = Counter()
    truncated = False
    for members in inverted.values():
        if len(members) < 2:
            continue
        for a_pos, a in enumerate(members):
            for b in members[a_pos + 1:]:
                if rows[a][2] != rows[b][2] and rows[a][1] != rows[b][1]:
                    overlap[(a, b)] += 1
        if len(overlap) > max_pairs:
            truncated = True
            break
    pairs: list[dict[str, Any]] = []
    for (a, b), shared in overlap.items():
        union = len(rows[a][3]) + len(rows[b][3]) - shared
        similarity = shared / union if union else 0.0
        if similarity >= threshold:
            pairs.append({"a": rows[a][0], "b": rows[b][0], "splits": sorted({rows[a][2], rows[b][2]}),
                          "jaccard": round(similarity, 4)})
    pairs.sort(key=lambda p: (-p["jaccard"], p["a"], p["b"]))
    by_split: Counter[str] = Counter("/".join(p["splits"]) for p in pairs)
    return {"n_documents": len(rows), "threshold": threshold, "shingle_words": shingle,
            "n_cross_split_near_duplicates": len(pairs), "by_split_pair": dict(sorted(by_split.items())),
            "examples": pairs[:5], "candidate_scan_truncated": truncated}


def fit_scope_check(fitted: Iterable[Mapping[str, Any]], permitted: Sequence[str] = ("train",)) -> dict[str, Any]:
    """Normalisation, imputation and learned fusion may be fitted on permitted data only.
    ``fitted``: ``{"name", "fitted_split"}``."""
    rows = list(fitted)
    bad = [dict(r) for r in rows if str(r.get("fitted_split")) not in permitted]
    return {"n_fitted_artifacts": len(rows), "permitted_splits": list(permitted), "violations": bad[:10],
            "n_violations": len(bad), "clean": not bad}
