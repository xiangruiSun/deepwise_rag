"""Benchmark construction with meaningful review (design section 4).

Extends ``app.evaluation.datasets`` (pooling and exact-match adjudication stay as they are):

* pools are budgeted on the ACTUAL de-duplicated union, and a random sample from outside the
  pool estimates the pool's blind spot;
* two label types are kept apart — a *case grade* (is this historical case useful for the
  stated research question?) and an *evidence annotation* (which source, or combination of
  sources, supports each requested fact);
* agreement is reported as exact agreement, ordinal weighted kappa and disagreement by
  category; both raw labels and the adjudicated rationale are retained;
* weak labels stay available for development and are excluded from the reviewed primary
  estimate.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from app.evaluation.datasets import build_annotation_pool

GRADE_ANCHORS: dict[int | str, str] = {
    3: "Strong correspondence on defining features with sufficient evidence for the requested comparison",
    2: "Meaningful comparison with a documented secondary difference",
    1: "Related topic with limited comparability on the requested dimensions",
    0: "Irrelevant or inconsistent with mandatory criteria",
    "unjudged": "No completed review. Keep distinct from a negative judgment",
}
REVIEWED_SOURCES = ("clinician", "adjudicated")  # label sources that may enter the primary estimate
QUERY_CLASS_GUIDANCE = {
    "A": "Radiology semantics: judge correspondence of findings and qualifiers.",
    "B": "Demographic and diagnosis constraints: identify mandatory fields independently of similarity.",
    "C": "Laboratory queries: specify measurement, unit and time window.",
    "D": "Multimodal cases: name the modalities needed to answer.",
    "E": "Difficult cases: negation, historical mentions, rare terminology and absent modalities.",
    "F": "Insufficient evidence: distinguish an empty eligible set from a relevant case with incomplete evidence.",
}


def build_review_pool(runs: dict[str, dict[str, list[str]]], eligible: dict[str, list[str]] | None = None,
                      depth: int = 20, outside_sample: int = 5, seed: int = 13,
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Top-``depth`` pooling per contributing system plus a sample from OUTSIDE the pool.

    ``eligible`` (query -> every eligible case) enables the outside-pool sample; without it the
    sample is reported as not drawn.  Returned tasks are blinded (no system, score or rank);
    source attribution is in the separate provenance list.  The procedure reports the actual
    union size per query — the number that should drive the review budget.
    """
    tasks, provenance, procedure = build_annotation_pool(runs, depth=depth, seed=seed)
    pooled: dict[str, set[str]] = defaultdict(set)
    for row in provenance:
        pooled[row["query_id"]].add(row["candidate_case_id"])
    n_outside = 0
    if eligible is not None:
        order: dict[str, int] = Counter()
        for task in tasks:
            order[task["query_id"]] = max(order[task["query_id"]], task["presentation_order"])
        for query_id in sorted(eligible):
            outside = sorted(set(eligible[query_id]) - pooled.get(query_id, set()))
            rng = random.Random(f"{seed}:outside:{query_id}")
            for case_id in rng.sample(outside, min(outside_sample, len(outside))):
                order[query_id] += 1
                tasks.append({"query_id": query_id, "candidate_case_id": case_id,
                              "presentation_order": order[query_id], "relevance_grade": None, "confidence": None,
                              "reviewer_id": None, "evidence_references": [], "adjudication_status": "pending"})
                provenance.append({"query_id": query_id, "candidate_case_id": case_id, "systems": [],
                                   "outside_pool_sample": True,
                                   "inclusion_probability": min(outside_sample, len(outside)) / len(outside)})
                n_outside += 1
        # outside-pool items must not be recognisable by position: reshuffle each query
        by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for task in tasks:
            by_query[task["query_id"]].append(task)
        tasks = []
        for query_id in sorted(by_query):
            rows = by_query[query_id]
            random.Random(f"{seed}:present:{query_id}").shuffle(rows)
            for position, row in enumerate(rows, start=1):
                row["presentation_order"] = position
                tasks.append(row)
    sizes = [len(v) for v in pooled.values()]
    procedure.update({
        "outside_pool_sample_per_query": outside_sample if eligible is not None else None,
        "n_outside_pool_tasks": n_outside if eligible is not None else None,
        "outside_pool_sample": "drawn" if eligible is not None else "not drawn: eligible sets were not supplied",
        "union_size_per_query": {"min": min(sizes) if sizes else 0, "max": max(sizes) if sizes else 0,
                                 "mean": sum(sizes) / len(sizes) if sizes else 0.0},
        "review_budget_tasks": len(tasks),
        "naive_budget_tasks": procedure["n_queries"] * depth * len(runs),
        "n_tasks": len(tasks),
    })
    return tasks, provenance, procedure


def blind_spot_estimate(outside_labels: list[dict[str, Any]], threshold: int = 2) -> dict[str, Any]:
    """Share of outside-pool sampled cases judged relevant: evidence that the pool misses
    positives.  Reported with its sample size; it does not turn judged-pool recall into
    full-corpus recall."""
    graded = [r for r in outside_labels if isinstance(r.get("relevance_grade"), int)]
    relevant = sum(1 for r in graded if r["relevance_grade"] >= threshold)
    return {"n_sampled": len(outside_labels), "n_judged": len(graded), "n_relevant": relevant,
            "relevant_share": relevant / len(graded) if graded else None}


# --------------------------------------------------------------------------- #
# The second label type: evidence annotations
# --------------------------------------------------------------------------- #
@dataclass
class EvidenceAnnotation:
    """Which records support one requested fact of one (query, case) pair.

    ``alternatives``: interchangeable passages — any ONE of them suffices.
    ``joint_sets``: combinations that only suffice TOGETHER (a multi-record comparison).
    Both relationships are explicit; neither is inferred from the other.
    """

    query_id: str
    case_id: str
    fact: str
    alternatives: list[str] = field(default_factory=list)
    joint_sets: list[list[str]] = field(default_factory=list)
    reviewer_id: str = ""
    uncertain: bool = False
    rationale: str = ""

    def evidence_sets(self) -> tuple[tuple[str, ...], ...]:
        return tuple([(a,) for a in self.alternatives] + [tuple(s) for s in self.joint_sets])

    def validate(self) -> list[str]:
        problems = []
        if not self.alternatives and not self.joint_sets:
            problems.append("no supporting evidence recorded (use an 'unknown' fact instead)")
        if any(len(s) < 2 for s in self.joint_sets):
            problems.append("a joint set needs at least two records; a single record is an alternative")
        return problems


# --------------------------------------------------------------------------- #
# Agreement
# --------------------------------------------------------------------------- #
def weighted_kappa(pairs: list[tuple[int, int]], categories: tuple[int, ...] = (0, 1, 2, 3),
                   weights: str = "quadratic") -> float | None:
    """Cohen's weighted kappa for ordinal grades.

    kappa_w = 1 - sum(w_ij * O_ij) / sum(w_ij * E_ij), with disagreement weights
    w_ij = |i-j|/(k-1) (linear) or its square (quadratic).  ``None`` without pairs; 1.0 when
    both raters used a single identical category (no expected disagreement)."""
    if not pairs:
        return None
    if weights not in ("linear", "quadratic"):
        raise ValueError("weights must be 'linear' or 'quadratic'")
    index = {c: i for i, c in enumerate(categories)}
    k, n = len(categories), len(pairs)
    observed = [[0.0] * k for _ in range(k)]
    for a, b in pairs:
        observed[index[a]][index[b]] += 1.0 / n
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    def w(i: int, j: int) -> float:
        d = abs(i - j) / (k - 1)
        return d if weights == "linear" else d * d

    disagreement = sum(w(i, j) * observed[i][j] for i in range(k) for j in range(k))
    expected = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k))
    if expected == 0:
        return 1.0
    return 1.0 - disagreement / expected


def agreement_report(annotations: list[dict[str, Any]], threshold: int = 2) -> dict[str, Any]:
    """Double-labelled items only.  Reports exact agreement, weighted kappa (linear and
    quadratic), the confusion matrix, disagreement by query category, and — the error that
    matters most — pairs where one reviewer called a case usable (>= threshold) and the other
    called it not usable."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in annotations:
        if isinstance(row.get("relevance_grade"), int):
            groups[(row["query_id"], row["candidate_case_id"])].append(row)
    pairs: list[tuple[int, int]] = []
    by_category: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for (_q, _c), rows in sorted(groups.items()):
        if len(rows) < 2:
            continue
        rows = sorted(rows, key=lambda r: str(r.get("reviewer_id")))
        pair = (int(rows[0]["relevance_grade"]), int(rows[1]["relevance_grade"]))
        pairs.append(pair)
        by_category[str(rows[0].get("query_category", "?"))].append(pair)
    confusion = [[sum(1 for a, b in pairs if a == i and b == j) for j in range(4)] for i in range(4)]
    return {
        "n_double_labelled": len(pairs),
        "n_single_labelled": sum(1 for rows in groups.values() if len(rows) == 1),
        "exact_agreement": sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None,
        "weighted_kappa_linear": weighted_kappa(pairs, weights="linear"),
        "weighted_kappa_quadratic": weighted_kappa(pairs, weights="quadratic"),
        "confusion_matrix": confusion,
        "usable_vs_unusable_disagreements": sum(1 for a, b in pairs if (a >= threshold) != (b >= threshold)),
        "grade_prevalence": dict(sorted(Counter(g for p in pairs for g in p).items())),
        "by_category": {
            category: {"n": len(ps), "exact_agreement": sum(1 for a, b in ps if a == b) / len(ps),
                       "disagreements": sum(1 for a, b in ps if a != b)}
            for category, ps in sorted(by_category.items())
        },
    }


def adjudicate_labels(annotations: list[dict[str, Any]], resolutions: dict[tuple[str, str], dict[str, Any]] | None = None,
                      ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge independent labels into final rows, RETAINING both labels and the rationale.

    Agreement -> ``agreed``.  Disagreement -> the third reviewer's resolution when supplied
    (``resolutions[(query, case)] = {"relevance_grade", "reviewer_id", "rationale"}``),
    otherwise the row stays ``needs_adjudication`` with grade ``None`` (unjudged, NOT zero).
    Grades are never averaged."""
    resolutions = resolutions or {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in annotations:
        groups[(row["query_id"], row["candidate_case_id"])].append(row)
    final: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for key, rows in sorted(groups.items()):
        graded = [r for r in rows if isinstance(r.get("relevance_grade"), int)]
        grades = [int(r["relevance_grade"]) for r in graded]
        base = dict(rows[0])
        base["individual_labels"] = [{"reviewer_id": r.get("reviewer_id"), "relevance_grade": r.get("relevance_grade"),
                                      "uncertain": bool(r.get("uncertain")), "rationale": r.get("rationale", "")}
                                     for r in rows]
        if not graded:
            base.update(relevance_grade=None, adjudication_status="unjudged", label_source="unjudged")
        elif len(set(grades)) == 1:
            base.update(relevance_grade=grades[0], label_source="clinician",
                        adjudication_status="agreed" if len(graded) > 1 else "single_reviewer")
        elif key in resolutions:
            res = resolutions[key]
            base.update(relevance_grade=int(res["relevance_grade"]), adjudication_status="adjudicated",
                        label_source="adjudicated", adjudicator_id=res.get("reviewer_id"),
                        adjudication_rationale=res.get("rationale", ""))
        else:
            base.update(relevance_grade=None, adjudication_status="needs_adjudication", label_source="unjudged")
        status_counts[base["adjudication_status"]] += 1
        final.append(base)
    return final, {"n_items": len(final), "status": dict(sorted(status_counts.items()))}


def primary_labels(rows: list[dict[str, Any]], reviewed_sources: tuple[str, ...] = REVIEWED_SOURCES,
                   ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows that may enter the reviewed PRIMARY estimate.  Weak, rubric and unresolved labels
    are excluded and counted by reason — never mixed in silently."""
    kept: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    for row in rows:
        source = row.get("label_source") or "undeclared"  # an undeclared source is never a reviewed one
        if source not in reviewed_sources:
            excluded[f"label_source:{source}"] += 1
        elif not isinstance(row.get("relevance_grade"), int):
            excluded["no_final_grade"] += 1
        elif row.get("adjudication_status") == "needs_adjudication":
            excluded["needs_adjudication"] += 1
        else:
            kept.append(row)
    return kept, {"n_primary": len(kept), "n_excluded": sum(excluded.values()), "excluded_by_reason": dict(excluded),
                  "primary_estimate_available": bool(kept)}
