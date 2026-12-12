"""Retrieval diagnosis at the right unit (design section 5).

The functions here take ranked lists and judgments; they never run a retriever.  They add what
the historical ``retrieval_metrics`` does not report: the unit of analysis (distinct cases and
unique patients), judged coverage next to every judged-pool number, both treatments of
unjudged items side by side, queries without positive judgments, branch contributions before
fusion, exact-versus-approximate neighbours, truncation exposure and modality-masking
analyses.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from app.evaluation.retrieval_metrics import evaluate_query, gain


def distinct(ranked: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ranked))


def patient_level(ranked_cases: Sequence[str], patient_of: dict[str, str]) -> list[str]:
    """Collapse a case ranking to the first appearance of each patient (repeated studies)."""
    return distinct([patient_of.get(case, case) for case in ranked_cases])


def unit_audit(ranked_cases: Sequence[str], patient_of: dict[str, str], k: int = 10) -> dict[str, Any]:
    cases = distinct(ranked_cases)[:k]
    patients = distinct([patient_of.get(c, c) for c in cases])
    return {"k": k, "returned": len(cases), "distinct_cases": len(cases), "unique_patients": len(patients),
            "repeated_patient_slots": len(cases) - len(patients),
            "duplicate_case_slots": len(list(ranked_cases)[:k]) - len(distinct(list(ranked_cases)[:k]))}


def judged_pool_summary(ranked: Sequence[str], qrels: dict[str, int], k: int = 10, threshold: int = 2,
                        ) -> dict[str, Any]:
    """Counts behind judged-pool recall and judged coverage for one query.

    A top ten with three judged hits among five known positives has judged-pool recall 3/5;
    if four of the ten results are unjudged, coverage is 6/10.  Neither is full-corpus recall.
    """
    top = distinct(ranked)[:k]
    known_positive = sum(1 for g in qrels.values() if g >= threshold)
    hits = sum(1 for c in top if qrels.get(c, -1) >= threshold)
    judged = sum(1 for c in top if c in qrels)
    return {
        "k": k, "returned": len(top), "judged_in_top_k": judged, "unjudged_in_top_k": len(top) - judged,
        "judged_hits": hits, "known_positives": known_positive,
        "judged_pool_recall": hits / known_positive if known_positive else None,
        "judged_coverage": judged / len(top) if top else None,
        "precision_at_k": hits / k,  # K slots, also when fewer than K were returned
        "full_corpus_recall": None,  # not identifiable from a pooled judgment set
    }


def unjudged_policy_comparison(per_query: dict[str, tuple[Sequence[str], dict[str, int]]], k: int = 10,
                               threshold: int = 2) -> dict[str, Any]:
    """Zero-gain versus condensed handling of unjudged items, on the SAME queries.

    Queries without any positive judgment are reported separately and are not averaged away:
    a system must not be rewarded for avoiding hard queries."""
    rows: dict[str, dict[str, Any]] = {}
    no_positive: list[str] = []
    no_judgment: list[str] = []
    for query_id, (ranked, qrels) in sorted(per_query.items()):
        if not qrels:
            no_judgment.append(query_id)
            continue
        if not any(g >= threshold for g in qrels.values()):
            no_positive.append(query_id)
            continue
        zero = evaluate_query(ranked, qrels, (k,), threshold, "non_relevant")
        cond = evaluate_query(ranked, qrels, (k,), threshold, "condensed")
        rows[query_id] = {"zero_gain": zero[f"ndcg@{k}"], "condensed": cond[f"ndcg@{k}"],
                          "judged_coverage": zero[f"judged_coverage@{k}"]}

    def mean(name: str) -> float | None:
        values = [r[name] for r in rows.values() if r[name] is not None]
        return sum(values) / len(values) if values else None

    return {
        "k": k, "n_scored_queries": len(rows),
        "queries_without_positive_judgments": no_positive, "queries_without_judgments": no_judgment,
        f"ndcg@{k}_zero_gain": mean("zero_gain"), f"ndcg@{k}_condensed": mean("condensed"),
        f"judged_coverage@{k}": mean("judged_coverage"),
        "policy_gap": (None if mean("zero_gain") is None or mean("condensed") is None
                       else mean("condensed") - mean("zero_gain")),  # type: ignore[operator]
        "per_query": rows,
    }


# --------------------------------------------------------------------------- #
# Independent metric cross-check
# --------------------------------------------------------------------------- #
def reference_ndcg(ranked: Sequence[str], qrels: dict[str, int], k: int) -> float | None:
    """A deliberately separate implementation of nDCG@k (gain 2^g-1, log2 discount, unjudged
    = gain 0, ideal from the judged candidates) used to cross-check ``retrieval_metrics``."""
    top = distinct(ranked)[:k]
    dcg = 0.0
    for position, case in enumerate(top):
        grade = qrels.get(case, 0)
        dcg += (math.pow(2.0, grade) - 1.0) / math.log(position + 2, 2)
    ideal_grades = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum((math.pow(2.0, g) - 1.0) / math.log(i + 2, 2) for i, g in enumerate(ideal_grades))
    return dcg / idcg if idcg > 0 else None


def cross_check_metrics(per_query: dict[str, tuple[Sequence[str], dict[str, int]]], k: int = 10, threshold: int = 2,
                        tolerance: float = 1e-9) -> dict[str, Any]:
    """Compare the production metric functions with independent implementations — and with
    ``ir-measures`` when that package is importable (its definitions are aligned first: gain
    2^g-1, cutoff k, unjudged = non-relevant, relevance threshold for the binary measures)."""
    disagreements: list[dict[str, Any]] = []
    checked = 0
    for query_id, (ranked, qrels) in per_query.items():
        if not qrels:
            continue
        production = evaluate_query(ranked, qrels, (k,), threshold, "non_relevant")
        top = distinct(ranked)[:k]
        relevant = {c for c, g in qrels.items() if g >= threshold}
        reference: dict[str, float | None] = {
            f"ndcg@{k}": reference_ndcg(ranked, qrels, k),
            f"precision@{k}": len(relevant.intersection(top)) / k,
            f"recall@{k}": (len(relevant.intersection(top)) / len(relevant)) if relevant else None,
            "mrr@10": (next((1.0 / (i + 1) for i, c in enumerate(distinct(ranked)[:10]) if c in relevant), 0.0)
                       if relevant else None),
        }
        for name, expected in reference.items():
            checked += 1
            got = production.get(name)
            if (got is None) != (expected is None) or (got is not None and expected is not None
                                                       and abs(got - expected) > tolerance):
                disagreements.append({"query_id": query_id, "metric": name, "production": got,
                                      "reference": expected})
    return {"k": k, "n_comparisons": checked, "disagreements": disagreements,
            "consistent": not disagreements, "ir_measures": _ir_measures_check(per_query, k, threshold, tolerance)}


def _ir_measures_check(per_query: dict[str, tuple[Sequence[str], dict[str, int]]], k: int, threshold: int,
                       tolerance: float) -> dict[str, Any]:
    try:
        import ir_measures
        from ir_measures import RR, P, nDCG
    except Exception as exc:  # optional dependency (needs pytrec_eval to build)
        return {"status": "not_executed", "reason": f"ir-measures is not importable ({type(exc).__name__})"}
    # gdeval (the provider of the exp-log2 gain) only accepts integer topic ids
    number = {q: str(i + 1) for i, q in enumerate(sorted(per_query))}
    name_of = {v: k for k, v in number.items()}
    qrels = [ir_measures.Qrel(number[q], c, g) for q, (_r, judged) in per_query.items() for c, g in judged.items()]
    run = [ir_measures.ScoredDoc(number[q], c, float(len(ranked) - i)) for q, (ranked, _j) in per_query.items()
           for i, c in enumerate(distinct(ranked))]
    measures = [nDCG(dcg="exp-log2") @ k, P(rel=threshold) @ k, RR(rel=threshold) @ 10]
    names = {str(measures[0]): f"ndcg@{k}", str(measures[1]): f"precision@{k}", str(measures[2]): "mrr@10"}
    mismatches: list[dict[str, Any]] = []
    compared = 0
    try:
        results = list(ir_measures.iter_calc(measures, qrels, run))
    except Exception as exc:
        return {"status": "not_executed", "reason": f"ir-measures could not evaluate ({type(exc).__name__})"}
    for metric in results:
        query_id = name_of[metric.query_id]
        ranked, judged = per_query[query_id]
        ours = evaluate_query(ranked, judged, (k,), threshold, "non_relevant").get(names[str(metric.measure)])
        if ours is None:
            continue  # undefined for us (no positive judgment): the library reports 0 by convention
        compared += 1
        if abs(ours - metric.value) > max(tolerance, 5e-5):  # gdeval prints five decimals
            mismatches.append({"query_id": query_id, "metric": names[str(metric.measure)],
                               "production": ours, "ir_measures": metric.value})
    return {"status": "executed", "n_comparisons": compared, "mismatches": mismatches,
            "consistent": not mismatches,
            "aligned_definitions": "gain 2^g-1 (exp-log2), cutoff k, unjudged = non-relevant, binary threshold"}


# --------------------------------------------------------------------------- #
# Branch contributions, approximation loss, truncation
# --------------------------------------------------------------------------- #
def branch_contributions(branch_cases: dict[str, Sequence[str]], fused: Sequence[str], qrels: dict[str, int],
                         k: int = 10, threshold: int = 2) -> dict[str, Any]:
    """Does combining signals rescue unique positives or bury exact matches?

    For one query: positives each branch found within its own depth, positives unique to a
    branch, union recall, and positives that were in a branch's top ``k`` but fell out of the
    fused top ``k`` ("buried")."""
    relevant = {c for c, g in qrels.items() if g >= threshold}
    found = {name: relevant.intersection(cases) for name, cases in branch_cases.items()}
    union = set().union(*found.values()) if found else set()
    fused_top = set(distinct(fused)[:k])
    out: dict[str, Any] = {
        "known_positives": len(relevant), "union_positives": len(union),
        "union_recall": len(union) / len(relevant) if relevant else None,
        "fused_positives_in_top_k": len(relevant & fused_top), "branches": {},
    }
    for name, cases in branch_cases.items():
        others = set().union(*(v for n, v in found.items() if n != name)) if len(found) > 1 else set()
        top = set(distinct(cases)[:k])
        out["branches"][name] = {
            "positives": len(found[name]), "unique_positives": len(found[name] - others),
            "positives_in_own_top_k": len(relevant & top),
            "buried_by_fusion": len((relevant & top) - fused_top),
            "rescued_by_fusion": len((relevant & fused_top) - top),
        }
    return out


def neighbour_overlap(exact: Sequence[str], approximate: Sequence[str], k: int = 10) -> dict[str, Any]:
    """Loss that comes from index approximation alone: same vectors, distance and filters."""
    e, a = distinct(exact)[:k], distinct(approximate)[:k]
    return {"k": k, "overlap@k": len(set(e) & set(a)) / len(e) if e else None, "identical_order": e == a,
            "missing_from_approximate": [c for c in e if c not in a]}


def truncation_exposure(documents: list[dict[str, Any]], limit: int, count_tokens: Callable[[str], int],
                        evidence_offsets: dict[str, list[int]] | None = None) -> dict[str, Any]:
    """Share of documents — and of relevant evidence — beyond an encoder's input limit.

    ``documents``: ``{"id", "text"}``.  ``evidence_offsets[id]`` lists the token position at
    which each annotated piece of relevant evidence starts; evidence starting at or after
    ``limit`` cannot influence a whole-record dense representation."""
    lengths = {d["id"]: count_tokens(d["text"]) for d in documents}
    over = [i for i, n in lengths.items() if n > limit]
    tokens_total = sum(lengths.values())
    tokens_beyond = sum(max(0, n - limit) for n in lengths.values())
    out: dict[str, Any] = {
        "limit_tokens": limit, "n_documents": len(documents), "documents_over_limit": len(over),
        "share_documents_over_limit": len(over) / len(documents) if documents else None,
        "share_tokens_beyond_limit": tokens_beyond / tokens_total if tokens_total else None,
        "relevant_evidence_beyond_limit": None,
    }
    if evidence_offsets is not None:
        positions = [p for offsets in evidence_offsets.values() for p in offsets]
        beyond = sum(1 for p in positions if p >= limit)
        out["relevant_evidence_beyond_limit"] = {
            "n_evidence": len(positions), "n_beyond": beyond,
            "share": beyond / len(positions) if positions else None}
    return out


# --------------------------------------------------------------------------- #
# Modalities
# --------------------------------------------------------------------------- #
def modality_analysis(per_query: dict[str, dict[str, Any]], modalities: tuple[str, ...], metric: str = "ndcg@10",
                      ) -> dict[str, Any]:
    """Paired complete-case analysis and a separate all-eligible analysis.

    ``per_query[q] = {"available": {modality: bool}, "scores": {config: metric value | None}}``
    where ``available`` describes the QUERY case.  Complete-case: only queries that have every
    modality — isolates incremental information on comparable cases.  All-eligible: every
    query — measures the missing-modality policy.  Subgroup sizes are always reported."""
    complete = {q: row for q, row in per_query.items() if all(row["available"].get(m) for m in modalities)}
    configs = sorted({c for row in per_query.values() for c in row["scores"]})

    def summarise(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_queries": len(rows)}
        for config in configs:
            values = [row["scores"][config] for row in rows.values() if row["scores"].get(config) is not None]
            out[config] = {"mean": sum(values) / len(values) if values else None, "n": len(values)}
        return out

    availability = {m: sum(1 for row in per_query.values() if row["available"].get(m)) for m in modalities}
    return {"metric": metric, "modalities": list(modalities), "modality_availability": availability,
            "n_queries": len(per_query), "complete_case": summarise(complete),
            "all_eligible": summarise(per_query),
            "incomplete_only": summarise({q: r for q, r in per_query.items() if q not in complete})}


def rank_shift(full: Sequence[str], masked: Sequence[str], k: int = 10) -> dict[str, Any]:
    """How much does masking ONE modality move the top ``k``?"""
    a, b = distinct(full)[:k], distinct(masked)[:k]
    position = {c: i for i, c in enumerate(b)}
    moved = [abs(i - position[c]) for i, c in enumerate(a) if c in position]
    return {"k": k, "overlap@k": len(set(a) & set(b)) / len(a) if a else None,
            "mean_abs_rank_change_of_survivors": sum(moved) / len(moved) if moved else None,
            "dropped": [c for c in a if c not in position]}


def missingness_confound(ranked: Sequence[str], has_modality: dict[str, bool], query_has: bool, k: int = 10,
                         base_rate: float | None = None) -> dict[str, Any]:
    """Is missingness itself driving similarity?  Compares the share of top-``k`` cases whose
    modality availability equals the query's with the base rate in the eligible corpus.  An
    absent modality is never evidence of an absent finding."""
    top = distinct(ranked)[:k]
    same = sum(1 for c in top if has_modality.get(c, False) == query_has)
    if base_rate is None and has_modality:
        base_rate = sum(1 for v in has_modality.values() if v == query_has) / len(has_modality)
    share = same / len(top) if top else None
    return {"k": k, "same_availability_share": share, "base_rate": base_rate,
            "excess_over_base_rate": None if share is None or base_rate is None else share - base_rate}


def dcg_gain_table(max_grade: int = 3) -> dict[int, float]:
    """The gain used everywhere: 2^grade - 1."""
    return {g: gain(g) for g in range(max_grade + 1)}
