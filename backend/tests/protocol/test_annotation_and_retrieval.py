"""Benchmark construction (design section 4) and retrieval diagnosis (design section 5).

The reviewer labels used here exist only inside these tests: they are constructed inputs that
exercise the tooling.  No label of this file is, or stands in for, a clinician's judgment."""

from __future__ import annotations

import math

import pytest

from app.evaluation.protocol import annotation as an
from app.evaluation.protocol import retrieval_diagnosis as rd
from app.evaluation.retrieval_metrics import evaluate_query


# --------------------------------------------------------------------------- pooling
def _runs() -> dict[str, dict[str, list[str]]]:
    return {"bm25": {"q1": ["c1", "c2", "c3"], "q2": ["c4", "c5", "c6"]},
            "dense": {"q1": ["c2", "c3", "c7"], "q2": ["c4", "c8", "c9"]}}


def test_the_review_budget_is_the_deduplicated_union_not_systems_times_depth() -> None:
    tasks, _provenance, procedure = an.build_review_pool(_runs(), depth=3)
    assert procedure["review_budget_tasks"] == len(tasks) == 4 + 5      # q1: c1 c2 c3 c7; q2: c4 c5 c6 c8 c9
    assert procedure["naive_budget_tasks"] == 2 * 3 * 2
    assert procedure["union_size_per_query"] == {"min": 4, "max": 5, "mean": 4.5}
    assert procedure["outside_pool_sample"].startswith("not drawn")


def test_review_tasks_are_blinded_and_provenance_is_kept_apart() -> None:
    tasks, provenance, _ = an.build_review_pool(_runs(), depth=3)
    for task in tasks:
        assert not {"system", "systems", "score", "rank"} & set(task)
        assert task["relevance_grade"] is None                      # nothing is pre-filled
    by_pair = {(p["query_id"], p["candidate_case_id"]): p for p in provenance}
    assert sorted(by_pair[("q1", "c2")]["systems"]) == ["bm25", "dense"]


def test_the_outside_pool_sample_is_drawn_with_its_inclusion_probability() -> None:
    eligible = {"q1": [f"c{i}" for i in range(1, 21)], "q2": [f"c{i}" for i in range(1, 21)]}
    tasks, provenance, procedure = an.build_review_pool(_runs(), eligible, depth=3, outside_sample=4)
    outside = [p for p in provenance if p.get("outside_pool_sample")]
    assert procedure["n_outside_pool_tasks"] == len(outside) == 8
    pooled = {("q1", c) for c in ("c1", "c2", "c3", "c7")} | {("q2", c) for c in ("c4", "c5", "c6", "c8", "c9")}
    assert not {(p["query_id"], p["candidate_case_id"]) for p in outside} & pooled
    assert {p["inclusion_probability"] for p in outside if p["query_id"] == "q1"} == {4 / 16}
    assert {p["inclusion_probability"] for p in outside if p["query_id"] == "q2"} == {4 / 15}
    # an outside-pool item cannot be recognised by its position: positions are a permutation
    q1 = sorted(t["presentation_order"] for t in tasks if t["query_id"] == "q1")
    assert q1 == list(range(1, 9))
    again, _, _ = an.build_review_pool(_runs(), eligible, depth=3, outside_sample=4)
    assert tasks == again                                               # seeded, reproducible


def test_the_blind_spot_estimate_needs_labels_and_reports_its_sample() -> None:
    assert an.blind_spot_estimate([{"relevance_grade": None}] * 3) == {
        "n_sampled": 3, "n_judged": 0, "n_relevant": 0, "relevant_share": None}
    labelled = [{"relevance_grade": g} for g in (0, 0, 1, 2, 3)] + [{"relevance_grade": None}]
    report = an.blind_spot_estimate(labelled)
    assert report["n_judged"] == 5 and report["n_relevant"] == 2 and report["relevant_share"] == pytest.approx(0.4)


# --------------------------------------------------------------------------- evidence annotations
def test_alternatives_and_joint_sets_are_separate_relationships() -> None:
    note = an.EvidenceAnnotation("q", "c", "d-dimer higher than in the query case",
                                 alternatives=["rep1", "rep1_addendum"], joint_sets=[["lab_q", "lab_c"]])
    assert note.evidence_sets() == (("rep1",), ("rep1_addendum",), ("lab_q", "lab_c"))
    assert note.validate() == []
    assert an.EvidenceAnnotation("q", "c", "f").validate()                         # nothing recorded
    assert an.EvidenceAnnotation("q", "c", "f", joint_sets=[["only_one"]]).validate()


# --------------------------------------------------------------------------- agreement
def test_weighted_kappa_on_hand_computed_cases() -> None:
    assert an.weighted_kappa([]) is None
    assert an.weighted_kappa([(0, 0), (1, 1), (2, 2), (3, 3)]) == pytest.approx(1.0)
    assert an.weighted_kappa([(2, 2), (2, 2)]) == 1.0                   # one category: no expected disagreement
    # two raters, two items, opposite extremes: observed weighted disagreement 1, expected 0.5 -> kappa -1
    assert an.weighted_kappa([(0, 3), (3, 0)]) == pytest.approx(-1.0)
    # 4 items: (0,0) (3,3) (0,3) (3,3); margins a = {0: .5, 3: .5}, b = {0: .25, 3: .75}
    # observed = 0.25; expected = 0.5*0.75 + 0.5*0.25 = 0.5 -> kappa = 0.5 (linear and quadratic agree on 0 vs 3)
    pairs = [(0, 0), (3, 3), (0, 3), (3, 3)]
    assert an.weighted_kappa(pairs, weights="quadratic") == pytest.approx(0.5)
    assert an.weighted_kappa(pairs, weights="linear") == pytest.approx(0.5)
    # a near miss costs less than a far miss under quadratic weights
    near, far = [(0, 0), (3, 3), (2, 3), (1, 0)], [(0, 0), (3, 3), (0, 3), (3, 0)]
    assert an.weighted_kappa(near) > an.weighted_kappa(far)
    with pytest.raises(ValueError):
        an.weighted_kappa(pairs, weights="cubic")


def _double_labels() -> list[dict]:
    rows = []
    for case, (a, b), category in (("c1", (3, 3), "A"), ("c2", (2, 1), "A"), ("c3", (0, 0), "C"), ("c4", (1, 3), "C")):
        rows.append({"query_id": "q", "candidate_case_id": case, "reviewer_id": "r1", "relevance_grade": a,
                     "query_category": category})
        rows.append({"query_id": "q", "candidate_case_id": case, "reviewer_id": "r2", "relevance_grade": b,
                     "query_category": category})
    rows.append({"query_id": "q", "candidate_case_id": "c5", "reviewer_id": "r1", "relevance_grade": 2})
    rows.append({"query_id": "q", "candidate_case_id": "c6", "reviewer_id": "r1", "relevance_grade": None})
    return rows


def test_agreement_report_counts_only_double_labelled_items() -> None:
    report = an.agreement_report(_double_labels())
    assert report["n_double_labelled"] == 4 and report["n_single_labelled"] == 1
    assert report["exact_agreement"] == pytest.approx(0.5)
    assert report["usable_vs_unusable_disagreements"] == 2          # (2,1) and (1,3) straddle the threshold
    assert report["confusion_matrix"][2][1] == 1 and report["confusion_matrix"][1][3] == 1
    assert report["by_category"] == {"A": {"n": 2, "exact_agreement": 0.5, "disagreements": 1},
                                     "C": {"n": 2, "exact_agreement": 0.5, "disagreements": 1}}
    assert report["grade_prevalence"] == {0: 2, 1: 2, 2: 1, 3: 3}


def test_adjudication_keeps_both_labels_and_never_averages() -> None:
    final, summary = an.adjudicate_labels(
        _double_labels(), {("q", "c2"): {"relevance_grade": 2, "reviewer_id": "senior", "rationale": "both lobes"}})
    by_case = {row["candidate_case_id"]: row for row in final}
    assert by_case["c1"]["adjudication_status"] == "agreed" and by_case["c1"]["relevance_grade"] == 3
    assert by_case["c2"]["adjudication_status"] == "adjudicated" and by_case["c2"]["relevance_grade"] == 2
    assert [l["relevance_grade"] for l in by_case["c2"]["individual_labels"]] == [2, 1]     # raw labels retained
    assert by_case["c2"]["adjudication_rationale"] == "both lobes"
    # an unresolved disagreement is UNJUDGED - not the mean (2) and not zero
    assert by_case["c4"]["adjudication_status"] == "needs_adjudication" and by_case["c4"]["relevance_grade"] is None
    assert by_case["c5"]["adjudication_status"] == "single_reviewer"
    assert by_case["c6"]["adjudication_status"] == "unjudged"
    assert summary["status"] == {"adjudicated": 1, "agreed": 2, "needs_adjudication": 1, "single_reviewer": 1,
                                 "unjudged": 1}


def test_only_reviewed_labels_enter_the_primary_estimate() -> None:
    final, _ = an.adjudicate_labels(_double_labels(), {("q", "c2"): {"relevance_grade": 2}})
    weak = [{"query_id": "q", "candidate_case_id": "w1", "relevance_grade": 3, "label_source": "synthetic_rubric"},
            {"query_id": "q", "candidate_case_id": "w2", "relevance_grade": 3, "label_source": "llm"},
            {"query_id": "q", "candidate_case_id": "w3", "relevance_grade": 3}]         # no declared source
    kept, report = an.primary_labels(final + weak)
    assert sorted(r["candidate_case_id"] for r in kept) == ["c1", "c2", "c3", "c5"]
    assert report["excluded_by_reason"] == {"label_source:unjudged": 2, "label_source:synthetic_rubric": 1,
                                            "label_source:llm": 1, "label_source:undeclared": 1}
    nothing, empty = an.primary_labels(weak)
    assert nothing == [] and empty["primary_estimate_available"] is False


# --------------------------------------------------------------------------- unit of analysis
def test_repeated_studies_of_one_patient_are_counted_as_one_patient() -> None:
    patient_of = {"c1": "p1", "c2": "p1", "c3": "p2", "c4": "p3"}
    assert rd.patient_level(["c1", "c2", "c3", "c4"], patient_of) == ["p1", "p2", "p3"]
    audit = rd.unit_audit(["c1", "c2", "c3", "c3", "c4"], patient_of, k=5)
    assert audit["distinct_cases"] == 4 and audit["unique_patients"] == 3
    assert audit["repeated_patient_slots"] == 1 and audit["duplicate_case_slots"] == 1


def test_the_worked_example_of_the_design_three_of_five_and_six_of_ten() -> None:
    """Design section 5: a top ten with three judged hits among five known positives has
    judged-pool recall 3/5; with four unjudged results coverage is 6/10."""
    ranked = [f"c{i}" for i in range(10)]
    qrels = {"c0": 3, "c1": 2, "c2": 2, "c3": 0, "c4": 1, "c5": 0,           # six judged results, three hits
             "elsewhere1": 3, "elsewhere2": 2}                                # two known positives not returned
    summary = rd.judged_pool_summary(ranked, qrels, k=10)
    assert (summary["judged_hits"], summary["known_positives"]) == (3, 5)
    assert summary["judged_pool_recall"] == pytest.approx(3 / 5)
    assert (summary["judged_in_top_k"], summary["unjudged_in_top_k"]) == (6, 4)
    assert summary["judged_coverage"] == pytest.approx(6 / 10)
    assert summary["full_corpus_recall"] is None                              # not identifiable from a pool


def test_precision_divides_by_k_even_when_fewer_were_returned() -> None:
    summary = rd.judged_pool_summary(["a", "b"], {"a": 3, "b": 3}, k=10)
    assert summary["precision_at_k"] == pytest.approx(2 / 10) and summary["judged_coverage"] == 1.0
    assert rd.judged_pool_summary([], {"a": 3}, k=10)["judged_coverage"] is None
    assert rd.judged_pool_summary(["a"], {"a": 0}, k=10)["judged_pool_recall"] is None    # no known positive


# --------------------------------------------------------------------------- nDCG and unjudged items
def test_ndcg_uses_the_gain_and_discount_of_the_design() -> None:
    ranked, qrels = ["a", "b", "c"], {"a": 1, "b": 3, "c": 2}
    dcg = (2**1 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3) + (2**2 - 1) / math.log2(4)
    idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    assert rd.reference_ndcg(ranked, qrels, 10) == pytest.approx(dcg / idcg)
    assert evaluate_query(ranked, qrels, (10,), 2, "non_relevant")["ndcg@10"] == pytest.approx(dcg / idcg)
    assert rd.reference_ndcg(ranked, {"a": 0}, 10) is None                    # zero ideal gain: undefined, not 0


def test_duplicates_are_removed_before_scoring() -> None:
    qrels = {"a": 3, "b": 2}
    assert rd.reference_ndcg(["a", "a", "a", "b"], qrels, 10) == pytest.approx(rd.reference_ndcg(["a", "b"], qrels, 10))


def test_zero_gain_and_condensed_policies_are_reported_side_by_side() -> None:
    per_query = {
        "judged": (["a", "b"], {"a": 3, "b": 0}),
        "with_unjudged": (["u1", "a", "u2"], {"a": 3}),               # unjudged cases above the positive
        "no_positive": (["a"], {"a": 0, "b": 1}),
        "no_judgment": (["a"], {}),
    }
    report = rd.unjudged_policy_comparison(per_query, k=10)
    assert report["n_scored_queries"] == 2
    assert report["queries_without_positive_judgments"] == ["no_positive"]
    assert report["queries_without_judgments"] == ["no_judgment"]
    row = report["per_query"]["with_unjudged"]
    assert row["zero_gain"] == pytest.approx(1 / math.log2(3))        # the positive sits at rank 2
    assert row["condensed"] == pytest.approx(1.0)                     # unjudged removed: it is first
    assert row["judged_coverage"] == pytest.approx(1 / 3)
    assert report["policy_gap"] == pytest.approx((1.0 - 1 / math.log2(3)) / 2)


def test_the_production_metrics_agree_with_the_independent_implementation() -> None:
    per_query = {
        "q1": (["a", "b", "c", "d"], {"a": 3, "c": 2, "x": 2, "d": 0}),
        "q2": (["u", "v", "w"], {"w": 1, "z": 3}),
        "q3": (["m", "m", "n"], {"m": 2, "n": 3}),
        "q4": (["a"], {}),
    }
    report = rd.cross_check_metrics(per_query, k=10)
    assert report["n_comparisons"] == 12 and report["consistent"], report["disagreements"]
    assert report["ir_measures"]["status"] in ("executed", "not_executed")
    if report["ir_measures"]["status"] == "executed":
        assert report["ir_measures"]["consistent"], report["ir_measures"]["mismatches"]


# --------------------------------------------------------------------------- fusion, approximation, truncation
def test_branch_contributions_show_rescued_and_buried_positives() -> None:
    qrels = {"both": 3, "only_lexical": 2, "only_dense": 2, "noise": 0}
    report = rd.branch_contributions(
        {"bm25": ["both", "only_lexical", "noise"], "dense": ["only_dense", "both"]},
        fused=["both", "only_dense", "noise"], qrels=qrels, k=3)
    assert report["known_positives"] == 3 and report["union_positives"] == 3 and report["union_recall"] == 1.0
    assert report["fused_positives_in_top_k"] == 2
    assert report["branches"]["bm25"] == {"positives": 2, "unique_positives": 1, "positives_in_own_top_k": 2,
                                          "buried_by_fusion": 1, "rescued_by_fusion": 1}
    assert report["branches"]["dense"]["buried_by_fusion"] == 0 and report["branches"]["dense"]["unique_positives"] == 1


def test_neighbour_overlap_isolates_approximation_loss() -> None:
    exact = [f"c{i}" for i in range(10)]
    same = rd.neighbour_overlap(exact, exact)
    assert same["overlap@k"] == 1.0 and same["identical_order"]
    lossy = rd.neighbour_overlap(exact, [*exact[:8], "x", "y"])
    assert lossy["overlap@k"] == pytest.approx(0.8) and lossy["missing_from_approximate"] == ["c8", "c9"]
    assert rd.neighbour_overlap([], ["a"])["overlap@k"] is None


def test_truncation_exposure_counts_documents_tokens_and_evidence_beyond_the_limit() -> None:
    docs = [{"id": "short", "text": "a " * 10}, {"id": "long", "text": "a " * 30}]
    report = rd.truncation_exposure(docs, limit=20, count_tokens=lambda t: len(t.split()),
                                    evidence_offsets={"short": [3], "long": [5, 20, 28]})
    assert report["documents_over_limit"] == 1 and report["share_documents_over_limit"] == 0.5
    assert report["share_tokens_beyond_limit"] == pytest.approx(10 / 40)
    assert report["relevant_evidence_beyond_limit"] == {"n_evidence": 4, "n_beyond": 2, "share": 0.5}
    assert rd.truncation_exposure(docs, 20, lambda t: len(t.split()))["relevant_evidence_beyond_limit"] is None


# --------------------------------------------------------------------------- modalities
def test_complete_case_and_all_eligible_analyses_are_separate() -> None:
    per_query = {
        "complete1": {"available": {"text": True, "lab": True}, "scores": {"full": 0.8, "no_lab": 0.6}},
        "complete2": {"available": {"text": True, "lab": True}, "scores": {"full": 0.6, "no_lab": 0.6}},
        "no_lab": {"available": {"text": True, "lab": False}, "scores": {"full": 0.2, "no_lab": 0.2}},
        "failed": {"available": {"text": True, "lab": False}, "scores": {"full": None, "no_lab": 0.4}},
    }
    report = rd.modality_analysis(per_query, ("text", "lab"))
    assert report["modality_availability"] == {"text": 4, "lab": 2}
    assert report["complete_case"]["n_queries"] == 2
    assert report["complete_case"]["full"] == {"mean": pytest.approx(0.7), "n": 2}
    assert report["all_eligible"]["full"] == {"mean": pytest.approx(1.6 / 3), "n": 3}   # n is shown: one is missing
    assert report["incomplete_only"]["no_lab"] == {"mean": pytest.approx(0.3), "n": 2}


def test_rank_shift_and_the_missingness_confound() -> None:
    shift = rd.rank_shift(["a", "b", "c", "d"], ["b", "a", "c", "x"], k=4)
    assert shift["overlap@k"] == pytest.approx(0.75) and shift["dropped"] == ["d"]
    assert shift["mean_abs_rank_change_of_survivors"] == pytest.approx(2 / 3)
    has_lab = {f"c{i}": i < 5 for i in range(10)}                        # half of the corpus has a laboratory value
    confounded = rd.missingness_confound([f"c{i}" for i in range(5, 10)], has_lab, query_has=False, k=5)
    assert confounded["same_availability_share"] == 1.0 and confounded["base_rate"] == 0.5
    assert confounded["excess_over_base_rate"] == pytest.approx(0.5)
    neutral = rd.missingness_confound(["c0", "c5", "c1", "c6"], has_lab, query_has=False, k=4)
    assert neutral["excess_over_base_rate"] == pytest.approx(0.0)
