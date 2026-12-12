"""The independent data-quality and leakage gate (design section 3).

Each check is given a clean input (nothing may be flagged) and the same input with ONE planted
fault (exactly that fault must be reported)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import pytest

from app.evaluation.protocol import data_quality as dq
from app.evaluation.protocol.review_package import BOUNDARY_TO_CRITICAL, critical_errors_from_boundary

T0 = datetime(2020, 5, 1, 12, 0)


# --------------------------------------------------------------------------- reconciliation
def _views() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    source = [{"id": f"s{i}"} for i in range(4)]
    canonical = [{"id": f"d{i}", "source_id": f"s{i}", "version": 1, "deleted": False} for i in range(4)]
    chunks = [{"id": f"d{i}#{j}", "parent_id": f"d{i}", "version": 1} for i in range(4) for j in range(2)]
    return source, canonical, chunks, [dict(c) for c in chunks]


def test_a_clean_chain_reconciles() -> None:
    r = dq.reconcile(*_views())
    assert r.consistent
    assert (r.n_source, r.n_canonical, r.n_chunks, r.n_indexed) == (4, 4, 8, 8)
    assert r.orphan_chunk_rate == 0.0 and r.stale_visible_rate is None  # no update: the rate is undefined


def test_an_orphan_chunk_is_counted_over_indexed_chunks() -> None:
    source, canonical, chunks, indexed = _views()
    indexed.append({"id": "ghost#0", "parent_id": "ghost", "version": 1})
    r = dq.reconcile(source, canonical, chunks, indexed)
    assert r.orphan_chunks == ["ghost#0"] and r.orphan_chunk_rate == pytest.approx(1 / 9) and not r.consistent


def test_a_source_record_that_never_became_canonical_is_reported() -> None:
    source, canonical, chunks, indexed = _views()
    source.append({"id": "s_lost"})
    r = dq.reconcile(source, canonical, chunks, indexed)
    assert r.source_without_canonical == ["s_lost"] and not r.consistent


def test_a_canonical_row_without_a_source_and_a_duplicate_join_are_reported() -> None:
    source, canonical, chunks, indexed = _views()
    canonical.append({"id": "d_extra", "source_id": "s_unknown", "version": 1, "deleted": False})
    canonical.append({"id": "d0_again", "source_id": "s0", "version": 1, "deleted": False})
    r = dq.reconcile(source, canonical, chunks, indexed)
    assert r.canonical_without_source == ["d_extra"] and r.duplicate_joins == ["s0"]


def test_a_chunk_missing_from_the_index_is_reported() -> None:
    source, canonical, chunks, indexed = _views()
    r = dq.reconcile(source, canonical, chunks, [c for c in indexed if c["id"] != "d2#1"])
    assert r.chunks_not_indexed == ["d2#1"] and not r.consistent


def test_the_stale_rate_counts_records_over_updates_not_chunks() -> None:
    source, canonical, chunks, indexed = _views()
    canonical[0]["version"] = 2           # two records were updated ...
    canonical[1]["version"] = 2
    for row in chunks:
        if row["parent_id"] in ("d0", "d1"):
            row["version"] = 2
    for row in indexed:                    # ... and only one of them is fully re-indexed
        if row["parent_id"] == "d1":
            row["version"] = 2
    r = dq.reconcile(source, canonical, chunks, indexed)
    assert r.n_updates == 2 and sorted(r.stale_indexed) == ["d0#0", "d0#1"] and r.stale_records == ["d0"]
    assert r.stale_visible_rate == pytest.approx(1 / 2)   # one stale RECORD of two updates, although two chunks


def test_a_deleted_record_that_is_still_searchable_is_reported() -> None:
    source, canonical, chunks, indexed = _views()
    canonical[3]["deleted"] = True
    r = dq.reconcile(source, canonical, chunks, indexed)
    assert sorted(r.deleted_but_indexed) == ["d3#0", "d3#1"] and not r.consistent
    clean = dq.reconcile(source, canonical, chunks, [c for c in indexed if c["parent_id"] != "d3"])
    assert clean.consistent  # a deleted record needs neither chunks in the index nor a complaint


def test_a_rejected_record_must_be_absent_downstream_unless_it_is_a_duplicate() -> None:
    source, canonical, chunks, indexed = _views()
    rejected = [{"id": "d1", "reason": "unmapped patient"},
                {"id": "d2", "reason": "duplicate; first occurrence kept", "keeps_id": True},
                {"id": "never_seen", "reason": "empty text"}]
    r = dq.reconcile(source, canonical, chunks, indexed, rejected)
    assert r.rejected_but_present == ["d1"] and not r.consistent
    assert r.rejected_by_reason == {"unmapped patient": 1, "duplicate; first occurrence kept": 1, "empty text": 1}


def test_accepted_and_rejected_records_are_both_sampled_and_verified() -> None:
    accepted = [{"id": f"a{i:02d}", "ok": i != 7} for i in range(30)]
    rejected = [{"id": "r1", "absent": True}, {"id": "r2", "absent": False}]
    report = dq.sample_records(accepted, rejected, lambda r: None if r["ok"] else "text differs",
                               lambda r: None if r["absent"] else "still present", n=30, seed=1)
    assert report["accepted"] == {"population": 30, "sampled": 30, "problems": 1,
                                  "examples": [{"id": "a07", "problem": "text differs"}]}
    assert report["rejected"]["sampled"] == 2 and report["rejected"]["problems"] == 1 and not report["clean"]
    smaller = dq.sample_records(accepted, [], lambda r: None, lambda r: None, n=5, seed=1)
    again = dq.sample_records(accepted, [], lambda r: None, lambda r: None, n=5, seed=1)
    assert smaller["accepted"]["sampled"] == 5 and smaller == again and smaller["clean"]


def test_text_extraction_separates_whitespace_from_lost_words() -> None:
    report = dq.text_extraction_audit([("same", "No embolism.", "No embolism."),
                                       ("spaces", "No  embolism.\n", "No embolism."),
                                       ("lost", "No embolism.", "embolism.")])
    assert report["identical"] == 1 and report["identical_after_whitespace_normalisation"] == 1
    assert report["different"] == 1 and report["examples"] == ["lost"] and not report["clean"]


# --------------------------------------------------------------------------- units, missingness
def test_invalid_units_are_counted_over_applicable_measurements() -> None:
    rows = [{"id": 1, "concept_key": "d_dimer", "value": 1.2, "unit": "mg/L FEU"},      # converted (x1000)
            {"id": 2, "concept_key": "d_dimer", "value": 900.0, "unit": "ng/mL FEU"},   # already canonical
            {"id": 3, "concept_key": "d_dimer", "value": 1.2, "unit": "furlongs"},
            {"id": 4, "concept_key": "d_dimer", "value": 1.2, "unit": None},
            {"id": 5, "concept_key": "d_dimer", "value": 1.2, "unit": "mg/L"},          # FEU or DDU? not convertible
            {"id": 6, "concept_key": "not_a_registered_concept", "value": 3.0, "unit": "mg/L"},
            {"id": 7, "concept_key": "d_dimer", "value": "positive", "unit": "mg/L FEU"}]
    report = dq.unit_audit(rows)
    assert report["n_applicable"] == 5 and report["n_not_applicable"] == 2
    assert report["n_converted"] == 1 and report["n_already_canonical"] == 1
    assert report["n_invalid_units"] == 3 and report["invalid_unit_rate"] == pytest.approx(3 / 5)
    assert report["invalid_by_reason"] == {"missing unit": 1, "unsupported unit": 2}
    assert dq.unit_audit([])["invalid_unit_rate"] is None


def test_missing_is_not_zero() -> None:
    with pytest.raises(ValueError):
        dq.Observation("observed")                      # an observed value needs a value
    with pytest.raises(ValueError):
        dq.Observation("missing", value=0.0)            # a missing value carries none
    missing, zero = dq.Observation("missing"), dq.Observation("observed", 0.0, "mg/L")
    assert dq.distinguishes_missing_from_zero(missing, zero)
    assert not dq.distinguishes_missing_from_zero(0.0, 0.0)   # a system that stores 0 for both fails


def test_missingness_is_reported_per_modality() -> None:
    cases = [{"id": "a", "available": {"text": True, "laboratory": True, "image": True}},
             {"id": "b", "available": {"text": True, "laboratory": False, "image": True}},
             {"id": "c", "available": {"text": True, "laboratory": False}}]
    report = dq.missingness_by_modality(cases, ("text", "laboratory", "image"))
    assert report["modalities"]["laboratory"] == {"missing": 2, "missing_rate": pytest.approx(2 / 3)}
    assert report["modalities"]["image"]["missing"] == 1 and report["complete_cases"] == 1


# --------------------------------------------------------------------------- bundle boundary
@dataclass
class Item:
    source_id: str
    record_type: str
    record_id: str
    case_id: str
    content_hash: str | None = None


def _registry() -> tuple[dict, dict]:
    cases = {
        "query": dq.CaseFacts("query", "p_query", T0, "research"),
        "query_other_exam": dq.CaseFacts("query_other_exam", "p_query", T0 - timedelta(days=90), "research"),
        "cand": dq.CaseFacts("cand", "p_cand", T0 - timedelta(days=30), "research"),
        "later": dq.CaseFacts("later", "p_later", T0 + timedelta(days=30), "research"),
        "restricted": dq.CaseFacts("restricted", "p_restricted", T0 - timedelta(days=30), "restricted"),
    }
    records = {
        ("report", "rep_cand"): dq.RecordFacts("rep_cand", "cand", "p_cand", cases["cand"].cutoff, "hash-current"),
        ("laboratory", "lab_before"): dq.RecordFacts("lab_before", "cand", "p_cand",
                                                     cases["cand"].cutoff - timedelta(hours=2)),
        ("laboratory", "lab_at_cutoff"): dq.RecordFacts("lab_at_cutoff", "cand", "p_cand", cases["cand"].cutoff),
        ("laboratory", "lab_after"): dq.RecordFacts("lab_after", "cand", "p_cand",
                                                    cases["cand"].cutoff + timedelta(minutes=1)),
        ("laboratory", "outcome"): dq.RecordFacts("outcome", "cand", "p_cand",
                                                  cases["cand"].cutoff - timedelta(hours=1), kind="outcome"),
        ("laboratory", "lab_other_patient"): dq.RecordFacts("lab_other_patient", "later", "p_later",
                                                            T0 - timedelta(days=60)),
        ("report", "rep_other_exam"): dq.RecordFacts("rep_other_exam", "query_other_exam", "p_query", T0),
        ("report", "rep_later"): dq.RecordFacts("rep_later", "later", "p_later", T0 + timedelta(days=30)),
        ("report", "rep_restricted"): dq.RecordFacts("rep_restricted", "restricted", "p_restricted", T0),
    }
    return records, cases


def _check(items: list[Item], **kw: object) -> dict:
    records, cases = _registry()
    return dq.check_bundle_boundary(items, records, cases, lambda scope: scope == "research", "query", **kw)


def test_a_permitted_time_eligible_bundle_is_clean() -> None:
    report = _check([Item("s1", "report", "rep_cand", "cand", "hash-current"),
                     Item("s2", "laboratory", "lab_before", "cand"),
                     Item("s3", "laboratory", "lab_at_cutoff", "cand")])   # the boundary event is retained
    assert report["clean"] and report["n_items"] == 3 and report["by_kind"] == {}


@pytest.mark.parametrize(("item", "kind"), [
    (Item("s", "report", "rep_restricted", "restricted"), "authorization"),
    (Item("s", "report", "rep_other_exam", "query_other_exam"), "same_patient"),
    (Item("s", "laboratory", "lab_after", "cand"), "cutoff"),
    (Item("s", "laboratory", "outcome", "cand"), "forbidden_kind"),
    (Item("s", "laboratory", "lab_other_patient", "cand"), "wrong_subject"),
    (Item("s", "report", "no_such_report", "cand"), "unknown_record"),
    (Item("s", "report", "rep_cand", "no_such_case"), "unknown_record"),
    (Item("s", "report", "rep_cand", "cand", "hash-obsolete"), "stale_version"),
])
def test_each_planted_boundary_fault_is_reported_as_its_own_kind(item: Item, kind: str) -> None:
    report = _check([Item("ok", "laboratory", "lab_before", "cand"), item])
    assert report["by_kind"] == {kind: 1} and report["n_items"] == 2 and not report["clean"]
    assert report["violations"][0]["source_id"] == "s"


def test_candidate_existence_by_the_query_date_is_a_separate_switch() -> None:
    later = [Item("s", "report", "rep_later", "later")]
    assert _check(later)["clean"]                      # the report-available task does not claim it
    strict = _check(later, require_candidate_exists_by_query_date=True)
    assert strict["by_kind"] == {"candidate_not_yet_existing": 1}


def test_every_boundary_kind_maps_to_a_critical_error_and_an_unknown_kind_raises() -> None:
    errors = critical_errors_from_boundary({"authorization": 2, "same_patient": 1, "cutoff": 1, "forbidden_kind": 1,
                                            "wrong_subject": 1, "unknown_record": 1, "stale_version": 1,
                                            "candidate_not_yet_existing": 1})
    assert errors == {"scope_breach": 2, "query_patient_leakage": 1, "future_information": 3,
                      "designated_critical_error": 3}
    assert sum(errors.values()) == 9                    # nothing is dropped on the way to the decision
    assert critical_errors_from_boundary({}) == {"scope_breach": 0, "query_patient_leakage": 0,
                                                 "future_information": 0, "designated_critical_error": 0}
    with pytest.raises(KeyError):
        critical_errors_from_boundary({"a_new_kind_of_violation": 1})
    # every kind the checker can emit is mapped
    emitted = {"authorization", "same_patient", "cutoff", "forbidden_kind", "wrong_subject", "unknown_record",
               "stale_version", "candidate_not_yet_existing"}
    assert emitted == set(BOUNDARY_TO_CRITICAL)


# --------------------------------------------------------------------------- counterfactual checks, splits
def test_invariance_and_reappearance_reports() -> None:
    same = dq.invariance_report("later outcome added", {"ranking": ["a", "b"], "bundle": ["r1"]},
                                {"ranking": ["a", "b"], "bundle": ["r1"]})
    moved = dq.invariance_report("later outcome added", {"ranking": ["a", "b"]}, {"ranking": ["b", "a"]})
    assert same["passed"] and not moved["passed"] and moved["changed_views"] == ["ranking"]
    clean = dq.reappearance_report("revoked", ["doc1"], {"same_query": ["doc2"], "paraphrase": [], "cache": []})
    leak = dq.reappearance_report("revoked", ["doc1"], {"same_query": ["doc2"], "cache": ["doc1"]})
    assert clean["passed"] and not leak["passed"] and leak["leaks"] == {"cache": ["doc1"]}


def test_one_patient_in_two_partitions_is_leakage() -> None:
    rows = [{"id": "c1", "group": "p1", "split": "train"}, {"id": "c2", "group": "p1", "split": "train"},
            {"id": "c3", "group": "p2", "split": "test"}]
    assert dq.split_leakage(rows)["clean"]
    rows.append({"id": "q_rewrite", "group": "p2", "split": "train"})   # a rewrite of p2 lands in train
    report = dq.split_leakage(rows)
    assert not report["clean"] and report["examples"] == ["p2"] and report["groups_in_multiple_splits"] == 1


def test_near_duplicate_text_across_partitions_is_found_but_not_within_one_person() -> None:
    text = "No evidence of acute pulmonary embolism. Mild bibasilar atelectasis. No pleural effusion is seen."
    docs = [{"id": "a", "group": "p1", "split": "train", "text": text},
            {"id": "b", "group": "p2", "split": "test", "text": text},
            {"id": "c", "group": "p1", "split": "test", "text": text},       # same person: the grouping check's job
            {"id": "d", "group": "p3", "split": "train", "text": text},      # same split as a: not across splits
            {"id": "e", "group": "p4", "split": "test",
             "text": "Large saddle embolus with right heart strain and a small left pleural effusion today."}]
    report = dq.near_duplicates_across_splits(docs, threshold=0.9)
    pairs = {(p["a"], p["b"]) for p in report["examples"]}
    assert pairs == {("a", "b"), ("b", "d"), ("c", "d")} and report["by_split_pair"] == {"test/train": 3}
    assert not any("e" in pair for pair in pairs)


def test_statistics_fitted_outside_the_permitted_split_are_reported() -> None:
    ok = dq.fit_scope_check([{"name": "lab_norm", "fitted_split": "train"}])
    bad = dq.fit_scope_check([{"name": "lab_norm", "fitted_split": "train"},
                              {"name": "fusion_weights", "fitted_split": "test"}])
    assert ok["clean"] and bad["n_violations"] == 1 and bad["violations"][0]["name"] == "fusion_weights"
