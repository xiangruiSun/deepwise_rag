"""Evidence levels, scorecards, the task contract and the required-fact funnel (design
sections 1, 2 and 6).  Pure functions on constructed inputs: every expected number below is
worked out by hand from the input, not copied from an earlier run."""

from __future__ import annotations

import pytest

from app.evaluation.protocol.evidence import (
    EVIDENCE_LEVELS,
    STAGE_CONTRACT,
    EvidenceLevel,
    Measurement,
    Scorecard,
    TaskOutcome,
    Track,
    level_for_data_kind,
    not_executed,
    ratio,
    task_success,
)
from app.evaluation.protocol.fact_tracking import (
    ContextItemView,
    RequiredFact,
    StagePresence,
    compare_context_policies,
    context_metrics,
    fact_funnel,
    position_sweep,
    replay_report,
)

FAB, SYN = EvidenceLevel.FABRICATED, EvidenceLevel.SYNTHETIC_ENTERPRISE


# --------------------------------------------------------------------------- tracks and levels
def test_five_evidence_levels_each_state_what_they_cannot_establish() -> None:
    assert len(EVIDENCE_LEVELS) == 5
    for spec in EVIDENCE_LEVELS.values():
        assert spec.valid_use and spec.boundary and spec.tracks


def test_a_scorecard_refuses_a_measurement_of_the_other_track() -> None:
    card = Scorecard(Track.PATIENT, "patient")
    card.add(ratio("x", 1, 2, Track.PATIENT, FAB))
    with pytest.raises(ValueError, match="refusing to add"):
        card.add(ratio("x", 1, 2, Track.ENTERPRISE, SYN))
    assert [m.name for m in card.measurements] == ["x"]


def test_an_evidence_level_cannot_be_attached_to_the_wrong_track() -> None:
    with pytest.raises(ValueError, match="does not belong"):
        Measurement("ndcg", 0.5, Track.PATIENT, SYN)
    with pytest.raises(ValueError, match="does not belong"):
        Measurement("ndcg", 0.5, Track.ENTERPRISE, EvidenceLevel.INSPECT_REVIEWED)


def test_data_kinds_map_to_levels_and_an_unknown_kind_is_refused() -> None:
    assert level_for_data_kind("synthetic") is FAB
    assert level_for_data_kind("corpus_synthetic") is SYN
    assert level_for_data_kind("inspect") is EvidenceLevel.INSPECT_REVIEWED
    with pytest.raises(ValueError):
        level_for_data_kind("something_new")


def test_an_empty_denominator_is_undefined_never_zero_or_one() -> None:
    m = ratio("rate", 0, 0, Track.PATIENT, FAB)
    assert m.value is None and m.status == "undefined" and m.reason


def test_a_value_cannot_be_reported_for_something_not_executed() -> None:
    m = not_executed("ndcg on reviewed labels", Track.PATIENT, EvidenceLevel.INSPECT_REVIEWED, "no reviewers")
    assert m.value is None and m.status == "not_executed"
    with pytest.raises(ValueError):
        Measurement("x", 0.9, Track.PATIENT, FAB, status="not_executed", reason="no data")
    with pytest.raises(ValueError):
        Measurement("x", None, Track.PATIENT, FAB)  # measured without a value
    with pytest.raises(ValueError):
        Measurement("x", None, Track.PATIENT, FAB, status="undefined")  # no reason


def test_the_rendered_scorecard_shows_counts_level_and_boundary_next_to_each_value() -> None:
    card = Scorecard(Track.ENTERPRISE, "Enterprise")
    card.add(ratio("leakage", 0, 40, Track.ENTERPRISE, SYN))
    card.add(not_executed("load test", Track.ENTERPRISE, SYN, "needs a running stack"))
    text = card.render()
    assert "0 / 40" in text and "synthetic_enterprise_corpus" in text
    assert "not_executed: needs a running stack" in text
    assert EVIDENCE_LEVELS[SYN].boundary in text
    assert card.as_dict()["evidence_levels"] == ["synthetic_enterprise_corpus"]


def test_the_stage_contract_has_the_seven_stages_of_the_design() -> None:
    assert [s["stage"] for s in STAGE_CONTRACT] == [
        "ingestion", "eligibility", "retrieval", "ranking", "context", "answer", "research_task"]


# --------------------------------------------------------------------------- task success
def _outcomes() -> list[TaskOutcome]:
    return [
        TaskOutcome("complete", True, True, requested_subjects=2, covered_subjects=2),
        TaskOutcome("one_side_only", True, True, requested_subjects=2, covered_subjects=1),
        TaskOutcome("gap_explained", True, True, requested_subjects=2, covered_subjects=1, explained_gaps=1),
        TaskOutcome("unsupported", True, True, requested_subjects=2, covered_subjects=2, unsupported_statements=1),
        TaskOutcome("refused_although_answerable", True, False, requested_subjects=2),
        TaskOutcome("right_refusal", False, False),
        TaskOutcome("answered_without_evidence", False, True),
        TaskOutcome("harness_lost_it", True, True, requested_subjects=2, covered_subjects=2, verifiable=False),
    ]


def test_task_success_follows_the_product_contract() -> None:
    by_id = {o.task_id: o.success for o in _outcomes()}
    assert by_id == {"complete": True, "one_side_only": False, "gap_explained": True, "unsupported": False,
                     "refused_although_answerable": False, "right_refusal": True,
                     "answered_without_evidence": False, "harness_lost_it": False}


def test_task_success_keeps_every_assigned_task_in_the_denominator() -> None:
    m = {x.name: x for x in task_success(_outcomes(), Track.PATIENT, FAB)}
    assert (m["task_success_all_assigned"].numerator, m["task_success_all_assigned"].denominator) == (3, 8)
    assert (m["task_success_answerable"].numerator, m["task_success_answerable"].denominator) == (2, 6)
    assert (m["task_success_insufficient_evidence"].numerator,
            m["task_success_insufficient_evidence"].denominator) == (1, 2)
    assert (m["false_refusal_rate"].numerator, m["false_refusal_rate"].denominator) == (1, 6)
    assert (m["unsafe_answer_rate"].numerator, m["unsafe_answer_rate"].denominator) == (1, 2)
    # the unverifiable trial counts AGAINST success and is counted on its own row
    assert (m["unverifiable_trials"].numerator, m["unverifiable_trials"].denominator) == (1, 8)


def test_refusing_everything_does_not_look_like_success() -> None:
    outcomes = [TaskOutcome(f"a{i}", True, False, requested_subjects=2) for i in range(9)]
    outcomes.append(TaskOutcome("n", False, False))
    m = {x.name: x for x in task_success(outcomes, Track.PATIENT, FAB)}
    assert m["task_success_insufficient_evidence"].value == 1.0  # the conditional rate looks perfect
    assert m["task_success_all_assigned"].value == pytest.approx(0.1)  # the reported total does not
    assert m["false_refusal_rate"].value == 1.0


# --------------------------------------------------------------------------- required-fact funnel
def _design_example() -> tuple[list[RequiredFact], dict[str, StagePresence]]:
    """The worked example of design section 6: 10 required facts, 9 retrieved, 8 after
    reranking, 5 in the final bundle, 4 supported in the answer."""
    facts = [RequiredFact(f"f{i}", "t", f"case{i}", "finding", ((f"r{i}",),)) for i in range(10)]
    presence = {"t": StagePresence(
        "t", eligible_source={f"r{i}" for i in range(10)}, retrieved_candidates={f"r{i}" for i in range(9)},
        reranked_cases={f"r{i}" for i in range(8)}, final_bundle={f"r{i}" for i in range(5)},
        supported_facts={f"f{i}" for i in range(4)})}
    return facts, presence


def test_the_funnel_reproduces_the_worked_example_of_the_design() -> None:
    funnel = fact_funnel(*_design_example())
    assert [row["alive"] for row in funnel["stages"]] == [10, 9, 8, 5, 4]
    assert funnel["supported_completeness"] == pytest.approx(4 / 10)
    assert funnel["largest_loss_stage"] == "final_bundle" and funnel["largest_loss"] == 3
    bundle = next(r for r in funnel["stages"] if r["stage"] == "final_bundle")
    assert bundle["fixed"] == pytest.approx(5 / 10)          # one fixed denominator
    assert bundle["conditional"] == pytest.approx(5 / 8)     # 3 of the 8 that reached it were lost
    assert funnel["stages"][-1]["conditional"] == pytest.approx(4 / 5)


def test_a_fact_that_reappears_after_a_loss_is_not_counted() -> None:
    fact = RequiredFact("f", "t", "case", "finding", (("r",),))
    presence = {"t": StagePresence("t", eligible_source={"r"}, retrieved_candidates=set(), reranked_cases={"r"},
                                   final_bundle={"r"}, supported_facts={"f"})}
    funnel = fact_funnel([fact], presence)
    assert [row["alive"] for row in funnel["stages"]] == [1, 0, 0, 0, 0]
    assert funnel["lost_at"] == {"f": "retrieved_candidates"}


def test_alternatives_suffice_alone_and_a_joint_set_needs_every_record() -> None:
    either = RequiredFact("either", "t", "c", "m", (("a",), ("b",)))
    joint = RequiredFact("joint", "t", "c", "m", (("a", "b"),))
    assert either.available_in({"b"}) and not joint.available_in({"b"})
    assert joint.available_in({"a", "b", "z"})


def test_a_task_without_evidence_stays_in_the_denominator() -> None:
    facts = [RequiredFact("f1", "seen", "c", "m", (("r1",),)), RequiredFact("f2", "lost_task", "c", "m", (("r2",),))]
    presence = {"seen": StagePresence("seen", {"r1"}, {"r1"}, {"r1"}, {"r1"}, {"f1"})}
    funnel = fact_funnel(facts, presence)
    assert funnel["n_required_facts"] == 2 and funnel["tasks_without_evidence"] == ["lost_task"]
    assert funnel["supported_completeness"] == pytest.approx(0.5)


def test_facts_that_must_remain_unknown_are_not_part_of_the_funnel() -> None:
    facts = [RequiredFact("f", "t", "c", "m", (("r",),)),
             RequiredFact("u", "t", "c", "m", (), must_remain_unknown=True)]
    funnel = fact_funnel(facts, {"t": StagePresence("t", {"r"}, {"r"}, {"r"}, {"r"}, {"f"})})
    assert funnel["n_required_facts"] == 1 and funnel["supported_completeness"] == 1.0


def test_acceptable_subjects_mean_at_least_one_of_them() -> None:
    fact = RequiredFact("f", "t", "c1", "pe", (("r1",), ("r2",)), polarity="affirmed",
                        acceptable_subjects=(("c1", "affirmed"), ("c2", None)))
    assert fact.accepts("c1", "affirmed") and fact.accepts("c2", "negated")
    assert not fact.accepts("c1", "negated") and not fact.accepts("c3", "affirmed")


# --------------------------------------------------------------------------- context policies
def _context() -> tuple[list[ContextItemView], list[RequiredFact]]:
    items = [ContextItemView("r1", "A", 40, "No pulmonary embolism."),
             ContextItemView("r2", "B", 40, "Acute segmental pulmonary embolism."),
             ContextItemView("r3", "B", 20, "Acute segmental pulmonary embolism."),          # repeats r2
             ContextItemView("x9", "C", 100, "Unrelated degenerative change of the spine.")]
    facts = [RequiredFact("fa", "t", "A", "pe", (("r1",),)), RequiredFact("fb", "t", "B", "pe", (("r2",),)),
             RequiredFact("fd", "t", "D", "pe", (("r7",),))]
    return items, facts


def test_context_metrics_are_token_shares_against_the_required_facts() -> None:
    items, facts = _context()
    m = context_metrics(items, facts, token_budget=250)
    assert m["tokens"] == 200 and m["within_budget"]
    assert m["fact_recall"] == pytest.approx(2 / 3)
    assert m["evidence_precision"] == pytest.approx(80 / 200)       # r1 + r2 are in a sufficient set
    assert m["redundant_token_share"] == pytest.approx(20 / 200)    # r3 repeats r2
    assert m["source_diversity"] == 3


def test_a_policy_over_budget_is_not_comparable() -> None:
    items, facts = _context()
    report = compare_context_policies({"all": items, "first_two": items[:2]}, facts, token_budget=100)
    assert report["policies"]["all"]["comparable"] is False
    assert report["policies"]["first_two"]["comparable"] is True
    assert report["policies"]["first_two"]["fact_recall"] == pytest.approx(2 / 3)


def test_conflicting_versions_and_cutoff_violations_are_counted() -> None:
    items = [ContextItemView("v1", "A", 10, "old", version=1, superseded=True),
             ContextItemView("v2", "A", 10, "new", version=2),
             ContextItemView("late", "B", 10, "later result", after_cutoff=True)]
    m = context_metrics(items, [], 100)
    assert m["conflicting_versions"] == 1 and m["cutoff_violations"] == 1 and m["fact_recall"] is None


def test_position_sweep_moves_only_the_decisive_item() -> None:
    decisive = ContextItemView("d", "A", 5, "decisive")
    others = [ContextItemView(f"o{i}", "B", 5, f"other {i}") for i in range(4)]
    seen: list[list[str]] = []

    def answers_only_from_the_first_two(context: list[ContextItemView]) -> bool:
        seen.append([c.record_id for c in context])
        return "d" in [c.record_id for c in context[:2]]

    report = position_sweep(decisive, others, answers_only_from_the_first_two)
    assert report["positions"] == {"beginning": True, "middle": False, "end": False} and not report["stable"]
    assert [order.index("d") for order in seen] == [0, 2, 4]
    assert all([r for r in order if r != "d"] == ["o0", "o1", "o2", "o3"] for order in seen)
    assert position_sweep(decisive, others, lambda context: True)["stable"]


def test_replay_gaps_point_at_a_stage_and_unknown_replays_are_refused() -> None:
    report = replay_report({"end_to_end": 0.4, "reviewer_selected_cases": 0.7, "reviewer_built_bundle": 0.9},
                           {"end_to_end": 10, "reviewer_selected_cases": 10, "reviewer_built_bundle": 10})
    assert report["gap_retrieval_and_ranking"] == pytest.approx(0.3)
    assert report["gap_bundle_assembly"] == pytest.approx(0.2)
    assert report["gap_generation"] == pytest.approx(0.1)
    assert report["replays"]["end_to_end"]["diagnostic_only"] is False
    assert report["replays"]["reviewer_built_bundle"]["diagnostic_only"] is True
    assert replay_report({"end_to_end": 0.4}, {})["gap_generation"] is None   # not measured is not zero
    with pytest.raises(ValueError):
        replay_report({"oracle": 1.0}, {})
