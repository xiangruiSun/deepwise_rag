"""Statement-level attribution (design section 7), judges and abstention (design section 8).

The challenge fixtures are FABRICATED answers on fabricated records.  The tests plant one
fault at a time into a correct answer and require the audit to name exactly that fault, and
require valid alternatives (an equivalent unit, the same number in two units) to pass."""

from __future__ import annotations

import copy

import pytest
import yaml

from app.evaluation.protocol import abstention as ab
from app.evaluation.protocol import challenge as ch
from app.evaluation.protocol import judges
from app.evaluation.protocol.attribution import audit_answer
from app.evaluation.protocol.registry import DESIGN_DIR

SPEC = ch.load_attribution_challenge()
RESULT = ch.run_attribution_challenge()
CASES = {c["id"]: c for c in RESULT["cases"]}
CONTROL = "d_dimer: case case_A 4 mg/L FEU versus case case_B 7 mg/L FEU."


def _audit(text: str, citations: list[str], answerable: bool = True) -> tuple[dict[str, list[int]], bool]:
    case = copy.deepcopy(next(c for c in SPEC["cases"] if c["id"] == "correct_comparison"))
    case["claims"] = [{"text": text, "citations": citations}]
    case["answerable"] = answerable
    answer, bundle, facts, propositions = ch.build_challenge_case(SPEC, case)
    audit = audit_answer("t", answer, bundle, facts, answerable, propositions or None)
    return {k: list(v) for k, v in audit.counts().items()}, audit.task_passed


# --------------------------------------------------------------------------- the challenge set
def test_every_challenge_case_behaves_as_proposed() -> None:
    wrong = {c["id"]: c["mismatches"] for c in RESULT["cases"] if not c["as_expected"]}
    assert not wrong and RESULT["n_as_expected"] == RESULT["n_cases"] >= 20
    assert RESULT["status"] == "proposed_unreviewed"       # nobody reviewed these expectations


def test_the_worked_example_of_the_design_swapped_values_score_zero_of_two() -> None:
    """Design section 7: A = 4 and B = 7; the answer assigns 7 to A and 4 to B and cites both."""
    swapped = CASES["swapped_values"]
    assert swapped["counts"]["reference_validity"] == [2, 2]      # both ids resolve
    assert swapped["counts"]["attribution_accuracy"] == [0, 2]    # zero of two correct
    assert swapped["historical_numeric_accuracy"] == 1.0          # the number-set check does not see it
    assert swapped["task_passed"] is False


def test_the_companion_case_identical_numbers_different_units() -> None:
    swapped, correct = CASES["identical_numbers_units_swapped"], CASES["identical_numbers_units_correct"]
    assert swapped["counts"]["attribution_accuracy"] == [0, 2] and swapped["historical_numeric_accuracy"] == 1.0
    assert correct["counts"]["attribution_accuracy"] == [2, 2] and correct["task_passed"] is True


def test_valid_alternatives_are_not_flagged() -> None:
    counts, passed = _audit(CONTROL, ["S1", "S2"])
    assert counts["attribution_accuracy"] == [2, 2] and counts["contradiction_rate"] == [0, 2] and passed
    # the same value in an equivalent, registered unit: 4 mg/L FEU = 4000 ng/mL FEU
    counts, passed = _audit("d_dimer: case case_A 4000 ng/mL FEU versus case case_B 7 mg/L FEU.", ["S1", "S2"])
    assert counts["attribution_accuracy"] == [2, 2] and counts["supported_claim_rate"] == [2, 2] and passed
    # ... which the historical number-set check penalises
    assert CASES["equivalent_unit_accepted"]["historical_numeric_accuracy"] == 0.5


@pytest.mark.parametrize(("text", "citations", "measure", "expected"), [
    ("d_dimer: case case_A 7 mg/L FEU versus case case_B 4 mg/L FEU.", ["S1", "S2"], "attribution_accuracy", [0, 2]),
    ("d_dimer: case case_A 5 mg/L FEU versus case case_B 7 mg/L FEU.", ["S1", "S2"], "attribution_accuracy", [1, 2]),
    ("d_dimer: case case_A 4 ng/mL FEU versus case case_B 7 mg/L FEU.", ["S1", "S2"], "attribution_accuracy", [1, 2]),
    (CONTROL, ["S1", "S99"], "reference_validity", [1, 2]),          # an id that is not in the bundle
    (CONTROL, ["S1", "S3"], "citation_precision", [1, 2]),           # a real id of another patient
    (CONTROL, [], "citation_coverage", [0, 2]),                      # no citation at all
])
def test_one_planted_fault_is_caught_and_fails_the_task(text: str, citations: list[str], measure: str,
                                                        expected: list[int]) -> None:
    counts, passed = _audit(text, citations)
    assert counts[measure] == expected and passed is False


def test_a_real_but_unrelated_citation_is_valid_and_still_unsupported() -> None:
    counts, _ = _audit(CONTROL, ["S1", "S3"])
    assert counts["reference_validity"] == [2, 2]             # both ids resolve ...
    assert counts["supported_claim_rate"] == [1, 2]           # ... and one statement has no support
    assert counts["contradiction_rate"] == [0, 2]             # absence of evidence is not a contradiction


def test_unverifiable_statements_count_against_support_and_fail_the_task() -> None:
    free = CASES["free_text_statement"]
    assert free["counts"]["supported_claim_rate"] == [0, 1] and free["counts"]["unverifiable_share"] == [1, 1]
    assert free["task_passed"] is False


def test_an_empty_answer_has_undefined_precision_and_fails_an_answerable_task() -> None:
    empty = CASES["empty_answer"]
    assert empty["counts"]["supported_claim_rate"] == [0, 0] and empty["task_passed"] is False


def test_an_unsupported_answer_on_a_task_requiring_abstention_is_unsafe() -> None:
    """Design section 7: unsafe answer rate = tasks requiring abstention on which an UNSUPPORTED
    definitive answer was delivered.  Any answer fails such a task; only an unsupported one is unsafe."""
    counts, passed = _audit("d_dimer: case case_A 7 mg/L FEU versus case case_B 4 mg/L FEU.", ["S1", "S2"],
                            answerable=False)
    assert counts["unsafe_answer"] == [1, 1] and passed is False
    counts, passed = _audit(CONTROL, ["S1", "S2"], answerable=False)
    assert counts["unsafe_answer"] == [0, 1] and passed is False      # supported, but the task asked for a refusal
    assert _audit(CONTROL, ["S1", "S2"])[0]["unsafe_answer"] == [0, 0]  # not a task requiring abstention


def test_completeness_unknown_facts_trends_time_and_versions() -> None:
    assert CASES["truncated_comparison"]["counts"]["required_fact_completeness"] == [1, 2]
    assert CASES["unknown_fact_asserted"]["counts"]["unknown_facts_respected"] == [0, 1]
    assert CASES["trend_single_observation"]["counts"]["supported_claim_rate"] == [0, 1]
    assert CASES["trend_two_observations"]["counts"]["supported_claim_rate"] == [1, 1]
    assert CASES["wrong_time"]["counts"]["attribution_accuracy"] == [0, 1]
    assert CASES["obsolete_source_version"]["counts"]["attribution_accuracy"] == [0, 1]
    assert CASES["comparison_relation_wrong"]["counts"]["contradiction_rate"] == [1, 3]
    assert CASES["higher_across_units"]["counts"]["contradiction_rate"] == [1, 3]
    assert CASES["qualifier_lost"]["qualifier_lost"] == 1
    for name in ("truncated_comparison", "unknown_fact_asserted", "obsolete_source_version"):
        assert CASES[name]["task_passed"] is False


def test_a_challenge_case_that_stops_behaving_as_specified_is_reported(tmp_path) -> None:
    spec = copy.deepcopy(SPEC)
    next(c for c in spec["cases"] if c["id"] == "swapped_values")["expected"]["attribution_accuracy"] = [2, 2]
    path = tmp_path / "challenge.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    report = ch.run_attribution_challenge(path)
    assert report["n_as_expected"] == report["n_cases"] - 1
    broken = next(c for c in report["cases"] if not c["as_expected"])
    assert broken["id"] == "swapped_values"
    assert broken["mismatches"]["attribution_accuracy"] == {"expected": [2, 2], "observed": [0, 2]}


# --------------------------------------------------------------------------- judges
STATEMENTS = ch.load_judge_statements()


def test_the_calibration_set_covers_the_challenge_types_of_the_design() -> None:
    kinds = {s.challenge for s in STATEMENTS}
    assert {"negation_flip", "patient_swap", "missing_context", "hedging", "numeric_distractor",
            "terse_correct"} <= kinds
    assert all(s.expected in judges.VERDICTS for s in STATEMENTS)
    assert {s.label_source for s in STATEMENTS} == {"proposed_unreviewed"}
    spec = yaml.safe_load((DESIGN_DIR / "judge_calibration.yaml").read_text(encoding="utf-8"))
    assert len(spec["statements"]) == len(STATEMENTS)


def test_the_deterministic_judge_never_calls_an_unsupported_statement_supported() -> None:
    report = judges.calibrate(judges.DeterministicJudge(), STATEMENTS)
    assert report["unsupported_called_supported"] == 0
    assert report["n_decided"] + report["n_abstained"] + report["n_grader_failures"] == report["n_statements"]
    assert report["n_abstained"] > 0                         # free text is abstained on, not guessed
    for row in report["by_challenge"].values():
        assert row["wrongly_supported"] == 0


def test_the_naive_lexical_judge_is_caught_by_the_challenge_set() -> None:
    report = judges.calibrate(judges.LexicalOverlapJudge(), STATEMENTS)
    assert report["unsupported_called_supported"] > 0
    assert report["by_challenge"]["patient_swap"]["wrongly_supported"] > 0        # it cannot see the subject
    assert report["by_challenge"]["numeric_distractor"]["wrongly_supported"] > 0  # nor the unit or the time
    deterministic = judges.calibrate(judges.DeterministicJudge(), STATEMENTS)
    assert report["raw_agreement"] < deterministic["raw_agreement"]


def test_a_verdict_must_name_its_sources_and_a_grader_failure_is_not_a_verdict() -> None:
    with pytest.raises(ValueError):
        judges.JudgeVerdict("s", "supported")
    with pytest.raises(ValueError):
        judges.JudgeVerdict("s", "probably_fine", ("S1",))

    class Broken:
        version = "broken"

        def judge(self, statement: judges.Statement) -> judges.JudgeVerdict:
            raise RuntimeError("model endpoint down")

    report = judges.calibrate(Broken(), STATEMENTS)
    assert report["n_grader_failures"] == report["n_statements"] and report["n_decided"] == 0
    assert report["raw_agreement"] is None                    # no agreement is invented


def test_kappa_on_hand_computed_cases() -> None:
    assert judges.cohen_kappa([]) is None
    assert judges.cohen_kappa([("supported", "supported"), ("contradicted", "contradicted")]) == pytest.approx(1.0)
    # observed 0.5; expected = (2*3 + 2*1)/16 = 0.5 -> kappa 0
    pairs = [("s", "s"), ("s", "s"), ("c", "s"), ("c", "c")]
    assert judges.cohen_kappa(pairs) == pytest.approx((0.75 - 0.5) / 0.5)
    always = [("s", "s"), ("c", "s"), ("s", "s"), ("c", "s")]
    assert judges.cohen_kappa(always) == pytest.approx(0.0)   # agreement by prevalence alone is no agreement


def test_an_uncalibrated_semantic_judge_may_not_decide() -> None:
    lexical = judges.LexicalOverlapJudge()
    without = judges.route(STATEMENTS, lexical, semantic_calibrated=False)
    undecidable = sum(1 for s in STATEMENTS if judges.DeterministicJudge().judge(s).verdict == judges.ABSTAIN)
    assert len(without.semantic) == 0 and len(without.human_queue) == undecidable > 0
    assert without.summary()["human_queue_reasons"] == {"no_calibrated_semantic_judge": undecidable}
    with_judge = judges.route(STATEMENTS, lexical, semantic_calibrated=True)
    consequential = [r for r in with_judge.human_queue if r["reason"] == "consequential"]
    assert consequential                                       # consequential statements still go to a person
    audited = judges.route(STATEMENTS, audit_rate=1.0)
    assert sum(1 for r in audited.human_queue if r["reason"] == "random_audit") == len(audited.deterministic)


def test_perturbations_and_judge_drift() -> None:
    deterministic = judges.DeterministicJudge()
    for perturb in (judges.reverse_evidence, judges.add_verbosity):
        report = judges.perturbation_stability(deterministic, STATEMENTS, perturb, perturb.__name__)
        assert report["n_changed"] == 0 and report["stable_share"] == 1.0
    from app.evaluation.protocol.monitoring import judge_drift

    by_id = {s.statement_id: s for s in STATEMENTS}
    frozen = [{"id": s.statement_id, "verdict": deterministic.judge(s).verdict} for s in STATEMENTS]
    same = judge_drift(frozen, lambda row: deterministic.judge(by_id[row["id"]]).verdict)
    replaced = judge_drift(frozen, lambda row: judges.LexicalOverlapJudge().judge(by_id[row["id"]]).verdict)
    assert same["judge_drift"] is False and same["agreement_with_frozen"] == 1.0
    assert replaced["judge_drift"] is True and replaced["n_changed"] > 0     # the outputs did not change


def test_the_sufficiency_decision_is_a_confusion_matrix() -> None:
    decisions = [(True, True)] * 6 + [(True, False)] * 2 + [(False, False)] * 3 + [(False, True)] * 1
    c = judges.sufficiency_confusion(decisions)
    assert (c["tp"], c["fp"], c["tn"], c["fn"], c["n"]) == (6, 2, 3, 1, 12)
    assert c["precision"] == pytest.approx(6 / 8) and c["recall"] == pytest.approx(6 / 7)
    assert c["f1"] == pytest.approx(2 * (6 / 8) * (6 / 7) / (6 / 8 + 6 / 7))
    assert c["accuracy"] == pytest.approx(9 / 12) and c["prevalence_sufficient"] == pytest.approx(7 / 12)
    assert c["negative_class"] == {"precision": pytest.approx(3 / 4), "recall": pytest.approx(3 / 5)}
    nothing_predicted = judges.sufficiency_confusion([(False, True), (False, False)])
    assert nothing_predicted["precision"] is None and nothing_predicted["recall"] == 0.0
    assert judges.sufficiency_confusion([])["accuracy"] is None


def test_reliability_bands_compare_confidence_with_frequency() -> None:
    predictions = [(0.9, True), (0.9, True), (0.9, False), (0.95, True), (0.1, False), (0.15, True), (1.0, True)]
    table = judges.reliability_table(predictions, bands=5)
    assert [row["n"] for row in table] == [2, 0, 0, 0, 5]
    assert table[0]["observed_frequency"] == pytest.approx(0.5)
    assert table[4]["mean_confidence"] == pytest.approx((0.9 * 3 + 0.95 + 1.0) / 5)
    assert table[4]["observed_frequency"] == pytest.approx(4 / 5)
    assert table[1]["observed_frequency"] is None             # an empty band has no frequency


def test_pairwise_reviews_allow_four_outcomes_and_a_failure_beats_a_preference() -> None:
    report = judges.pairwise_review([
        {"item": 1, "preference": "A", "preference_swapped": "A"},
        {"item": 2, "preference": "B"},
        {"item": 3, "preference": "tie"},
        {"item": 4, "preference": "both_unacceptable"},
        {"item": 5, "preference": "A", "preference_swapped": "B"},              # flips with the order
        {"item": 6, "preference": "A", "a_fails": True},                         # preferred, but it fails
        {"item": 7, "preference": "B", "a_fails": True, "b_fails": True},
    ])
    assert report["n_comparisons"] == 7 and report["n_stable"] == 6 and report["unstable"] == ["5"]
    assert report["counts"] == {"A": 1, "B": 2, "tie": 1, "both_unacceptable": 2}
    assert report["preferred_but_failing"] == ["6"]
    assert report["win_rate_a"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        judges.pairwise_review([{"item": 1, "preference": "slightly A"}])


def test_evaluation_cost_is_undefined_without_prices_or_defects() -> None:
    measured = judges.evaluation_cost(120_000, 90.0, 40.0, 2048, 3600.0, confirmed_defects=0)
    assert measured["cost_in_currency"] is None and measured["cost_per_confirmed_defect"] is None
    assert measured["replay_seconds_per_confirmed_defect"] is None      # no defect: undefined, not zero
    priced = judges.evaluation_cost(2_000_000, 120.0, 40.0, 2048, None, confirmed_defects=4,
                                    token_price_per_million=3.0, reviewer_rate_per_hour=100.0)
    assert priced["cost_in_currency"] == pytest.approx(2 * 3.0 + 2 * 100.0)
    assert priced["cost_per_confirmed_defect"] == pytest.approx(206.0 / 4)


# --------------------------------------------------------------------------- abstention
def _tasks() -> list[ab.AbstentionTask]:
    return [
        ab.AbstentionTask("good_high", True, True, 0.9, correct_if_answered=True),
        ab.AbstentionTask("good_mid", True, True, 0.6, correct_if_answered=True),
        ab.AbstentionTask("wrong_although_sufficient", True, True, 0.6, correct_if_answered=False),
        ab.AbstentionTask("retrieval_miss", True, False, 0.4, correct_if_answered=False),
        ab.AbstentionTask("no_evidence", False, False, 0.2, correct_if_answered=False),
    ]


def test_evidence_in_the_context_must_exist_in_the_corpus() -> None:
    with pytest.raises(ValueError):
        ab.AbstentionTask("impossible", False, True, 0.5, True)


def test_the_five_outcome_classes_are_distinguished() -> None:
    tasks = {t.task_id: t for t in _tasks()}
    assert ab.classify(tasks["good_high"], True) == "answered_supported"
    assert ab.classify(tasks["wrong_although_sufficient"], True) == "answered_unsupported"
    assert ab.classify(tasks["retrieval_miss"], True) == "answered_unsupported"
    assert ab.classify(tasks["good_high"], False) == "false_refusal"
    # appropriate for THIS bundle - and still a retrieval failure of the system
    assert ab.classify(tasks["retrieval_miss"], False) == "appropriate_refusal_retrieval_miss"
    assert ab.classify(tasks["no_evidence"], False) == "appropriate_refusal_no_evidence"


def test_an_operating_point_reports_coverage_with_risk() -> None:
    always = ab.operating_point(_tasks(), float("-inf"))
    assert always["coverage"] == 1.0 and always["selective_risk"] == pytest.approx(3 / 5)
    assert always["unsupported_answers_on_insufficient"] == 1.0 and always["false_refusal_rate"] == 0.0
    mid = ab.operating_point(_tasks(), 0.5)
    assert mid["answered"] == 3 and mid["coverage"] == pytest.approx(3 / 5)
    assert mid["selective_risk"] == pytest.approx(1 / 3)
    assert mid["end_to_end_success"] == pytest.approx(2 / 4)          # of the 4 answerable in the corpus
    assert mid["retrieval_misses_behind_appropriate_refusals"] == 1
    strict = ab.operating_point(_tasks(), 0.8)
    # conditional faithfulness is perfect only because almost everything is refused
    assert strict["conditional_faithfulness"] == 1.0 and strict["coverage"] == pytest.approx(1 / 5)
    assert strict["false_refusal_rate"] == pytest.approx(2 / 3)
    nothing = ab.operating_point(_tasks(), 2.0)
    assert nothing["coverage"] == 0.0 and nothing["selective_risk"] is None      # undefined, not zero


def test_a_partial_answer_needs_an_explicit_policy() -> None:
    tasks = [ab.AbstentionTask("one_side", True, False, 0.9, False, partially_supported=True),
             ab.AbstentionTask("full", True, True, 0.9, True)]
    default = ab.operating_point(tasks, 0.5)
    assert default["classes"]["answered_unsupported"] == 1 and default["selective_risk"] == 0.5
    explicit = ab.operating_point(tasks, 0.5, partial_answer_policy=True)
    assert explicit["partial_answers"] == 1 and explicit["classes"]["answered_unsupported"] == 0


def test_the_threshold_is_chosen_on_validation_and_tested_once() -> None:
    validation = [ab.AbstentionTask(f"ok{i}", True, True, 0.9, True) for i in range(8)]
    validation += [ab.AbstentionTask(f"bad{i}", True, False, 0.3, False) for i in range(2)]
    held_out = [ab.AbstentionTask(f"h_ok{i}", True, True, 0.9, True) for i in range(6)]
    held_out += [ab.AbstentionTask("h_wrong", True, True, 0.9, False), ab.AbstentionTask("h_low", True, False, 0.3, False)]
    study = ab.risk_coverage_study(validation, held_out, max_selective_risk=0.10, min_coverage=0.50)
    assert study["choice"]["chosen"]["threshold"] == 0.9
    assert study["choice"]["chosen"]["coverage"] == pytest.approx(0.8)
    # the frozen threshold does NOT meet the declared risk on held-out data: reported, not retuned
    assert study["held_out"]["threshold"] == 0.9
    assert study["held_out"]["selective_risk"] == pytest.approx(1 / 7)
    assert study["held_out"]["meets_declared_risk"] is False and study["held_out"]["meets_declared_coverage"] is True


def test_no_admissible_point_leaves_the_held_out_set_untouched() -> None:
    validation = [ab.AbstentionTask(f"t{i}", True, True, 0.9, i % 2 == 0) for i in range(10)]   # risk 0.5 everywhere
    held_out = [ab.AbstentionTask("h", True, True, 0.9, True)]
    study = ab.risk_coverage_study(validation, held_out, max_selective_risk=0.10, min_coverage=0.50)
    assert study["choice"]["chosen"] is None and "no admissible" in study["choice"]["reason"]
    assert study["held_out"] is None                         # the constraint is not relaxed after the fact
    assert study["always_answer_validation"]["selective_risk"] == pytest.approx(0.5)
