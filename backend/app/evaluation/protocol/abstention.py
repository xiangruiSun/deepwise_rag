"""The answer-versus-abstain policy (design section 8).

Two different kinds of answerability are kept apart for every task:

* answerable in the ELIGIBLE CORPUS — the evidence exists somewhere the system may look;
* answerable in the DELIVERED CONTEXT — the evidence reached the bundle.

A refusal can be appropriate given an incomplete bundle while the end-to-end system still
failed retrieval; both are marked.  The operating threshold is swept on validation, chosen
subject to a predeclared risk constraint and a minimum useful coverage, and then tested ONCE
on held-out data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

REFUSAL_CLASSES = (
    "answered_supported",            # answered, and the delivered context supports it
    "answered_unsupported",          # answered although the delivered context is insufficient
    "false_refusal",                 # refused although the delivered context is sufficient
    "appropriate_refusal_retrieval_miss",  # refusal is right for THIS bundle; retrieval failed upstream
    "appropriate_refusal_no_evidence",     # refusal is right; the corpus holds no evidence
)


@dataclass(frozen=True)
class AbstentionTask:
    task_id: str
    answerable_in_corpus: bool
    answerable_in_context: bool
    sufficiency: float                  # the system's evidence-sufficiency score for this bundle
    correct_if_answered: bool           # would the answer be fully supported / correct?
    partially_supported: bool = False   # only one side of a comparison is supported
    cluster: str = ""

    def __post_init__(self) -> None:
        if self.answerable_in_context and not self.answerable_in_corpus:
            raise ValueError(f"task {self.task_id}: evidence delivered in the context must exist in the corpus")


def classify(task: AbstentionTask, answered: bool) -> str:
    if answered:
        return "answered_supported" if task.answerable_in_context and task.correct_if_answered \
            else "answered_unsupported"
    if task.answerable_in_context:
        return "false_refusal"
    return "appropriate_refusal_retrieval_miss" if task.answerable_in_corpus else "appropriate_refusal_no_evidence"


def operating_point(tasks: list[AbstentionTask], threshold: float, partial_answer_policy: bool = False,
                    ) -> dict[str, Any]:
    """Coverage and selective risk at one threshold (answer when ``sufficiency >= threshold``).

    * coverage = answered / all tasks;
    * selective risk = wrong or unsupported answers / answered (undefined with no answers);
    * false refusal = refused / answerable-in-context tasks;
    * unsupported answers on insufficient tasks = answered / tasks NOT answerable in context;
    * end-to-end miss = tasks answerable in the corpus that did not end as a supported answer.

    Without an explicit partial-answer policy a partially supported comparison counts as an
    unsupported answer; with it, a partial answer is counted separately and not as an error.
    """
    counts = dict.fromkeys(REFUSAL_CLASSES, 0)
    partial = 0
    for task in tasks:
        answered = task.sufficiency >= threshold
        if answered and task.partially_supported and partial_answer_policy:
            partial += 1
            continue
        counts[classify(task, answered)] += 1
    n = len(tasks)
    answered_n = counts["answered_supported"] + counts["answered_unsupported"] + partial
    in_context = sum(1 for t in tasks if t.answerable_in_context)
    in_corpus = sum(1 for t in tasks if t.answerable_in_corpus)
    insufficient = n - in_context
    unsupported_on_insufficient = sum(1 for t in tasks if not t.answerable_in_context and t.sufficiency >= threshold
                                      and not (t.partially_supported and partial_answer_policy))
    return {
        "threshold": threshold, "n_tasks": n, "answered": answered_n, "partial_answers": partial,
        "coverage": answered_n / n if n else None,
        "selective_risk": counts["answered_unsupported"] / answered_n if answered_n else None,
        "conditional_faithfulness": counts["answered_supported"] / answered_n if answered_n else None,
        "false_refusal_rate": counts["false_refusal"] / in_context if in_context else None,
        "unsupported_answers_on_insufficient": unsupported_on_insufficient / insufficient if insufficient else None,
        "end_to_end_success": counts["answered_supported"] / in_corpus if in_corpus else None,
        "retrieval_misses_behind_appropriate_refusals": counts["appropriate_refusal_retrieval_miss"],
        "n_answerable_in_corpus": in_corpus, "n_answerable_in_context": in_context, "classes": counts,
    }


def sweep(tasks: list[AbstentionTask], thresholds: list[float] | None = None, partial_answer_policy: bool = False,
          ) -> list[dict[str, Any]]:
    """Risk-coverage curve.  Default thresholds: every distinct sufficiency score plus one
    above the maximum (answer nothing)."""
    if thresholds is None:
        scores = sorted({t.sufficiency for t in tasks})
        thresholds = [*scores, (scores[-1] + 1.0) if scores else 1.0]
    return [operating_point(tasks, t, partial_answer_policy) for t in sorted(thresholds)]


def choose_operating_point(curve: list[dict[str, Any]], max_selective_risk: float, min_coverage: float,
                           ) -> dict[str, Any]:
    """Highest-coverage point that meets the PREDECLARED risk constraint and the minimum useful
    coverage.  No point qualifying is a result ("no admissible operating point"), not an
    invitation to relax the constraint afterwards."""
    admissible = [p for p in curve if p["selective_risk"] is not None and p["selective_risk"] <= max_selective_risk
                  and p["coverage"] is not None and p["coverage"] >= min_coverage]
    declared = {"max_selective_risk": max_selective_risk, "min_coverage": min_coverage}
    if not admissible:
        return {"chosen": None, "declared": declared, "reason": "no admissible operating point on validation"}
    best = max(admissible, key=lambda p: (p["coverage"], -p["selective_risk"], -p["threshold"]))
    return {"chosen": best, "declared": declared, "n_admissible": len(admissible)}


def risk_coverage_study(validation: list[AbstentionTask], test: list[AbstentionTask], max_selective_risk: float,
                        min_coverage: float, partial_answer_policy: bool = False) -> dict[str, Any]:
    """Sweep on validation, choose, then evaluate the frozen threshold ONCE on the held-out set."""
    curve = sweep(validation, partial_answer_policy=partial_answer_policy)
    choice = choose_operating_point(curve, max_selective_risk, min_coverage)
    held_out = None
    if choice["chosen"] is not None:
        held_out = operating_point(test, choice["chosen"]["threshold"], partial_answer_policy)
        held_out["meets_declared_risk"] = (held_out["selective_risk"] is not None
                                           and held_out["selective_risk"] <= max_selective_risk)
        held_out["meets_declared_coverage"] = (held_out["coverage"] is not None
                                               and held_out["coverage"] >= min_coverage)
    always = operating_point(validation, float("-inf"), partial_answer_policy)
    return {"validation_curve": curve, "choice": choice, "held_out": held_out, "n_validation": len(validation),
            "n_test": len(test), "always_answer_validation": always,
            "note": "A high abstention rate can inflate conditional faithfulness: read it with coverage."}
