"""Required facts from source to final answer (design section 6).

For each answerable task the benchmark labels the *required facts*, the evidence sets that are
sufficient for each (alternatives, and joint sets when a fact needs two records together) and
the facts that must remain unknown.  ``fact_funnel`` then measures, with ONE fixed denominator,
how many required facts are still available after each stage and the conditional survival
between adjacent stages — the diagnosis RAGChecker motivates, at fact level.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

FUNNEL_STAGES = ("eligible_source", "retrieved_candidates", "reranked_cases", "final_bundle", "supported_answer")


@dataclass(frozen=True)
class RequiredFact:
    """One fact a complete answer must state.

    ``evidence_sets`` lists alternatives; each alternative is a tuple of record ids that
    TOGETHER establish the fact (one id for an interchangeable passage, several for joint
    support).  The fact is *available* at a stage when at least one alternative is fully
    present there.
    """

    fact_id: str
    task_id: str
    subject: str  # case id (patient track) or entity key (enterprise track)
    measurement: str  # concept key, finding label or fact name
    evidence_sets: tuple[tuple[str, ...], ...]
    value: float | None = None
    unit: str | None = None
    polarity: str | None = None  # affirmed | negated
    text: str | None = None  # literal fact for the enterprise track ("resolved")
    must_remain_unknown: bool = False  # the answer has to say this is not available
    # "at least one of these subjects": when the task accepts any of several equally graded
    # reference cases.  Each entry is (subject, expected polarity or None).  Empty = ``subject`` only.
    acceptable_subjects: tuple[tuple[str, str | None], ...] = ()

    def accepts(self, subject: str | None, polarity: str | None) -> bool:
        """Does a statement about ``subject`` with ``polarity`` address this fact?"""
        if not self.acceptable_subjects:
            return subject == self.subject and (self.polarity is None or polarity == self.polarity)
        return any(subject == s and (expected is None or polarity == expected)
                   for s, expected in self.acceptable_subjects)

    def available_in(self, records: set[str]) -> bool:
        return any(all(r in records for r in alternative) for alternative in self.evidence_sets)

    def as_dict(self) -> dict[str, Any]:
        return {"fact_id": self.fact_id, "task_id": self.task_id, "subject": self.subject,
                "measurement": self.measurement, "evidence_sets": [list(s) for s in self.evidence_sets],
                "value": self.value, "unit": self.unit, "polarity": self.polarity, "text": self.text,
                "must_remain_unknown": self.must_remain_unknown,
                "acceptable_subjects": [list(s) for s in self.acceptable_subjects]}


@dataclass
class StagePresence:
    """Record ids available after each stage of ONE task, plus the facts the answer reported
    correctly and with support (decided by the attribution audit or a literal check)."""

    task_id: str
    eligible_source: set[str] = field(default_factory=set)
    retrieved_candidates: set[str] = field(default_factory=set)
    reranked_cases: set[str] = field(default_factory=set)
    final_bundle: set[str] = field(default_factory=set)
    supported_facts: set[str] = field(default_factory=set)  # fact ids

    def has(self, stage: str, fact: RequiredFact) -> bool:
        if stage == "supported_answer":
            return fact.fact_id in self.supported_facts
        return fact.available_in(getattr(self, stage))


def fact_funnel(facts: list[RequiredFact], presence: dict[str, StagePresence],
                stages: tuple[str, ...] = FUNNEL_STAGES) -> dict[str, Any]:
    """Survival of required facts through the stages.

    * ``fixed``: facts alive after the stage / ALL applicable required facts (one denominator);
    * ``conditional``: facts alive after the stage / facts alive after the previous stage;
    * a fact is alive after a stage only if it was alive after every earlier stage (a fact
      that re-appears downstream of a loss is not counted: it did not get there on evidence);
    * facts labelled ``must_remain_unknown`` are excluded here and scored by the answer audit.

    Tasks without a ``StagePresence`` are counted as lost at the first stage and listed, never
    dropped from the denominator.
    """
    applicable = [f for f in facts if not f.must_remain_unknown]
    alive = {f.fact_id for f in applicable}
    missing_tasks = sorted({f.task_id for f in applicable if f.task_id not in presence})
    rows: list[dict[str, Any]] = []
    lost_at: dict[str, str] = {}
    previous = len(applicable)
    for stage in stages:
        survivors = set()
        for fact in applicable:
            if fact.fact_id not in alive:
                continue
            state = presence.get(fact.task_id)
            if state is not None and state.has(stage, fact):
                survivors.add(fact.fact_id)
            else:
                lost_at[fact.fact_id] = stage
        rows.append({
            "stage": stage, "alive": len(survivors), "lost": previous - len(survivors),
            "fixed": len(survivors) / len(applicable) if applicable else None,
            "conditional": len(survivors) / previous if previous else None,
        })
        alive, previous = survivors, len(survivors)
    largest = max(rows, key=lambda r: r["lost"]) if rows else None
    return {
        "n_required_facts": len(applicable),
        "n_tasks": len({f.task_id for f in applicable}),
        "tasks_without_evidence": missing_tasks,
        "stages": rows,
        "supported_completeness": rows[-1]["fixed"] if rows else None,
        "largest_loss_stage": largest["stage"] if largest and largest["lost"] > 0 else None,
        "largest_loss": largest["lost"] if largest else 0,
        "lost_at": lost_at,
    }


def render_funnel(funnel: dict[str, Any]) -> str:
    lines = ["| Stage | Facts alive | Lost here | Of all required (fixed) | Of previous stage (conditional) |",
             "|---|---|---|---|---|"]
    for row in funnel["stages"]:
        fixed = "—" if row["fixed"] is None else f"{row['fixed']:.3f}"
        cond = "—" if row["conditional"] is None else f"{row['conditional']:.3f}"
        lines.append(f"| {row['stage']} | {row['alive']} | {row['lost']} | {fixed} | {cond} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Context policies under one token budget
# --------------------------------------------------------------------------- #
@dataclass
class ContextItemView:
    """What a context-policy comparison needs to know about one selected evidence item."""

    record_id: str
    subject: str
    tokens: int
    text: str
    version: int | None = None
    superseded: bool = False
    after_cutoff: bool = False
    truncated: bool = False


def context_metrics(items: list[ContextItemView], facts: list[RequiredFact], token_budget: int,
                    caveat_markers: tuple[str, ...] = ("no ", "not ", "without", "possible", "cannot", "unknown"),
                    ) -> dict[str, Any]:
    """Quality of ONE selected context against the task's required facts.

    evidence precision — tokens of items that belong to a sufficient evidence set / all tokens;
    fact recall — required facts available in the context / required facts;
    redundant tokens — tokens of items whose text repeats an earlier item;
    conflicting versions — a subject represented by a current and a superseded record;
    truncated caveats — truncated items whose kept text ends before a qualifier-bearing sentence.
    """
    applicable = [f for f in facts if not f.must_remain_unknown]
    present = {i.record_id for i in items}
    needed = {r for f in applicable for alt in f.evidence_sets for r in alt}
    total_tokens = sum(i.tokens for i in items)
    seen: set[str] = set()
    redundant = 0
    for item in items:
        key = " ".join(item.text.lower().split())
        if key in seen:
            redundant += item.tokens
        seen.add(key)
    by_subject: dict[str, set[bool]] = {}
    for item in items:
        by_subject.setdefault(item.subject, set()).add(item.superseded)
    truncated_caveats = sum(1 for i in items if i.truncated
                            and not any(m in i.text.lower() for m in caveat_markers))
    return {
        "items": len(items), "tokens": total_tokens, "token_budget": token_budget,
        "within_budget": total_tokens <= token_budget,
        "evidence_precision": (sum(i.tokens for i in items if i.record_id in needed) / total_tokens
                               if total_tokens else None),
        "fact_recall": (sum(1 for f in applicable if f.available_in(present)) / len(applicable)
                        if applicable else None),
        "redundant_token_share": redundant / total_tokens if total_tokens else None,
        "conflicting_versions": sum(1 for flags in by_subject.values() if flags == {True, False}),
        "source_diversity": len({i.subject for i in items}),
        "cutoff_violations": sum(1 for i in items if i.after_cutoff),
        "truncated_items": sum(1 for i in items if i.truncated),
        "truncated_items_without_caveat": truncated_caveats,
    }


def compare_context_policies(policies: dict[str, list[ContextItemView]], facts: list[RequiredFact],
                             token_budget: int) -> dict[str, Any]:
    """Same ranked inputs, same token budget, different selection policies.  A policy that
    exceeds the budget is reported as not comparable rather than silently accepted."""
    out: dict[str, Any] = {"token_budget": token_budget, "policies": {}}
    for name, items in policies.items():
        metrics = context_metrics(items, facts, token_budget)
        metrics["comparable"] = metrics["within_budget"]
        out["policies"][name] = metrics
    return out


def position_sweep(decisive: ContextItemView, others: list[ContextItemView],
                   answer_fn: Callable[[list[ContextItemView]], bool]) -> dict[str, Any]:
    """Move ONLY the decisive evidence through the beginning, middle and end of an otherwise
    fixed context ("Lost in the Middle" control).  ``answer_fn`` returns whether the fact was
    reported correctly; it is the system under test, not part of the evaluator."""
    positions = {"beginning": 0, "middle": len(others) // 2, "end": len(others)}
    results: dict[str, bool] = {}
    for name, index in positions.items():
        context = [*others[:index], decisive, *others[index:]]
        results[name] = bool(answer_fn(context))
    return {"positions": results, "stable": len(set(results.values())) == 1,
            "n_other_items": len(others)}


def distractor_sweep(decisive: list[ContextItemView], distractors: list[ContextItemView], volumes: tuple[int, ...],
                     answer_fn: Callable[[list[ContextItemView]], bool]) -> dict[str, Any]:
    """Vary ONLY the number of distractor items; the decisive evidence and its position stay fixed."""
    rows = []
    for volume in volumes:
        if volume > len(distractors):
            rows.append({"distractors": volume, "status": "not_run", "reason": "not enough distractor items"})
            continue
        context = [*decisive, *distractors[:volume]]
        rows.append({"distractors": volume, "status": "run", "correct": bool(answer_fn(context)),
                     "tokens": sum(i.tokens for i in context)})
    run = [r for r in rows if r["status"] == "run"]
    return {"rows": rows, "stable": len({r["correct"] for r in run}) <= 1}


# --------------------------------------------------------------------------- #
# Controlled replays (diagnostic upper bounds; never merged with the end-to-end result)
# --------------------------------------------------------------------------- #
REPLAYS = {
    "end_to_end": "ordinary inputs; the only number that describes the system as used",
    "reviewer_selected_cases": "reviewer-selected cases are supplied: isolates downstream ranking and assembly",
    "reviewer_built_bundle": "a reviewer-built bundle is supplied: isolates generation",
    "raw_vs_delivered": "the raw answer is compared with the delivered answer: isolates parsing, truncation "
                        "and citation loss",
}


def replay_report(completeness: dict[str, float | None], n_facts: dict[str, int]) -> dict[str, Any]:
    """Arrange supported completeness per replay and name the stage each gap points at.

    The gaps are differences between diagnostic upper bounds and the end-to-end number; they
    locate a loss, they are not an estimate of achievable quality."""
    unknown = sorted(set(completeness) - set(REPLAYS))
    if unknown:
        raise ValueError(f"unknown replay(s): {unknown}")
    e2e = completeness.get("end_to_end")
    cases = completeness.get("reviewer_selected_cases")
    bundle = completeness.get("reviewer_built_bundle")

    def gap(upper: float | None, lower: float | None) -> float | None:
        return None if upper is None or lower is None else upper - lower

    return {
        "replays": {name: {"supported_completeness": completeness.get(name), "n_required_facts": n_facts.get(name),
                           "isolates": REPLAYS[name], "diagnostic_only": name != "end_to_end"}
                    for name in REPLAYS if name in completeness},
        "gap_retrieval_and_ranking": gap(cases, e2e),  # closed by giving the right cases
        "gap_bundle_assembly": gap(bundle, cases),  # closed by giving the right bundle
        "gap_generation": None if bundle is None else 1.0 - bundle,  # still lost with a perfect bundle
    }
