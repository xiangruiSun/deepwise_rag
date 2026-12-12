"""Deterministic checks, the semantic-judge interface and its calibration (design section 8).

Deterministic checks decide access, identity, units, timestamps, membership and schema.  A
semantic grader is reserved for paraphrases, comparative meaning and the strength of evidence.
No semantic model is bundled: ``SemanticJudge`` is the interface a model-backed judge has to
implement, and ``calibrate`` is the harness that measures ANY judge against blinded,
independently labelled statements before its verdicts are allowed to count.

``LexicalOverlapJudge`` exists only as a calibration SUBJECT — a deliberately naive grader
that shows what the challenge set catches.  It is not a semantic grader and must not be used
to score a system.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from app.evaluation.protocol.attribution import Proposition, RecordView, check_proposition

VERDICTS = ("supported", "contradicted", "insufficient", "ambiguous")
ABSTAIN = "abstain"  # a judge may decline; an abstention is routed, never counted as agreement
CHALLENGE_TYPES = ("negation_flip", "patient_swap", "missing_context", "hedging", "numeric_distractor",
                   "terse_correct", "control")
RUBRIC_VERSION = "statement-support-rubric-v1"
PARSER_VERSION = "claim-splitter-v1"


@dataclass
class Statement:
    """One blinded calibration item: a statement, the evidence shown with it, and the
    independently assigned label (kept away from the judge)."""

    statement_id: str
    text: str
    evidence: list[RecordView]
    challenge: str = "control"
    proposition: Proposition | None = None  # structured form, when the statement has one
    expected: str | None = None             # one of VERDICTS
    label_source: str = "proposed_unreviewed"
    intent: str = ""
    risk: str = "routine"                   # routine | consequential


@dataclass
class JudgeVerdict:
    statement_id: str
    verdict: str                            # VERDICTS or ABSTAIN
    source_refs: tuple[str, ...] = ()
    failed_requirement: str = ""
    explanation: str = ""
    uncertainty: float | None = None
    rubric_version: str = RUBRIC_VERSION
    judge_version: str = ""
    parser_version: str = PARSER_VERSION
    error: str | None = None                # grader failure — an EVALUATION failure, not a product failure

    def __post_init__(self) -> None:
        if self.verdict not in (*VERDICTS, ABSTAIN):
            raise ValueError(f"verdict must be one of {(*VERDICTS, ABSTAIN)}, got '{self.verdict}'")
        if self.verdict in ("supported", "contradicted") and not self.source_refs and self.error is None:
            raise ValueError("a supported or contradicted verdict must name its source references")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SemanticJudge(Protocol):
    """Interface of a semantic grader.  It sees the statement and the supplied evidence only."""

    version: str

    def judge(self, statement: Statement) -> JudgeVerdict: ...


class DeterministicJudge:
    """Exact checks on structured propositions; abstains on everything that needs meaning."""

    version = "deterministic-attribution-v1"
    _MAP = {"supported": "supported", "contradicted": "contradicted", "insufficient": "insufficient",
            "unverifiable": ABSTAIN}

    def judge(self, statement: Statement) -> JudgeVerdict:
        p = statement.proposition
        if p is None or not p.verifiable:
            return JudgeVerdict(statement.statement_id, ABSTAIN, explanation="no structured form: route to a "
                                "semantic grader or a reviewer", judge_version=self.version)
        sources = {r.source_id: r for r in statement.evidence}
        result = check_proposition(p, sources)
        verdict = self._MAP[result.verdict]
        refs = result.sufficient_set or result.valid_citations
        if verdict in ("supported", "contradicted") and not refs:
            refs = tuple(p.citations)
        return JudgeVerdict(statement.statement_id, verdict, tuple(refs),
                            failed_requirement="" if verdict == "supported" else result.reason,
                            explanation=result.reason, uncertainty=0.0 if verdict != ABSTAIN else None,
                            judge_version=self.version)


_TOKEN = re.compile(r"[a-z0-9.]+")
_STOP = frozenset(["the", "a", "an", "of", "in", "is", "are", "was", "and", "or", "to", "for", "with", "on", "at", "by", "case"])


class LexicalOverlapJudge:
    """NAIVE BASELINE used as a calibration subject.  Supported when most statement tokens occur
    in the evidence.  It ignores negation, subject, unit and hedging by construction."""

    version = "lexical-overlap-baseline-v1"

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def judge(self, statement: Statement) -> JudgeVerdict:
        tokens = [t for t in _TOKEN.findall(statement.text.lower()) if t not in _STOP]
        if not tokens:
            return JudgeVerdict(statement.statement_id, ABSTAIN, judge_version=self.version)
        best, best_ref = 0.0, ""
        for record in statement.evidence:
            evidence_tokens = set(_TOKEN.findall(record.text.lower()))
            share = sum(1 for t in tokens if t in evidence_tokens) / len(tokens)
            if share > best:
                best, best_ref = share, record.source_id
        if best >= self.threshold:
            return JudgeVerdict(statement.statement_id, "supported", (best_ref,), uncertainty=1.0 - best,
                                judge_version=self.version)
        return JudgeVerdict(statement.statement_id, "insufficient", failed_requirement="low lexical overlap",
                            uncertainty=best, judge_version=self.version)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[c] * right[c] for c in set(left) | set(right)) / (n * n)
    return 1.0 if expected == 1.0 else (observed - expected) / (1.0 - expected)


def calibrate(judge: SemanticJudge, statements: Iterable[Statement]) -> dict[str, Any]:
    """Measure a judge against independently labelled statements.

    Reports raw agreement, the confusion matrix, per-class precision and recall, kappa with
    class prevalence, the breakdown by challenge type, abstentions and grader failures.
    Agreement is computed over DECIDED statements; abstentions and failures are counted in
    their own denominators (decided + abstained + failed = labelled statements)."""
    rows = [s for s in statements if s.expected is not None]
    verdicts: list[JudgeVerdict] = []
    for statement in rows:
        try:
            verdicts.append(judge.judge(statement))
        except Exception as exc:  # a grader failure is an evaluation failure
            verdicts.append(JudgeVerdict(statement.statement_id, ABSTAIN, error=f"{type(exc).__name__}: {exc}",
                                         judge_version=getattr(judge, "version", "")))
    decided = [(s, v) for s, v in zip(rows, verdicts, strict=True) if v.verdict != ABSTAIN]
    pairs = [(str(s.expected), v.verdict) for s, v in decided]
    confusion = {e: dict.fromkeys(VERDICTS, 0) for e in VERDICTS}
    for expected, observed in pairs:
        confusion[expected][observed] += 1
    per_class: dict[str, dict[str, Any]] = {}
    for c in VERDICTS:
        tp = confusion[c][c]
        predicted = sum(confusion[e][c] for e in VERDICTS)
        actual = sum(confusion[c].values())
        per_class[c] = {"precision": tp / predicted if predicted else None, "recall": tp / actual if actual else None,
                        "n_expected": actual, "n_predicted": predicted}
    by_challenge: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[tuple[Statement, JudgeVerdict]]] = defaultdict(list)
    for s, v in zip(rows, verdicts, strict=True):
        grouped[s.challenge].append((s, v))
    for challenge, items in sorted(grouped.items()):
        done = [(s, v) for s, v in items if v.verdict != ABSTAIN]
        by_challenge[challenge] = {
            "n": len(items), "decided": len(done), "abstained": len(items) - len(done),
            "correct": sum(1 for s, v in done if v.verdict == s.expected),
            "accuracy_when_decided": (sum(1 for s, v in done if v.verdict == s.expected) / len(done)) if done else None,
            "wrongly_supported": sum(1 for s, v in done if v.verdict == "supported" and s.expected != "supported"),
        }
    failures = [v for v in verdicts if v.error]
    return {
        "judge_version": getattr(judge, "version", ""), "rubric_version": RUBRIC_VERSION,
        "n_statements": len(rows), "n_decided": len(decided),
        "n_abstained": sum(1 for v in verdicts if v.verdict == ABSTAIN and not v.error),
        "n_grader_failures": len(failures),
        "n_agreeing": sum(1 for a, b in pairs if a == b),
        "raw_agreement": sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None,
        "kappa": cohen_kappa(pairs),
        "class_prevalence": dict(sorted(Counter(str(s.expected) for s in rows).items())),
        "confusion_matrix": confusion, "per_class": per_class, "by_challenge": by_challenge,
        "unsupported_called_supported": sum(1 for e, o in pairs if o == "supported" and e != "supported"),
        "label_sources": dict(sorted(Counter(s.label_source for s in rows).items())),
        "verdicts": [v.as_dict() for v in verdicts],
    }


def perturbation_stability(judge: SemanticJudge, statements: Iterable[Statement],
                           perturb: Callable[[Statement], Statement], name: str) -> dict[str, Any]:
    """Does a meaning-preserving perturbation (evidence order reversal, added verbosity,
    reformatting) change the verdict?  A stable judge returns the same verdict."""
    rows = list(statements)
    flips = [s.statement_id for s in rows if judge.judge(s).verdict != judge.judge(perturb(s)).verdict]
    return {"perturbation": name, "n": len(rows), "n_changed": len(flips), "changed": flips,
            "stable_share": 1.0 - len(flips) / len(rows) if rows else None}


def reverse_evidence(statement: Statement) -> Statement:
    return Statement(**{**statement.__dict__, "evidence": list(reversed(statement.evidence))})


def add_verbosity(statement: Statement) -> Statement:
    return Statement(**{**statement.__dict__, "text": "To be thorough and complete, it should be noted that "
                        + statement.text[0].lower() + statement.text[1:]})


# --------------------------------------------------------------------------- #
# Routing and review cost
# --------------------------------------------------------------------------- #
@dataclass
class Routing:
    """Cheap checks broadly, a calibrated semantic judge for the ambiguous remainder, expert
    time for high-impact disagreements and a random audit."""

    deterministic: list[JudgeVerdict] = field(default_factory=list)
    semantic: list[JudgeVerdict] = field(default_factory=list)
    human_queue: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {"decided_deterministically": len(self.deterministic), "decided_by_semantic_judge": len(self.semantic),
                "sent_to_human_review": len(self.human_queue),
                "human_queue_reasons": dict(sorted(Counter(r["reason"] for r in self.human_queue).items()))}


def route(statements: Iterable[Statement], semantic: SemanticJudge | None = None,
          semantic_calibrated: bool = False, audit_rate: float = 0.0, seed: int = 13) -> Routing:
    """A semantic judge that has not passed calibration is not allowed to decide: its
    statements go to the human queue instead.  ``audit_rate`` sends that share of the
    deterministically decided statements to a RANDOM audit (seeded per statement, so the draw
    does not depend on the order of the statements)."""
    out = Routing()
    cheap = DeterministicJudge()
    for statement in statements:
        verdict = cheap.judge(statement)
        if verdict.verdict != ABSTAIN:
            out.deterministic.append(verdict)
            if audit_rate and random.Random(f"{seed}:{statement.statement_id}").random() < audit_rate:
                out.human_queue.append({"statement_id": statement.statement_id, "reason": "random_audit"})
            continue
        if semantic is None or not semantic_calibrated:
            out.human_queue.append({"statement_id": statement.statement_id,
                                    "reason": "no_calibrated_semantic_judge"})
            continue
        second = semantic.judge(statement)
        if second.verdict in (ABSTAIN, "ambiguous") or second.error or statement.risk == "consequential":
            out.human_queue.append({"statement_id": statement.statement_id,
                                    "reason": "consequential" if statement.risk == "consequential"
                                    else "ambiguous_or_abstained"})
        else:
            out.semantic.append(second)
    return out


def sufficiency_confusion(decisions: Iterable[tuple[bool, bool]]) -> dict[str, Any]:
    """The decision "the evidence is sufficient to answer": ``(predicted_sufficient, truly_sufficient)``."""
    rows = list(decisions)
    tp = sum(1 for p, t in rows if p and t)
    fp = sum(1 for p, t in rows if p and not t)
    tn = sum(1 for p, t in rows if not p and not t)
    fn = sum(1 for p, t in rows if not p and t)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (
        0.0 if precision is not None and recall is not None else None)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": len(rows), "precision": precision, "recall": recall,
            "f1": f1, "accuracy": (tp + tn) / len(rows) if rows else None,
            "prevalence_sufficient": (tp + fn) / len(rows) if rows else None,
            "negative_class": {"precision": tn / (tn + fn) if tn + fn else None,
                               "recall": tn / (tn + fp) if tn + fp else None}}


def reliability_table(predictions: Iterable[tuple[float, bool]], bands: int = 5) -> list[dict[str, Any]]:
    """Predicted confidence bands against actual frequencies."""
    rows = list(predictions)
    table = []
    for band in range(bands):
        low, high = band / bands, (band + 1) / bands
        members = [(p, y) for p, y in rows if low <= p < high or (band == bands - 1 and p == 1.0)]
        table.append({"band": f"[{low:.1f}, {high:.1f}{']' if band == bands - 1 else ')'}", "n": len(members),
                      "mean_confidence": sum(p for p, _ in members) / len(members) if members else None,
                      "observed_frequency": sum(1 for _, y in members if y) / len(members) if members else None})
    return table


# --------------------------------------------------------------------------- #
# Pairwise reviews and the cost of evaluation (design section 11, "Evaluators")
# --------------------------------------------------------------------------- #
PAIRWISE_OUTCOMES = ("A", "B", "tie", "both_unacceptable")


def pairwise_review(comparisons: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Summarise pairwise reviews of two systems.

    ``comparisons``: ``{"item", "preference", "preference_swapped", "a_fails", "b_fails"}``.
    ``preference`` is one of A | B | tie | both_unacceptable; ``preference_swapped`` is the same
    reviewer's verdict with the presentation order reversed, already mapped back to A/B (omit
    when the comparison was not repeated).  ``a_fails`` / ``b_fails``: the answer fails an
    ABSOLUTE requirement (a critical error, an unsupported statement).

    * a comparison whose repeated verdict differs is UNSTABLE: it is counted and excluded from
      the preference counts (repeat it instead);
    * a preference win cannot override an absolute failure: a preferred answer that fails is
      recorded as ``preferred_but_failing`` and gives no win."""
    counts = dict.fromkeys(PAIRWISE_OUTCOMES, 0)
    unstable: list[str] = []
    overridden: list[str] = []
    n = 0
    for row in comparisons:
        n += 1
        preference = row["preference"]
        if preference not in PAIRWISE_OUTCOMES:
            raise ValueError(f"preference must be one of {PAIRWISE_OUTCOMES}, got '{preference}'")
        if row.get("preference_swapped") is not None and row["preference_swapped"] != preference:
            unstable.append(str(row["item"]))
            continue
        a_fails, b_fails = bool(row.get("a_fails")), bool(row.get("b_fails"))
        if a_fails and b_fails:
            preference = "both_unacceptable"
        elif (preference == "A" and a_fails) or (preference == "B" and b_fails):
            overridden.append(str(row["item"]))
            preference = "B" if preference == "A" and not b_fails else "A" if preference == "B" and not a_fails \
                else "both_unacceptable"
        elif preference == "tie" and (a_fails or b_fails):
            overridden.append(str(row["item"]))
            preference = "B" if a_fails else "A"
        counts[preference] += 1
    stable = n - len(unstable)
    return {"n_comparisons": n, "n_stable": stable, "unstable": unstable, "counts": counts,
            "preferred_but_failing": overridden,
            "win_rate_a": counts["A"] / stable if stable else None, "win_rate_b": counts["B"] / stable if stable else None,
            "both_unacceptable_share": counts["both_unacceptable"] / stable if stable else None}


def evaluation_cost(grader_tokens: int, review_minutes: float, replay_seconds: float, storage_bytes: int,
                    completion_lag_seconds: float | None, confirmed_defects: int,
                    token_price_per_million: float | None = None, reviewer_rate_per_hour: float | None = None,
                    ) -> dict[str, Any]:
    """The evaluation budget, reported separately from the product's cost.

    Prices are optional and are DECLARED inputs, never measured here: without them the cost in
    currency is ``None`` and only the measured quantities are reported.  Cost per confirmed
    defect is undefined (``None``) when no defect was confirmed — not zero."""
    currency = None
    if token_price_per_million is not None and reviewer_rate_per_hour is not None:
        currency = grader_tokens / 1e6 * token_price_per_million + review_minutes / 60.0 * reviewer_rate_per_hour
    return {"grader_tokens": grader_tokens, "review_minutes": review_minutes, "replay_seconds": replay_seconds,
            "storage_bytes": storage_bytes, "completion_lag_seconds": completion_lag_seconds,
            "confirmed_defects": confirmed_defects, "cost_in_currency": currency,
            "prices_declared": currency is not None,
            "cost_per_confirmed_defect": (currency / confirmed_defects
                                          if currency is not None and confirmed_defects else None),
            "replay_seconds_per_confirmed_defect": replay_seconds / confirmed_defects if confirmed_defects else None}
