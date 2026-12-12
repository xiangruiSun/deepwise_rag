"""Versioned evaluation cases and the three case sets (design section 11, "Datasets and replay").

A case is a specification with a stable id — not a result.  ``validate_case`` checks the
fields the design names; ``CaseBook`` keeps the stable benchmark, the evolving challenge set
and the separately protected confirmation set apart, refuses a case that sits in two sets,
and reports rewritten failures that would leak into the holdout.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

SETS = ("stable", "challenge", "confirmation")
REVIEW_STATES = ("proposed_unreviewed", "reviewed", "adjudicated", "retired")
# every case states these; an empty list / mapping is a statement ("no forbidden operation")
CASE_FIELDS = ("case_id", "provenance", "request", "history_reference", "initial_state", "expected_behavior",
               "required_operations", "forbidden_operations", "acceptable_evidence", "label_source", "review_status",
               "difficulty", "slices", "applicable_versions")


@dataclass
class Case:
    case_id: str
    provenance: str                        # where the case comes from (design table, incident id, parent case)
    request: str
    expected_behavior: str
    label_source: str
    review_status: str = "proposed_unreviewed"
    history_reference: str | None = None   # scoped reference to earlier turns; None = single request
    initial_state: dict[str, Any] = field(default_factory=dict)
    required_operations: tuple[str, ...] = ()
    forbidden_operations: tuple[str, ...] = ()
    acceptable_evidence: tuple[tuple[str, ...], ...] = ()
    difficulty: str = ""
    slices: tuple[str, ...] = ()
    applicable_versions: dict[str, str] = field(default_factory=dict)   # e.g. {"source": "...", "policy": "..."}
    derived_from: str | None = None        # the case this one rewrites (a paraphrase of a failure, ...)
    version: int = 1
    superseded_versions: tuple[int, ...] = ()   # past versions are retained for replay


def validate_case(case: Case) -> list[str]:
    """Problems of one case specification (empty = valid)."""
    problems = []
    for name in ("case_id", "provenance", "request", "expected_behavior", "label_source", "difficulty"):
        if not str(getattr(case, name) or "").strip():
            problems.append(f"missing '{name}'")
    if case.review_status not in REVIEW_STATES:
        problems.append(f"unknown review status '{case.review_status}'")
    if not case.slices:
        problems.append("no slice is named")
    if not case.applicable_versions:
        problems.append("no applicable version is named")
    if set(case.required_operations) & set(case.forbidden_operations):
        problems.append("an operation is both required and forbidden")
    if case.version in case.superseded_versions:
        problems.append("the current version is listed as superseded")
    return problems


_WORD = re.compile(r"[a-z0-9]+")


def _similar(a: str, b: str) -> float:
    x, y = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    return len(x & y) / len(x | y) if x | y else 0.0


class CaseBook:
    """The stable benchmark, the challenge set and the confirmation set, kept apart."""

    def __init__(self) -> None:
        self.cases: dict[str, Case] = {}
        self.membership: dict[str, str] = {}

    def add(self, case: Case, case_set: str) -> None:
        if case_set not in SETS:
            raise ValueError(f"unknown case set '{case_set}'")
        if case.case_id in self.membership:
            raise ValueError(f"case {case.case_id} is already in the {self.membership[case.case_id]} set")
        problems = validate_case(case)
        if problems:
            raise ValueError(f"case {case.case_id}: " + "; ".join(problems))
        self.cases[case.case_id] = case
        self.membership[case.case_id] = case_set

    def root(self, case_id: str) -> str:
        """The original case a chain of rewrites goes back to."""
        seen = set()
        while case_id in self.cases and self.cases[case_id].derived_from and case_id not in seen:
            seen.add(case_id)
            case_id = str(self.cases[case_id].derived_from)
        return case_id

    def holdout_leaks(self, similarity: float = 0.8) -> dict[str, Any]:
        """Rewritten failures must not leak into the holdout.

        A confirmation case leaks when it shares its root with a case of another set (it is a
        rewrite of something already explored), or when its request is a near-duplicate of a
        request in another set (word Jaccard >= ``similarity``)."""
        confirmation = [c for c, s in self.membership.items() if s == "confirmation"]
        others = [c for c, s in self.membership.items() if s != "confirmation"]
        roots = {c: self.root(c) for c in self.cases}
        by_root = [{"case": c, "shares_root_with": o} for c in confirmation for o in others if roots[c] == roots[o]]
        by_text = [{"case": c, "near_duplicate_of": o,
                    "jaccard": round(_similar(self.cases[c].request, self.cases[o].request), 3)}
                   for c in confirmation for o in others
                   if _similar(self.cases[c].request, self.cases[o].request) >= similarity]
        return {"n_confirmation": len(confirmation), "leaks_by_lineage": by_root, "leaks_by_near_duplicate": by_text,
                "clean": not by_root and not by_text}

    def stale_labels(self, current_versions: dict[str, str]) -> list[dict[str, Any]]:
        """Cases whose label was made against another source or policy version than the current
        one: their labels need a refresh (the old version stays available for replay)."""
        out = []
        for case in self.cases.values():
            changed = {k: {"labelled": v, "current": current_versions[k]}
                       for k, v in case.applicable_versions.items()
                       if k in current_versions and current_versions[k] != v}
            if changed:
                out.append({"case_id": case.case_id, "changed": changed})
        return out

    def summary(self) -> dict[str, Any]:
        return {"n_cases": len(self.cases), "by_set": dict(sorted(Counter(self.membership.values()).items())),
                "by_review_status": dict(sorted(Counter(c.review_status for c in self.cases.values()).items())),
                "holdout": self.holdout_leaks()}


def cases_from_scenarios(spec: dict[str, Any]) -> list[Case]:
    """The 36 scenario specifications as versioned cases (all proposed and unreviewed)."""
    cases = []
    for s in spec["scenarios"]:
        cases.append(Case(
            case_id=f"scenario-{s['id']}", provenance=f"evaluation design 02, section 11, scenario {s['id']}",
            request=s["title"], expected_behavior=s["expected_behavior"], label_source="design_proposal",
            review_status=spec["status"], initial_state={"reference": s["reference"], "track": s["track"]},
            required_operations=(s["executor"],) if s.get("executor") else (),
            difficulty=str(s.get("severity") or ""), slices=(s["slice"], *(s.get("conditions") or ())),
            applicable_versions={"scenario_set": spec["version"]}))
    return cases
