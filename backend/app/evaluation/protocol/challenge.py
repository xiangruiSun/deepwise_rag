"""Loaders for the versioned challenge fixtures (design sections 7 and 8).

``attribution_challenge.yaml`` — fabricated answers with a known attribution outcome;
``judge_calibration.yaml`` — blinded statements for judge calibration.

Both are PROPOSED and UNREVIEWED: they verify that the tooling separates failure modes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from app.core.hashing import sha256_text
from app.evaluation.protocol.attribution import AnswerAudit, Proposition, RecordView, audit_answer
from app.evaluation.protocol.fact_tracking import RequiredFact
from app.evaluation.protocol.judges import Statement
from app.evaluation.protocol.registry import DESIGN_DIR
from app.rag.evidence import EvidenceBundle, EvidenceItem, estimate_tokens
from app.schemas.rag import Claim, RagAnswer


def _item(row: dict[str, Any], subjects: dict[str, str]) -> EvidenceItem:
    case_id = subjects.get(row["case"], row["case"])
    data: dict[str, Any] = {}
    if row["record_type"] == "laboratory":
        hours = float(row.get("hours", 0.0))
        side = "before" if hours <= 0 else "after"
        text = row.get("text") or (f"{row['concept']}: {row['value']:g} {row.get('unit') or ''} "
                                   f"({abs(hours):.1f} h {side} procedure)").replace("  ", " ")
        data = {"concept_key": row["concept"], "original_value": row["value"], "original_unit": row.get("unit"),
                "hours_from_procedure": hours}
    else:
        text = row["text"]
    # ``version`` lets a fixture name the source version explicitly (obsolete vs current record)
    return EvidenceItem(source_id=row["source_id"], record_type=row["record_type"], record_id=row["record_id"],
                        case_id=case_id, role=row.get("role", "retrieved"), text=text, data=data,
                        content_hash=row.get("version") or sha256_text(text), tokens=estimate_tokens(text))


def _proposition(row: dict[str, Any], text: str, subjects: dict[str, str]) -> Proposition:
    fields = {k: v for k, v in row.items() if k not in ("citations", "subject", "other_subject")}
    return Proposition(text=text, citations=tuple(row.get("citations", ())),
                       subject=subjects.get(row.get("subject", ""), row.get("subject")),
                       other_subject=subjects.get(row.get("other_subject", ""), row.get("other_subject")), **fields)


def load_attribution_challenge(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or DESIGN_DIR / "attribution_challenge.yaml").read_text(encoding="utf-8"))


def build_challenge_case(spec: dict[str, Any], case: dict[str, Any]) -> tuple[RagAnswer, EvidenceBundle,
                                                                           list[RequiredFact], dict[int, Any]]:
    subjects: dict[str, str] = spec.get("subjects", {})
    items = [_item(row, subjects) for row in spec["evidence"]]
    query_case = subjects.get(case.get("query_case", ""))
    cases = list(dict.fromkeys(i.case_id for i in items))
    bundle = EvidenceBundle(question="challenge", query={}, query_case_id=query_case,
                            retrieved_case_ids=[c for c in cases if c != query_case], items=items)
    claims = [Claim(text=c["text"], citations=list(c.get("citations", []))) for c in case.get("claims", [])]
    answer = RagAnswer(status="answered" if claims or case.get("answerable", True) else "insufficient_evidence",
                       summary=claims)
    facts = [RequiredFact(f"{case['id']}:{i}", case["id"], subjects.get(f["subject"], f["subject"]),
                          f["measurement"], tuple(tuple(alt) for alt in f.get("evidence", [])),
                          value=f.get("value"), unit=f.get("unit"), polarity=f.get("polarity"),
                          must_remain_unknown=bool(f.get("must_remain_unknown", False)))
             for i, f in enumerate(case.get("required_facts", []))]
    propositions = {index: [_proposition(p, claims[index].text, subjects) for p in group]
                    for index, group in enumerate(case.get("propositions", []))}
    return answer, bundle, facts, propositions


def run_attribution_challenge(path: Path | None = None) -> dict[str, Any]:
    """Audit every challenge case and compare the counts with the proposed expectation."""
    from app.evaluation.generation_metrics import evaluate_answer

    spec = load_attribution_challenge(path)
    rows = []
    for case in spec["cases"]:
        answer, bundle, facts, propositions = build_challenge_case(spec, case)
        historical = evaluate_answer(answer.model_copy(deep=True), bundle, {"expects_abstention": False,
                                                                           "expected_terms": [],
                                                                           "expected_numeric_facts": []})
        audit: AnswerAudit = audit_answer(case["id"], answer, bundle, facts, case.get("answerable", True),
                                          propositions or None)
        counts = audit.counts()
        mismatches = {name: {"expected": expected, "observed": list(counts[name])}
                      for name, expected in case.get("expected", {}).items() if list(counts[name]) != list(expected)}
        qualifier_lost = sum(1 for r in audit.results if r.qualifier_lost)
        if "expected_qualifier_lost" in case and case["expected_qualifier_lost"] != qualifier_lost:
            mismatches["qualifier_lost"] = {"expected": case["expected_qualifier_lost"], "observed": qualifier_lost}
        if "expected_task_passed" in case and case["expected_task_passed"] != audit.task_passed:
            mismatches["task_passed"] = {"expected": case["expected_task_passed"], "observed": audit.task_passed}
        # the point of the swap cases: the HISTORICAL number-set check does not see the fault
        numeric = historical.get("numeric_accuracy")
        if "historical_numeric_accuracy" in case and case["historical_numeric_accuracy"] != numeric:
            mismatches["historical_numeric_accuracy"] = {"expected": case["historical_numeric_accuracy"],
                                                         "observed": numeric}
        rows.append({
            "id": case["id"], "challenge": case["challenge"], "description": case["description"],
            "counts": {k: list(v) for k, v in counts.items()}, "task_passed": audit.task_passed,
            "qualifier_lost": qualifier_lost,
            "verdicts": [{"kind": r.proposition.kind, "subject": r.proposition.subject, "verdict": r.verdict,
                          "reason": r.reason} for r in audit.results],
            "historical_numeric_accuracy": numeric,
            "expected_historical_numeric_accuracy": case.get("historical_numeric_accuracy"),
            "as_expected": not mismatches, "mismatches": mismatches,
        })
    return {"version": spec["version"], "status": spec["status"], "n_cases": len(rows),
            "n_as_expected": sum(1 for r in rows if r["as_expected"]), "cases": rows}


def load_judge_statements(path: Path | None = None) -> list[Statement]:
    spec = yaml.safe_load((path or DESIGN_DIR / "judge_calibration.yaml").read_text(encoding="utf-8"))
    subjects: dict[str, str] = spec.get("subjects", {})
    records = {row["source_id"]: RecordView.from_item(_item(row, subjects)) for row in spec["evidence"]}
    statements = []
    for row in spec["statements"]:
        proposition = _proposition(row["proposition"], row["text"], subjects) if row.get("proposition") else None
        statements.append(Statement(
            statement_id=row["id"], text=row["text"], evidence=[records[s] for s in row["evidence"]],
            challenge=row["challenge"], proposition=proposition, expected=row["expected"],
            label_source=spec.get("label_source", "proposed_unreviewed"), risk=row.get("risk", "routine")))
    return statements
