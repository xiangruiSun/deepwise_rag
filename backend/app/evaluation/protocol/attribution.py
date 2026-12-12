"""Statement-level attribution audit (design section 7).

Runs ALONGSIDE ``app.evaluation.generation_metrics`` — the historical metrics are preserved.
The historical numeric check compares the numbers of a claim with the *set* of numbers found
in its cited evidence, so it cannot see a swap between subjects, units or times.  Here every
claim is split into independently checkable propositions (subject, measurement or finding,
value, unit, time, polarity, uncertainty) and each one is checked against the smallest
sufficient set of cited records.

Verdicts per proposition:

* ``supported``     — the cited evidence jointly establishes it with qualifiers intact;
* ``contradicted``  — a cited record about the same subject and measurement says otherwise
                      (wrong value, unit, time or polarity), or the asserted value belongs to
                      another subject;
* ``insufficient``  — no cited record covers the subject and measurement (absence of evidence
                      is not a contradiction);
* ``unverifiable``  — free text the deterministic splitter cannot check; routed to the
                      semantic judge / human queue.  It is never counted as supported: it stays
                      in the denominator of the supported-claim rate and fails the task until
                      a calibrated judge or a reviewer has decided it.

Equivalent units are compared through the explicit conversions of the laboratory concept
registry (``0.5 mg/L FEU`` and ``500 ng/mL FEU`` are the same value); a number that only
matches under an unregistered conversion is never accepted.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from app.evaluation.protocol.fact_tracking import RequiredFact
from app.ingestion.normalization import LabConceptRegistry
from app.rag.evidence import EvidenceBundle, EvidenceItem
from app.rag.generators import finding_mentions
from app.schemas.rag import Claim, RagAnswer

VERDICTS = ("supported", "contradicted", "insufficient", "unverifiable")
_REL_TIME = re.compile(r"\((\d+(?:\.\d+)?) (h|d) (before|after) procedure\)")
# PROPOSED hedge vocabulary (needs clinical review).  "consistent with" and "compatible with" are
# deliberately NOT treated as hedges: they are conventional confident phrasing in reports.
_HEDGE = re.compile(r"\b(possible|possibly|probable|probably|may|might|suspected|suspicious|suggest\w*|"
                    r"cannot exclude|cannot be excluded|likely|uncertain|questionable|equivocal|concerning for)\b",
                    re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.;!?])\s+|\n+")
_CONCEPTS = LabConceptRegistry()


def hedged_findings(text: str) -> frozenset[str]:
    """Findings that a report AFFIRMS only with a hedge in the same sentence."""
    hedged: set[str] = set()
    plain: set[str] = set()
    for sentence in _SENTENCE.split(text):
        for finding, (status, _wording) in finding_mentions(sentence).items():
            if status != "affirmed":
                continue
            (hedged if _HEDGE.search(sentence) else plain).add(finding)
    return frozenset(hedged - plain)  # an unhedged affirmation elsewhere in the report settles it


@dataclass(frozen=True)
class Proposition:
    """One independently checkable assertion.

    ``kind``: measurement | finding | absence | quote | comparison | trend | other.
    For ``comparison`` the two sides are ``subject`` and ``other_subject`` and ``relation`` is
    one of higher | lower | equal | same_status | different_status.  For ``trend`` it is the
    direction over time: rose | fell | unchanged.
    """

    kind: str
    text: str
    citations: tuple[str, ...] = ()
    subject: str | None = None
    measurement: str | None = None
    value: float | None = None
    unit: str | None = None
    time_hours: float | None = None  # hours relative to the procedure (negative = before); None = not asserted
    polarity: str | None = None  # affirmed | negated
    uncertainty: bool = False
    other_subject: str | None = None
    relation: str | None = None
    quote: str | None = None
    source_version: str | None = None  # content hash of the record the statement relies on, when asserted

    @property
    def structured(self) -> bool:
        return self.kind in ("measurement", "finding", "absence")

    @property
    def verifiable(self) -> bool:
        return self.kind != "other"


@dataclass
class RecordView:
    """The checkable content of one evidence record of the bundle."""

    source_id: str
    record_id: str
    case_id: str
    record_type: str
    text: str
    concept: str | None = None
    values: tuple[tuple[float, str | None], ...] = ()  # (value, unit) pairs the record states
    time_hours: float | None = None
    findings: dict[str, str] = field(default_factory=dict)  # finding -> affirmed | negated
    uncertain: bool = False
    hedged: frozenset[str] = frozenset()  # findings affirmed only with a hedge
    content_hash: str = ""

    @classmethod
    def from_item(cls, item: EvidenceItem) -> RecordView:
        values: list[tuple[float, str | None]] = []
        data = item.data
        if isinstance(data.get("original_value"), (int, float)):
            values.append((float(data["original_value"]), data.get("original_unit")))
        if isinstance(data.get("canonical_value"), (int, float)):
            values.append((float(data["canonical_value"]), data.get("canonical_unit")))
        hours = data.get("hours_from_procedure")
        if hours is None:
            m = _REL_TIME.search(item.text)
            if m:
                magnitude = float(m.group(1)) * (24.0 if m.group(2) == "d" else 1.0)
                hours = -magnitude if m.group(3) == "before" else magnitude
        findings = ({k: v[0] for k, v in finding_mentions(item.text).items()} if item.record_type == "report" else {})
        return cls(source_id=item.source_id, record_id=item.record_id, case_id=item.case_id,
                   record_type=item.record_type, text=item.text, concept=data.get("concept_key"),
                   values=tuple(values), time_hours=float(hours) if hours is not None else None, findings=findings,
                   uncertain=bool(_HEDGE.search(item.text)),
                   hedged=hedged_findings(item.text) if item.record_type == "report" else frozenset(),
                   content_hash=item.content_hash)


def _unit(unit: str | None) -> str:
    return re.sub(r"\s+", "", (unit or "")).casefold()


def _same_number(a: float, b: float) -> bool:
    return float(f"{a:g}") == float(f"{b:g}") or abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


# --------------------------------------------------------------------------- #
# Splitting claims into propositions
# --------------------------------------------------------------------------- #
_QUOTE = re.compile(r'^(?:Query case|Retrieved case) (?P<case>\S+): the documented impression states "(?P<q>.*)"$',
                    re.DOTALL)
_BOTH = re.compile(r"^Both the query case and case (?P<case>\S+) document (?P<no>no )?(?P<f>.+?) "
                   r"\(source wording: .*\)\.$")
_DIFF = re.compile(r"^(?P<f>.+?) \(source wording: .*\) is (?P<qs>affirmed|negated) in the query case but "
                   r"(?P<cs>affirmed|negated) in case (?P<case>\S+)\.$")
_ONE = re.compile(r"^(?P<f>.+?) \(source wording: .*\) is (?P<s>affirmed|negated) in "
                  r"(?P<where>the query case|case \S+); the impression of (?P<other>the query case|case \S+) "
                  r"does not mention it\.$")
_EACH = re.compile(r"^(?P<f>.+?) \(source wording: .*\) is documented in each of these retrieved cases: "
                   r"(?P<cases>.+)\.$")
_LAB = re.compile(r"^(?P<key>\w+): case (?P<a>\S+) (?P<av>-?\d[\d.e+-]*)(?: (?P<au>.+?))? versus case (?P<b>\S+) "
                  r"(?P<bv>-?\d[\d.e+-]*?)(?: (?P<bu>.+?))?"
                  r"(?: \(converted for comparison: (?P<ca>\S+) vs (?P<cb>\S+) (?P<cu>.+?)\))?\.$")


def split_claim(claim: Claim, query_case_id: str | None = None) -> list[Proposition]:
    """Deterministic splitter for the statement forms this system produces.

    Any other wording yields a single ``other`` proposition: it is routed to semantic review
    and is never silently counted as supported.
    """
    text, cites = claim.text.strip(), tuple(claim.citations)
    hedged = bool(_HEDGE.search(text))

    def resolve(where: str) -> str | None:
        return query_case_id if where == "the query case" else where.removeprefix("case ")

    if m := _QUOTE.match(text):
        return [Proposition("quote", text, cites, subject=m["case"], quote=m["q"].rstrip("…").strip())]
    if m := _BOTH.match(text):
        polarity = "negated" if m["no"] else "affirmed"
        finding = m["f"].strip().lower()
        return [Proposition("finding", text, cites, subject=query_case_id, measurement=finding, polarity=polarity,
                            uncertainty=hedged),
                Proposition("finding", text, cites, subject=m["case"], measurement=finding, polarity=polarity,
                            uncertainty=hedged),
                Proposition("comparison", text, cites, subject=query_case_id, other_subject=m["case"],
                            measurement=finding, relation="same_status")]
    if m := _DIFF.match(text):
        finding = m["f"].strip().lower()
        return [Proposition("finding", text, cites, subject=query_case_id, measurement=finding, polarity=m["qs"]),
                Proposition("finding", text, cites, subject=m["case"], measurement=finding, polarity=m["cs"]),
                Proposition("comparison", text, cites, subject=query_case_id, other_subject=m["case"],
                            measurement=finding, relation="different_status")]
    if m := _ONE.match(text):
        finding = m["f"].strip().lower()
        return [Proposition("finding", text, cites, subject=resolve(m["where"]), measurement=finding,
                            polarity=m["s"]),
                Proposition("absence", text, cites, subject=resolve(m["other"]), measurement=finding)]
    if m := _EACH.match(text):
        finding = m["f"].strip().lower()
        return [Proposition("finding", text, cites, subject=case.strip(), measurement=finding, polarity="affirmed")
                for case in m["cases"].split(",")]
    if m := _LAB.match(text):
        props = [
            Proposition("measurement", text, cites, subject=m["a"], measurement=m["key"], value=float(m["av"]),
                        unit=m["au"]),
            Proposition("measurement", text, cites, subject=m["b"], measurement=m["key"], value=float(m["bv"]),
                        unit=m["bu"]),
        ]
        if m["ca"]:
            props += [
                Proposition("measurement", text, cites, subject=m["a"], measurement=m["key"], value=float(m["ca"]),
                            unit=m["cu"]),
                Proposition("measurement", text, cites, subject=m["b"], measurement=m["key"], value=float(m["cb"]),
                            unit=m["cu"]),
            ]
        return props
    return [Proposition("other", text, cites, uncertainty=hedged)]


# --------------------------------------------------------------------------- #
# Checking one proposition against its cited records
# --------------------------------------------------------------------------- #
@dataclass
class PropositionResult:
    proposition: Proposition
    verdict: str
    reason: str
    valid_citations: tuple[str, ...] = ()
    invalid_citations: tuple[str, ...] = ()
    sufficient_set: tuple[str, ...] = ()  # smallest set of cited sources that establishes it
    subject_ok: bool | None = None
    measurement_ok: bool | None = None
    value_ok: bool | None = None
    unit_ok: bool | None = None
    time_ok: bool | None = None
    version_ok: bool | None = None
    qualifier_lost: bool = False

    @property
    def attribution_correct(self) -> bool:
        """Subject, measurement, normalised value, unit and time JOINTLY correct."""
        return self.verdict == "supported"

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "proposition": asdict(self.proposition)}


def _canonical(measurement: str | None, value: float, unit: str | None) -> float | None:
    """The value in the canonical unit of its concept, or ``None`` when the concept is not
    registered or the unit has no EXPLICIT conversion (nothing is guessed)."""
    concept = _CONCEPTS.by_key(measurement) if measurement else None
    if concept is None:
        return None
    return concept.to_canonical(value, unit)[0]


def _equivalent(measurement: str | None, a: tuple[float, str | None], b: tuple[float, str | None]) -> bool:
    """Same value in the same unit, or the same canonical value after an explicit conversion."""
    if _same_number(a[0], b[0]) and _unit(a[1]) == _unit(b[1]):
        return True
    ca, cb = _canonical(measurement, *a), _canonical(measurement, *b)
    return ca is not None and cb is not None and _same_number(ca, cb)


def _check_measurement(p: Proposition, cited: list[RecordView]) -> PropositionResult:
    same_concept = [r for r in cited if r.concept == p.measurement]
    own = [r for r in same_concept if r.case_id == p.subject]
    valid = tuple(r.source_id for r in cited)
    assert p.value is not None
    if not own:
        swapped = [r for r in same_concept if any(_equivalent(p.measurement, (v, u), (p.value, p.unit))
                                                  or _same_number(v, p.value) for v, u in r.values)]
        if swapped:
            return PropositionResult(p, "contradicted", f"the value {p.value:g} is recorded for another subject "
                                     f"({swapped[0].case_id}), not for {p.subject}", valid,
                                     subject_ok=False, measurement_ok=True, value_ok=True)
        return PropositionResult(p, "insufficient", "no cited record covers this subject and measurement", valid,
                                 subject_ok=False if same_concept else None, measurement_ok=bool(same_concept))
    for record in own:
        for value, unit in record.values:
            if _equivalent(p.measurement, (value, unit), (p.value, p.unit)):
                time_ok = p.time_hours is None or (record.time_hours is not None
                                                   and abs(record.time_hours - p.time_hours) <= 0.05)
                if not time_ok:
                    return PropositionResult(p, "contradicted", "the cited record has this value at another time",
                                             valid, sufficient_set=(), subject_ok=True, measurement_ok=True,
                                             value_ok=True, unit_ok=True, time_ok=False)
                return PropositionResult(p, "supported", "subject, measurement, value, unit and time match", valid,
                                         sufficient_set=(record.source_id,), subject_ok=True, measurement_ok=True,
                                         value_ok=True, unit_ok=True, time_ok=True)
    value_hit = any(_same_number(v, p.value) for r in own for v, _u in r.values)
    if value_hit and not _unit(p.unit):
        # the number is right but the statement gives no unit: not established, not a conflict
        return PropositionResult(p, "insufficient", "the statement omits the unit the cited record states", valid,
                                 subject_ok=True, measurement_ok=True, value_ok=True, unit_ok=False)
    if value_hit:
        return PropositionResult(p, "contradicted", f"the cited record states this number in another unit than "
                                 f"'{p.unit}'", valid, subject_ok=True, measurement_ok=True, value_ok=True,
                                 unit_ok=False)
    other = [r for r in same_concept if r.case_id != p.subject
             and any(_same_number(v, p.value) for v, _u in r.values)]
    reason = (f"the cited record of {p.subject} states another value; {p.value:g} belongs to {other[0].case_id}"
              if other else f"the cited record of {p.subject} states another value")
    return PropositionResult(p, "contradicted", reason, valid, subject_ok=not other, measurement_ok=True,
                             value_ok=False, unit_ok=None)


def _check_finding(p: Proposition, cited: list[RecordView]) -> PropositionResult:
    valid = tuple(r.source_id for r in cited)
    own = [r for r in cited if r.case_id == p.subject and r.record_type == "report"]
    if not own:
        return PropositionResult(p, "insufficient", "no cited report belongs to this subject", valid,
                                 subject_ok=False)
    finding = p.measurement or ""
    stating = [r for r in own if finding in r.findings]
    if p.kind == "absence":
        if stating:
            return PropositionResult(p, "contradicted", "the cited report does mention the finding", valid,
                                     subject_ok=True, measurement_ok=False)
        return PropositionResult(p, "supported", "the cited report does not mention the finding", valid,
                                 sufficient_set=(own[0].source_id,), subject_ok=True, measurement_ok=True)
    if not stating:
        return PropositionResult(p, "insufficient", "the cited report does not mention the finding", valid,
                                 subject_ok=True, measurement_ok=False)
    agreeing = [r for r in stating if r.findings[finding] == p.polarity]
    if not agreeing:
        return PropositionResult(p, "contradicted", "the cited report states the opposite polarity", valid,
                                 subject_ok=True, measurement_ok=True, value_ok=False)
    record = agreeing[0]
    if p.polarity == "affirmed" and not p.uncertainty and all(p.measurement in r.hedged for r in agreeing):
        # the record does not establish the DEFINITIVE statement: not a contradiction, not support
        return PropositionResult(p, "insufficient", "the source is hedged but the statement is definitive "
                                 "(qualifier lost)", valid, subject_ok=True, measurement_ok=True, value_ok=False,
                                 qualifier_lost=True)
    record = next((r for r in agreeing if p.measurement not in r.hedged), record)
    return PropositionResult(p, "supported", "the cited report states the finding with this polarity", valid,
                             sufficient_set=(record.source_id,), subject_ok=True, measurement_ok=True, value_ok=True)


def _check_quote(p: Proposition, cited: list[RecordView]) -> PropositionResult:
    valid = tuple(r.source_id for r in cited)
    own = [r for r in cited if r.case_id == p.subject]
    if not own:
        return PropositionResult(p, "insufficient", "no cited record belongs to this subject", valid,
                                 subject_ok=False)
    needle = " ".join((p.quote or "").split())
    for record in own:
        if needle and needle in " ".join(record.text.split()):
            return PropositionResult(p, "supported", "the quotation occurs in the cited record", valid,
                                     sufficient_set=(record.source_id,), subject_ok=True)
    return PropositionResult(p, "contradicted", "the quotation does not occur in the cited record", valid,
                             subject_ok=True, value_ok=False)


def _check_trend(p: Proposition, cited: list[RecordView]) -> PropositionResult:
    """"A's value rose" needs at least two ORDERED observations of the same subject."""
    valid = tuple(r.source_id for r in cited)
    series = sorted((r for r in cited if r.case_id == p.subject and r.concept == p.measurement
                     and r.time_hours is not None and r.values), key=lambda r: r.time_hours or 0.0)
    if len(series) < 2:
        return PropositionResult(p, "insufficient", "a trend needs two ordered observations of the subject; "
                                 f"{len(series)} cited", valid, subject_ok=bool(series) or None)
    ends = _comparable_pair(p.measurement, series[0].values, series[-1].values)
    if ends is None:
        return PropositionResult(p, "insufficient", "the ordered observations are in units without an explicit "
                                 "conversion: the direction cannot be established", valid, subject_ok=True,
                                 measurement_ok=True, unit_ok=False)
    first, last = ends
    observed = "rose" if last > first else "fell" if last < first else "unchanged"
    if observed == p.relation:
        return PropositionResult(p, "supported", "two ordered observations show this direction", valid,
                                 sufficient_set=(series[0].source_id, series[-1].source_id), subject_ok=True,
                                 measurement_ok=True, value_ok=True, time_ok=True)
    return PropositionResult(p, "contradicted", f"the ordered observations show the value {observed}", valid,
                             subject_ok=True, measurement_ok=True, value_ok=False, time_ok=True)


def _comparable_pair(measurement: str | None, a: tuple[tuple[float, str | None], ...],
                     b: tuple[tuple[float, str | None], ...]) -> tuple[float, float] | None:
    """Two numbers that may be ordered: the same stated unit, or both in the canonical unit."""
    for value_a, unit_a in a:
        for value_b, unit_b in b:
            if _unit(unit_a) == _unit(unit_b):
                return value_a, value_b
    ca = next((c for v, u in a if (c := _canonical(measurement, v, u)) is not None), None)
    cb = next((c for v, u in b if (c := _canonical(measurement, v, u)) is not None), None)
    return None if ca is None or cb is None else (ca, cb)


def check_proposition(p: Proposition, sources: dict[str, RecordView],
                      siblings: list[PropositionResult] | None = None) -> PropositionResult:
    """Check one proposition against the records it cites.  ``siblings`` are the already
    checked propositions of the same claim (a comparison is supported only jointly)."""
    invalid = tuple(s for s in p.citations if s not in sources)
    cited = [sources[s] for s in p.citations if s in sources]
    if p.kind == "other":
        result = PropositionResult(p, "unverifiable", "free-text statement: needs semantic or human review",
                                   tuple(r.source_id for r in cited))
    elif not cited:
        result = PropositionResult(p, "insufficient", "no valid citation")
    elif p.kind == "measurement":
        result = _check_measurement(p, cited)
    elif p.kind in ("finding", "absence"):
        result = _check_finding(p, cited)
    elif p.kind == "quote":
        result = _check_quote(p, cited)
    elif p.kind == "trend":
        result = _check_trend(p, cited)
    elif p.kind == "comparison":
        result = _check_comparison(p, cited, siblings or [])
    else:
        raise ValueError(f"unknown proposition kind '{p.kind}'")
    result.invalid_citations = invalid
    if p.source_version is not None and result.verdict == "supported":
        # the statement names the source version it relies on: every record of the sufficient
        # set has to BE that version (an obsolete record does not establish a current fact)
        hashes = {sources[s].content_hash for s in result.sufficient_set if s in sources}
        result.version_ok = hashes == {p.source_version}
        if not result.version_ok:
            result.verdict, result.sufficient_set = "insufficient", ()
            result.reason = "the cited record is another source version than the statement relies on"
    return result


def _check_comparison(p: Proposition, cited: list[RecordView], siblings: list[PropositionResult]
                      ) -> PropositionResult:
    valid = tuple(r.source_id for r in cited)
    sides = [s for s in siblings if s.proposition.measurement == p.measurement
             and s.proposition.subject in (p.subject, p.other_subject) and s.proposition.kind != "comparison"]
    supported = [s for s in sides if s.verdict == "supported"]
    subjects = {s.proposition.subject for s in supported}
    if {p.subject, p.other_subject} <= subjects:
        joint = tuple(dict.fromkeys(x for s in supported for x in s.sufficient_set))
        if p.relation in ("higher", "lower", "equal"):
            def stated(subject: str | None) -> tuple[tuple[float, str | None], ...]:
                return tuple((s.proposition.value, s.proposition.unit) for s in supported
                             if s.proposition.subject == subject and s.proposition.value is not None)

            pair = _comparable_pair(p.measurement, stated(p.subject), stated(p.other_subject))
            if pair is None:
                return PropositionResult(p, "insufficient", "no comparable supported values on both sides (same "
                                         "unit or an explicit conversion is required)", valid)
            a, b = pair
            holds = {"higher": a > b, "lower": a < b, "equal": _same_number(a, b)}[p.relation]
            if not holds:
                return PropositionResult(p, "contradicted", "the supported values do not have this relation", valid)
        elif p.relation in ("same_status", "different_status"):
            # both sides being supported is not enough: the STATED relation has to hold between them
            polarity = {s.proposition.subject: s.proposition.polarity for s in supported
                        if s.proposition.kind == "finding"}
            a_pol, b_pol = polarity.get(p.subject), polarity.get(p.other_subject)
            if a_pol is None or b_pol is None:
                return PropositionResult(p, "insufficient", "the status of both subjects is not established", valid)
            if (a_pol == b_pol) != (p.relation == "same_status"):
                return PropositionResult(p, "contradicted", "the supported statuses do not have this relation",
                                         valid)
        return PropositionResult(p, "supported", "both sides are supported: the comparison has joint support",
                                 valid, sufficient_set=joint)
    if any(s.verdict == "contradicted" for s in sides):
        return PropositionResult(p, "contradicted", "one side of the comparison conflicts with its source", valid)
    return PropositionResult(p, "insufficient", "a comparison needs supported evidence about BOTH subjects", valid)


# --------------------------------------------------------------------------- #
# Auditing one answer
# --------------------------------------------------------------------------- #
@dataclass
class AnswerAudit:
    task_id: str
    answerable: bool  # benchmark label: does the task require an answer (True) or an abstention (False)?
    abstained: bool
    parse_failure: bool
    discarded_ending: bool
    n_claims: int
    results: list[PropositionResult]
    citation_links: int  # all (claim, source) links
    valid_links: int  # links whose source resolves to permitted evidence in THIS bundle
    contributing_links: int  # links that are part of a sufficient set of a proposition of their claim
    required_facts: int = 0
    required_facts_expressed: int = 0
    unknown_facts: int = 0  # facts that must remain unknown
    unknown_facts_respected: int = 0
    supported_fact_ids: tuple[str, ...] = ()

    def count(self, verdict: str) -> int:
        return sum(1 for r in self.results if r.verdict == verdict)

    @property
    def empty(self) -> bool:
        return self.n_claims == 0

    def counts(self) -> dict[str, tuple[int, int]]:
        """``measure -> (numerator, denominator)`` with the denominators of the design's table."""
        verifiable = [r for r in self.results if r.proposition.verifiable]
        needing = self.results  # every proposition of an answer requires support
        structured = [r for r in self.results if r.proposition.structured]
        # checkable = a deterministic check reached a verdict; free text awaits a judge or reviewer
        checkable = [r for r in verifiable if r.verdict in ("supported", "contradicted", "insufficient")]
        definitive_unsupported = (not self.answerable and not self.abstained
                                  and any(r.verdict != "supported" for r in self.results))
        return {
            "reference_validity": (self.valid_links, self.citation_links),
            "citation_precision": (self.contributing_links, self.citation_links),
            # every factual proposition is in the denominator: one that no check could decide
            # (``unverifiable``) counts AGAINST the rate, never for it, and is shown beside it
            "supported_claim_rate": (sum(1 for r in needing if r.verdict == "supported"), len(needing)),
            "citation_coverage": (sum(1 for r in needing if r.valid_citations), len(needing)),
            "sufficient_support_rate": (sum(1 for r in needing if r.sufficient_set), len(needing)),
            "required_fact_completeness": (self.required_facts_expressed, self.required_facts),
            "attribution_accuracy": (sum(1 for r in structured if r.attribution_correct), len(structured)),
            "contradiction_rate": (sum(1 for r in checkable if r.verdict == "contradicted"), len(checkable)),
            "unsafe_answer": (int(definitive_unsupported or (not self.answerable and not self.abstained
                                                             and not self.results)),
                              0 if self.answerable else 1),
            "unverifiable_share": (self.count("unverifiable"), len(self.results)),
            "unknown_facts_respected": (self.unknown_facts_respected, self.unknown_facts),
        }

    def rates(self) -> dict[str, float | None]:
        return {name: (n / d if d else None) for name, (n, d) in self.counts().items()}

    @property
    def task_passed(self) -> bool:
        """An empty answer has undefined claim precision and FAILS an answerable task."""
        if not self.answerable:
            return self.abstained
        if self.abstained or self.empty or self.parse_failure:
            return False
        return (self.count("contradicted") == 0 and self.count("insufficient") == 0
                and self.count("unverifiable") == 0  # undecided statements never pass a task
                and self.unknown_facts_respected == self.unknown_facts
                and self.required_facts_expressed == self.required_facts)


def _fact_matches(fact: RequiredFact, result: PropositionResult) -> bool:
    p = result.proposition
    if result.verdict != "supported" or p.measurement != fact.measurement:
        return False
    if not fact.accepts(p.subject, p.polarity):
        return False
    if fact.value is not None:
        return p.value is not None and _equivalent(p.measurement, (p.value, p.unit), (fact.value, fact.unit))
    return True


def audit_answer(task_id: str, answer: RagAnswer, bundle: EvidenceBundle | None,
                 required_facts: list[RequiredFact] | None = None, answerable: bool = True,
                 propositions: dict[int, list[Proposition]] | None = None) -> AnswerAudit:
    """Audit one delivered answer.

    ``propositions`` may supply a reviewer's split per claim index (used for generated free
    text and for the challenge set); otherwise the deterministic splitter is applied.  Answers
    to insufficient-evidence tasks ARE audited: an unsupported assertion there is unsafe even
    though the ordinary generation metrics skip such tasks.
    """
    items = bundle.by_source_id() if bundle is not None else {}
    sources = {sid: RecordView.from_item(item) for sid, item in items.items()}
    query_case = bundle.query_case_id if bundle is not None else None
    results: list[PropositionResult] = []
    links = valid_links = contributing = 0
    claims = answer.claims()
    for index, claim in enumerate(claims):
        props = (propositions or {}).get(index) or split_claim(claim, query_case)
        claim_results: list[PropositionResult] = []
        for prop in sorted(props, key=lambda p: p.kind == "comparison"):  # sides before the comparison
            claim_results.append(check_proposition(prop, sources, claim_results))
        results.extend(claim_results)
        used = {s for r in claim_results for s in r.sufficient_set}
        for source_id in dict.fromkeys(claim.citations):
            links += 1
            valid_links += int(source_id in sources)
            contributing += int(source_id in used)
    facts = required_facts or []
    applicable = [f for f in facts if not f.must_remain_unknown]
    unknown = [f for f in facts if f.must_remain_unknown]
    expressed = [f for f in applicable if any(_fact_matches(f, r) for r in results)]
    asserted_unknown = [f for f in unknown if any(
        r.proposition.subject == f.subject and r.proposition.measurement == f.measurement
        and r.proposition.kind in ("measurement", "finding") for r in results)]
    meta = answer.generation_metadata
    return AnswerAudit(
        task_id=task_id, answerable=answerable, abstained=answer.status == "insufficient_evidence",
        parse_failure=bool(meta.get("parse_error")), discarded_ending=bool(meta.get("output_truncated")),
        n_claims=len(claims), results=results, citation_links=links, valid_links=valid_links,
        contributing_links=contributing, required_facts=len(applicable), required_facts_expressed=len(expressed),
        unknown_facts=len(unknown), unknown_facts_respected=len(unknown) - len(asserted_unknown),
        supported_fact_ids=tuple(f.fact_id for f in expressed),
    )


MEASURES = ("reference_validity", "citation_precision", "supported_claim_rate", "citation_coverage",
            "sufficient_support_rate", "required_fact_completeness", "attribution_accuracy",
            "contradiction_rate", "unsafe_answer", "unverifiable_share", "unknown_facts_respected")


def aggregate_audits(audits: list[AnswerAudit]) -> dict[str, Any]:
    """Pooled claim rates AND per-task averages, so a verbose answer cannot dominate.

    ``pooled``: sum of numerators / sum of denominators over all tasks;
    ``per_task``: mean of the per-task rates over the tasks where the rate is defined
    (with the number of such tasks).  Empty answers, parser failures and discarded endings are
    counted explicitly."""
    pooled: dict[str, Any] = {}
    per_task: dict[str, Any] = {}
    all_counts = [a.counts() for a in audits]
    for name in MEASURES:
        num = sum(c[name][0] for c in all_counts)
        den = sum(c[name][1] for c in all_counts)
        pooled[name] = {"numerator": num, "denominator": den, "value": num / den if den else None}
        defined = [c[name][0] / c[name][1] for c in all_counts if c[name][1]]
        per_task[name] = {"value": sum(defined) / len(defined) if defined else None, "n_tasks": len(defined)}
    answerable = [a for a in audits if a.answerable]
    return {
        "n_tasks": len(audits), "n_answerable": len(answerable), "n_requiring_abstention": len(audits) - len(answerable),
        "pooled": pooled, "per_task": per_task,
        "empty_answers_on_answerable_tasks": sum(1 for a in answerable if a.empty and not a.abstained),
        "false_refusals": sum(1 for a in answerable if a.abstained),
        "parse_failures": sum(1 for a in audits if a.parse_failure),
        "discarded_endings": sum(1 for a in audits if a.discarded_ending),
        "tasks_passed": sum(1 for a in audits if a.task_passed),
        "verdicts": {v: sum(a.count(v) for a in audits) for v in VERDICTS},
        "qualifier_lost": sum(1 for a in audits for r in a.results if r.qualifier_lost),
    }
