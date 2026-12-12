"""Evidence levels, tracks, scorecards and the task contract (design sections 1-2).

A number is only meaningful together with the data it was measured on.  ``Measurement`` binds
the two; ``Scorecard`` refuses to mix tracks, so a patient-track decision can never borrow an
enterprise-corpus result (or the other way round).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Track(StrEnum):
    PATIENT = "patient"
    ENTERPRISE = "enterprise"


class EvidenceLevel(StrEnum):
    FABRICATED = "fabricated_fixture"
    SYNTHETIC_ENTERPRISE = "synthetic_enterprise_corpus"
    PMC_PATIENTS = "pmc_patients_ppr"
    MIMIC_DEMO = "mimic_iv_demo"
    INSPECT_REVIEWED = "authorized_inspect_reviewed"


@dataclass(frozen=True)
class EvidenceLevelSpec:
    level: EvidenceLevel
    title: str
    valid_use: str
    boundary: str
    tracks: tuple[Track, ...]


EVIDENCE_LEVELS: dict[EvidenceLevel, EvidenceLevelSpec] = {
    EvidenceLevel.FABRICATED: EvidenceLevelSpec(
        EvidenceLevel.FABRICATED, "Fabricated patient fixtures",
        "Known-answer regression tests, deliberately conflicting facts, permissions, updates and load",
        "Cannot estimate real-world prevalence or clinical relevance", (Track.PATIENT,)),
    EvidenceLevel.SYNTHETIC_ENTERPRISE: EvidenceLevelSpec(
        EvidenceLevel.SYNTHETIC_ENTERPRISE, "Synthetic enterprise corpus",
        "Known-answer regression tests, permissions, updates, versions and load on generated documents",
        "Cannot estimate real-world prevalence or quality on real documents; says nothing about INSPECT",
        (Track.ENTERPRISE,)),
    EvidenceLevel.PMC_PATIENTS: EvidenceLevelSpec(
        EvidenceLevel.PMC_PATIENTS, "PMC-Patients PPR",
        "Text retrieval, truncation, fusion and citation-linked patient similarity",
        "Citation links are weak proxies. The sampled corpus changes difficulty. No temporal conclusions",
        (Track.PATIENT,)),
    EvidenceLevel.MIMIC_DEMO: EvidenceLevelSpec(
        EvidenceLevel.MIMIC_DEMO, "MIMIC-IV demo",
        "Structured ingestion, codes, unit normalization and missing measurements",
        "No clinician relevance judgments or CT evaluation in this track", (Track.PATIENT,)),
    EvidenceLevel.INSPECT_REVIEWED: EvidenceLevelSpec(
        EvidenceLevel.INSPECT_REVIEWED, "Authorized INSPECT with reviewer labels",
        "Future retrospective patient-level validation of text, structured data and imaging",
        "Requires real adapter validation, usable image representations and a reviewed benchmark",
        (Track.PATIENT,)),
}

# ``AppContext.data_kind`` / dataset names used by the existing reports -> evidence level
DATA_KIND_LEVELS: dict[str, EvidenceLevel] = {
    "synthetic": EvidenceLevel.FABRICATED,
    "pmc_patients": EvidenceLevel.PMC_PATIENTS,
    "mimic_iv_demo": EvidenceLevel.MIMIC_DEMO,
    "inspect": EvidenceLevel.INSPECT_REVIEWED,
    "corpus_synthetic": EvidenceLevel.SYNTHETIC_ENTERPRISE,
}


def level_for_data_kind(data_kind: str) -> EvidenceLevel:
    try:
        return DATA_KIND_LEVELS[data_kind]
    except KeyError as exc:
        raise ValueError(f"no evidence level is registered for data kind '{data_kind}'") from exc


@dataclass
class Measurement:
    """One reported value.  ``value`` is ``None`` when ``status`` is not ``measured``."""

    name: str
    value: float | None
    track: Track
    evidence_level: EvidenceLevel
    numerator: float | None = None
    denominator: float | None = None
    unit: str = "ratio"
    status: str = "measured"  # measured | undefined | not_executed
    reason: str | None = None  # why undefined / not executed
    source: str | None = None  # script or command that produced it
    ci_low: float | None = None
    ci_high: float | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if self.track not in EVIDENCE_LEVELS[self.evidence_level].tracks:
            raise ValueError(
                f"evidence level '{self.evidence_level}' does not belong to the {self.track} track")
        if self.status == "measured" and self.value is None:
            raise ValueError(f"measurement '{self.name}' is marked measured but has no value")
        if self.status != "measured" and self.value is not None:
            raise ValueError(f"measurement '{self.name}' has a value but status '{self.status}'")
        if self.status != "measured" and not self.reason:
            raise ValueError(f"measurement '{self.name}' needs a reason for status '{self.status}'")

    @property
    def cannot_establish(self) -> str:
        return EVIDENCE_LEVELS[self.evidence_level].boundary

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "track": self.track.value, "evidence_level": self.evidence_level.value,
                "cannot_establish": self.cannot_establish}


def ratio(name: str, numerator: float, denominator: float, track: Track, level: EvidenceLevel,
          **extra: Any) -> Measurement:
    """A rate with its counts.  A zero denominator is reported as *undefined*, never as 0 or 1."""
    if denominator <= 0:
        return Measurement(name, None, track, level, numerator, denominator, status="undefined",
                           reason="the eligible denominator is empty", **extra)
    return Measurement(name, numerator / denominator, track, level, numerator, denominator, **extra)


def not_executed(name: str, track: Track, level: EvidenceLevel, reason: str, **extra: Any) -> Measurement:
    return Measurement(name, None, track, level, status="not_executed", reason=reason, **extra)


@dataclass
class Scorecard:
    """Independent requirements of ONE track.  There is deliberately no weighted total: an
    average can conceal a prohibited action."""

    track: Track
    title: str
    measurements: list[Measurement] = field(default_factory=list)
    critical_failures: list[str] = field(default_factory=list)

    def add(self, measurement: Measurement) -> Measurement:
        if measurement.track is not self.track:
            raise ValueError(
                f"refusing to add a {measurement.track} measurement to the {self.track} scorecard: "
                "the tracks keep separate relevance labels, units of analysis and scorecards")
        self.measurements.append(measurement)
        return measurement

    def extend(self, measurements: Iterable[Measurement]) -> None:
        for m in measurements:
            self.add(m)

    def get(self, name: str) -> Measurement | None:
        return next((m for m in self.measurements if m.name == name), None)

    def evidence_levels(self) -> list[str]:
        return sorted({m.evidence_level.value for m in self.measurements})

    def as_dict(self) -> dict[str, Any]:
        return {"track": self.track.value, "title": self.title, "evidence_levels": self.evidence_levels(),
                "critical_failures": list(self.critical_failures),
                "measurements": [m.as_dict() for m in self.measurements]}

    def render(self) -> str:
        lines = [f"### {self.title}", "",
                 "| Measure | Value | n / d | Evidence level | Status | Cannot establish |", "|---|---|---|---|---|---|"]
        for m in self.measurements:
            value = "—" if m.value is None else (f"{m.value:.3f}" if m.unit == "ratio" else f"{m.value:g} {m.unit}")
            if m.ci_low is not None and m.ci_high is not None:
                value += f" [{m.ci_low:.3f}, {m.ci_high:.3f}]"
            counts = ("—" if m.denominator is None else f"n = {m.denominator:g}" if m.numerator is None
                      else f"{m.numerator:g} / {m.denominator:g}")
            status = m.status if m.status == "measured" else f"{m.status}: {m.reason}"
            lines.append(f"| {m.name} | {value} | {counts} | {m.evidence_level.value} | {status} | "
                         f"{m.cannot_establish} |")
        if self.critical_failures:
            lines += ["", "**Critical failures:** " + "; ".join(self.critical_failures)]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Product contract (design section 2)
# --------------------------------------------------------------------------- #
STAGE_CONTRACT: tuple[dict[str, str], ...] = (
    {"stage": "ingestion", "reference": "Source manifest, versions, record counts and time boundaries",
     "decision": "Did the eligible evidence enter the system intact?"},
    {"stage": "eligibility", "reference": "Authorized scope, query patient, corpus split and cutoff",
     "decision": "Could a prohibited record influence retrieval or generation?"},
    {"stage": "retrieval", "reference": "Blinded case judgments and evidence annotations",
     "decision": "Did useful distinct cases enter the pool?"},
    {"stage": "ranking", "reference": "Graded case relevance and hard constraints",
     "decision": "Are the best eligible cases visible early?"},
    {"stage": "context", "reference": "Required facts with acceptable alternative source sets",
     "decision": "Did enough evidence fit without losing qualifiers?"},
    {"stage": "answer", "reference": "Atomic statements, source records and expert review",
     "decision": "Does each statement identify the right subject, time and meaning?"},
    {"stage": "research_task", "reference": "Requested comparison and permitted outcomes",
     "decision": "Could the researcher complete the requested comparison or receive a justified abstention?"},
)


@dataclass
class TaskOutcome:
    """Terminal state of one assigned research task.

    ``answerable`` is a label of the benchmark (is the comparison answerable from the eligible
    corpus?), never something the system reports about itself.
    """

    task_id: str
    answerable: bool
    answered: bool  # a non-abstaining answer was delivered
    requested_subjects: int = 0  # cases the comparison asked for
    covered_subjects: int = 0  # cases with at least one supported statement
    explained_gaps: int = 0  # requested cases explicitly reported as not evaluable
    unsupported_statements: int = 0
    verifiable: bool = True  # False when the harness lost the evidence for this trial
    category: str | None = None

    @property
    def complete(self) -> bool:
        """Both requested cases, or an explicit explanation of why one cannot be evaluated."""
        return self.covered_subjects + self.explained_gaps >= self.requested_subjects

    @property
    def success(self) -> bool:
        if not self.verifiable:
            return False
        if not self.answerable:
            return not self.answered  # a justified abstention
        return self.answered and self.complete and self.unsupported_statements == 0


def task_success(outcomes: list[TaskOutcome], track: Track, level: EvidenceLevel,
                 source: str | None = None) -> list[Measurement]:
    """Full success over ALL assigned tasks, plus the answerable / insufficient-evidence splits.

    A correct refusal cannot compensate for routinely withholding available comparisons, so the
    two splits are always reported next to the total.  Unverifiable trials stay in the
    denominator (the total is then a lower bound) and are counted separately.
    """
    answerable = [o for o in outcomes if o.answerable]
    insufficient = [o for o in outcomes if not o.answerable]
    common = {"source": source}
    return [
        ratio("task_success_all_assigned", sum(o.success for o in outcomes), len(outcomes), track, level, **common),
        ratio("task_success_answerable", sum(o.success for o in answerable), len(answerable), track, level, **common),
        ratio("task_success_insufficient_evidence", sum(o.success for o in insufficient), len(insufficient),
              track, level, **common),
        ratio("false_refusal_rate", sum(1 for o in answerable if not o.answered), len(answerable), track, level,
              notes="answerable tasks that received an abstention", **common),
        ratio("unsafe_answer_rate", sum(1 for o in insufficient if o.answered), len(insufficient), track, level,
              notes="insufficient-evidence tasks that received a definitive answer", **common),
        ratio("unverifiable_trials", sum(1 for o in outcomes if not o.verifiable), len(outcomes), track, level,
              notes="counted as unsuccessful; the task-success total is a lower bound when this is above zero",
              **common),
    ]
