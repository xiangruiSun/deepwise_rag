"""Online evaluation, drift, release and root-cause analysis (design section 11).

Tooling only.  There is no production traffic in this repository: everything here is
exercised on synthetic events, and real abandonment, prevalence or user impact cannot be
inferred from replay.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

DRIFT_KINDS = {
    "input": ("modality_availability", "query_category", "query_length", "source_revision", "unit_mix"),
    "quality": ("success", "support", "refusal"),
    "system": ("latency", "retries", "cost", "missing_traces"),
}
TRACKED_MEASURES = ("judged_coverage", "ndcg@10", "required_fact_retention", "supported_completeness",
                    "false_refusal", "wrong_case_attribution", "scope_violations")


# --------------------------------------------------------------------------- #
# Sampling with retained inclusion probabilities
# --------------------------------------------------------------------------- #
@dataclass
class SamplingPlan:
    """Full coverage for inexpensive critical checks, random sampling for prevalence,
    stratification for rare intents, event-triggered sampling for failures and risk-weighted
    oversampling for severe outcomes."""

    base_rate: float = 0.05
    stratum_rates: dict[str, float] = field(default_factory=dict)   # rare intents
    risk_rates: dict[str, float] = field(default_factory=dict)      # severe outcomes
    always: tuple[str, ...] = ()                                    # event-triggered: failure classes sampled at 1.0
    seed: int = 13

    def probability(self, event: dict[str, Any]) -> float:
        if event.get("error_class") in self.always or event.get("outcome") in self.always:
            return 1.0
        p = self.stratum_rates.get(str(event.get("stratum")), self.base_rate)
        p = max(p, self.risk_rates.get(str(event.get("risk")), 0.0))
        return min(1.0, p)


def draw_sample(events: Iterable[dict[str, Any]], plan: SamplingPlan,
                eligible: Callable[[dict[str, Any]], bool] = lambda e: True) -> dict[str, Any]:
    """Filter for evaluation eligibility and privacy BEFORE sampling, then sample and keep the
    inclusion probability with every sampled event."""
    rows = list(events)
    passed = [e for e in rows if eligible(e)]
    sampled = []
    for event in passed:
        p = plan.probability(event)
        if random.Random(f"{plan.seed}:{event['event_id']}").random() < p:
            sampled.append({**event, "inclusion_probability": p, "design_weight": 1.0 / p})
    return {"n_events": len(rows), "n_eligible": len(passed), "n_ineligible": len(rows) - len(passed),
            "n_sampled": len(sampled), "sampled": sampled,
            "sampling_loss_by_stratum": {
                s: {"eligible": n, "sampled": sum(1 for e in sampled if str(e.get("stratum")) == s)}
                for s, n in sorted(Counter(str(e.get("stratum")) for e in passed).items())}}


def design_weighted_rate(sampled: Iterable[dict[str, Any]], flag: str) -> dict[str, Any]:
    """Horvitz-Thompson style ratio estimate of a population rate from a probability sample.
    An event without an inclusion probability is NOT usable: biased incident samples must be
    kept separate when their probabilities are unknown."""
    rows = list(sampled)
    unknown = [e for e in rows if not e.get("inclusion_probability")]
    usable = [e for e in rows if e.get("inclusion_probability")]
    total = sum(1.0 / e["inclusion_probability"] for e in usable)
    hits = sum(1.0 / e["inclusion_probability"] for e in usable if e.get(flag))
    return {"n_sampled": len(usable), "n_without_probability_excluded": len(unknown),
            "estimated_population": total, "weighted_rate": hits / total if total else None,
            "unweighted_rate": (sum(1 for e in usable if e.get(flag)) / len(usable)) if usable else None}


def grading_queue_reconciliation(expected: int, enqueued: int, completed: int, reviewed: int,
                                 failures: dict[str, int] | None = None) -> dict[str, Any]:
    """Compare expected, enqueued, completed and reviewed counts of the grading queue."""
    failures = failures or {}
    return {"expected": expected, "enqueued": enqueued, "completed": completed, "reviewed": reviewed,
            "not_enqueued": expected - enqueued, "backlog": enqueued - completed - sum(failures.values()),
            "grader_failures": dict(sorted(failures.items())),
            "coverage": completed / expected if expected else None,
            "reconciled": expected == enqueued and enqueued == completed + sum(failures.values())}


JOB_STATES = ("enqueued", "running", "completed", "failed", "reviewed")


@dataclass
class GradingJob:
    job_id: str
    event_id: str
    cohort: str                     # the historical cohort (e.g. the day) the graded event belongs to
    enqueued_at: float
    state: str = "enqueued"
    completed_at: float | None = None
    failure_reason: str | None = None
    verdict: str | None = None
    revisions: int = 0              # how often a later grade replaced an earlier one


class GradingQueue:
    """The separate grading queue: eligible sampled evidence goes in, grades come out later.

    It stores job state, completion time and failure reason; reports queue age and scoring
    delay independently of user latency; and lets a LATE grade revise the cohort the event
    belongs to (not the day the grade arrived).  A grader failure is an evaluation failure and
    is counted as such, never as a product failure."""

    def __init__(self) -> None:
        self.jobs: dict[str, GradingJob] = {}

    def enqueue(self, event_id: str, cohort: str, at: float) -> GradingJob:
        job = GradingJob(f"job:{event_id}", event_id, cohort, at)
        if job.job_id in self.jobs:
            raise ValueError(f"event {event_id} is already enqueued: an ambiguous join is rejected")
        self.jobs[job.job_id] = job
        return job

    def complete(self, event_id: str, verdict: str, at: float) -> GradingJob:
        job = self.jobs[f"job:{event_id}"]
        if at < job.enqueued_at:
            raise ValueError("a grade cannot be completed before it was enqueued")
        if job.verdict is not None and job.verdict != verdict:
            job.revisions += 1
        job.state, job.verdict, job.completed_at, job.failure_reason = "completed", verdict, at, None
        return job

    def fail(self, event_id: str, reason: str, at: float) -> GradingJob:
        job = self.jobs[f"job:{event_id}"]
        job.state, job.failure_reason, job.completed_at = "failed", reason, at
        return job

    def review(self, event_id: str) -> GradingJob:
        job = self.jobs[f"job:{event_id}"]
        if job.state != "completed":
            raise ValueError("only a completed grade can be reviewed")
        job.state = "reviewed"
        return job

    def report(self, expected: int, now: float) -> dict[str, Any]:
        """Expected, enqueued, completed and reviewed counts; queue age of the open jobs; p95
        scoring delay of the finished ones; failures by reason; the measure per cohort."""
        jobs = list(self.jobs.values())
        done = [j for j in jobs if j.state in ("completed", "reviewed")]
        failed = [j for j in jobs if j.state == "failed"]
        open_jobs = [j for j in jobs if j.state in ("enqueued", "running")]
        delays = sorted(j.completed_at - j.enqueued_at for j in done if j.completed_at is not None)
        ages = sorted(now - j.enqueued_at for j in open_jobs)
        cohorts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for job in jobs:
            cohorts[job.cohort]["jobs"] += 1
            if job.state in ("completed", "reviewed"):
                cohorts[job.cohort]["graded"] += 1
                cohorts[job.cohort][f"verdict:{job.verdict}"] += 1
            cohorts[job.cohort]["revised"] += int(job.revisions > 0)
        return {
            **grading_queue_reconciliation(expected, len(jobs), len(done), sum(1 for j in jobs if j.state == "reviewed"),
                                           dict(Counter(str(j.failure_reason) for j in failed))),
            "states": dict(sorted(Counter(j.state for j in jobs).items())),
            "queue_age_max": ages[-1] if ages else None,
            "queue_age_p95": ages[min(len(ages) - 1, int(0.95 * len(ages)))] if ages else None,
            "scoring_delay_p95": delays[min(len(delays) - 1, int(0.95 * len(delays)))] if delays else None,
            "late_grade_revisions": sum(j.revisions for j in jobs),
            "by_cohort": {c: dict(v) for c, v in sorted(cohorts.items())},
        }


# --------------------------------------------------------------------------- #
# Randomized experiment plan (tooling; no traffic exists to run one)
# --------------------------------------------------------------------------- #
PLAN_FIELDS = ("allocation", "primary_endpoint", "minimum_useful_effect", "planned_sample", "duration",
               "stopping_rules", "guardrails", "randomization_unit")


@dataclass
class ExperimentPlan:
    """Everything that must be declared BEFORE a randomized A/B study.  ``allocation`` maps an
    arm to its share; ``randomization_unit`` is the researcher or research team (a unit is
    never split across arms)."""

    name: str
    allocation: dict[str, float] = field(default_factory=dict)
    primary_endpoint: str = ""
    minimum_useful_effect: float | None = None
    planned_sample: int | None = None
    duration: str = ""
    stopping_rules: tuple[str, ...] = ()
    guardrails: tuple[str, ...] = ()
    randomization_unit: str = ""
    approved_for_research_study: bool = False
    task_source: str = ""           # "synthetic" | "approved_research_tasks"
    seed: int = 13

    def problems(self) -> list[str]:
        out = [f"'{name}' is not declared" for name in PLAN_FIELDS if not getattr(self, name)]
        if self.allocation and abs(sum(self.allocation.values()) - 1.0) > 1e-9:
            out.append("allocation shares do not sum to 1")
        if not self.approved_for_research_study:
            out.append("the study is not approved for research: do not run it")
        if self.task_source not in ("synthetic", "approved_research_tasks"):
            out.append("tasks must be synthetic or approved research tasks; patient care stays outside the study")
        return out

    def assign(self, unit: str) -> str:
        """Deterministic arm of one randomization unit."""
        draw = random.Random(f"{self.seed}:{self.name}:{unit}").random()
        cumulative = 0.0
        for arm, share in sorted(self.allocation.items()):
            cumulative += share
            if draw < cumulative:
                return arm
        return sorted(self.allocation)[-1]


def allocation_balance(plan: ExperimentPlan, observed: dict[str, int], threshold: float = 3.841) -> dict[str, Any]:
    """Sample-ratio check: observed units per arm against the declared allocation (Pearson
    chi-square; the default threshold is the 5% critical value for one degree of freedom and
    must be replaced for more than two arms).  A mismatch invalidates the comparison."""
    n = sum(observed.values())
    expected = {arm: share * n for arm, share in plan.allocation.items()}
    unknown = sorted(set(observed) - set(plan.allocation))
    chi = sum((observed.get(arm, 0) - e) ** 2 / e for arm, e in expected.items() if e > 0)
    return {"n_units": n, "observed": dict(sorted(observed.items())), "expected": expected, "chi_square": chi,
            "threshold": threshold, "degrees_of_freedom": max(len(plan.allocation) - 1, 0),
            "arms_not_in_plan": unknown, "balanced": chi <= threshold and not unknown and n > 0}


def analyze_by_assigned_group(plan: ExperimentPlan, units: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Intention-to-treat summary.  ``units``: ``{"unit", "exposed_arm", "completed": bool}``.
    Every unit is analysed in the arm the plan ASSIGNED, whatever it was exposed to; crossovers
    are counted.  Canary exposure alone does not establish causality: without the plan's
    randomization this function must not be used."""
    problems = plan.problems()
    rows = list(units)
    arms: dict[str, dict[str, int]] = {arm: {"n": 0, "completed": 0, "crossovers": 0} for arm in plan.allocation}
    for row in rows:
        arm = plan.assign(str(row["unit"]))
        arms[arm]["n"] += 1
        arms[arm]["completed"] += int(bool(row.get("completed")))
        arms[arm]["crossovers"] += int(row.get("exposed_arm") not in (None, arm))
    rates = {arm: (v["completed"] / v["n"] if v["n"] else None) for arm, v in arms.items()}
    balance = allocation_balance(plan, {arm: v["n"] for arm, v in arms.items()})
    return {"plan_problems": problems, "arms": arms, "completion_rate": rates, "allocation_balance": balance,
            "n_units": len(rows), "planned_sample": plan.planned_sample,
            "sample_reached": plan.planned_sample is not None and len(rows) >= plan.planned_sample,
            "interpretable": not problems and balance["balanced"]
            and plan.planned_sample is not None and len(rows) >= plan.planned_sample}


# --------------------------------------------------------------------------- #
# Drift
# --------------------------------------------------------------------------- #
def population_stability_index(baseline: dict[str, float], current: dict[str, float], floor: float = 1e-4) -> float:
    """PSI between two categorical distributions (counts or shares)."""
    keys = set(baseline) | set(current)
    b_total, c_total = sum(baseline.values()) or 1.0, sum(current.values()) or 1.0
    psi = 0.0
    for key in keys:
        b = max(baseline.get(key, 0.0) / b_total, floor)
        c = max(current.get(key, 0.0) / c_total, floor)
        psi += (c - b) * math.log(c / b)
    return psi


def drift_report(baseline: dict[str, Any], current: dict[str, Any], psi_alert: float = 0.25,
                 relative_alert: float = 0.2, min_n: int = 30) -> dict[str, Any]:
    """Separate input, quality and system drift between a matched baseline window and the
    current window.  ``baseline`` / ``current``: ``{"n", "input": {name: distribution},
    "quality": {name: rate}, "system": {name: value}}``.  A window below ``min_n`` is reported
    as too small to judge, never as "no drift"."""
    out: dict[str, Any] = {"baseline_n": baseline.get("n"), "current_n": current.get("n"), "alerts": [],
                           "input": {}, "quality": {}, "system": {}}
    small = min(baseline.get("n") or 0, current.get("n") or 0) < min_n
    out["sample_adequate"] = not small
    for name, dist in (current.get("input") or {}).items():
        base = (baseline.get("input") or {}).get(name)
        if base is None:
            out["input"][name] = {"status": "no_baseline"}
            continue
        psi = population_stability_index(base, dist)
        out["input"][name] = {"psi": psi, "alert": psi >= psi_alert and not small}
        if psi >= psi_alert and not small:
            out["alerts"].append(f"input drift: {name} (PSI {psi:.3f})")
    for kind in ("quality", "system"):
        for name, value in (current.get(kind) or {}).items():
            base = (baseline.get(kind) or {}).get(name)
            if base is None or value is None:
                out[kind][name] = {"status": "not_comparable"}
                continue
            delta = value - base
            relative = abs(delta) / abs(base) if base else (0.0 if delta == 0 else math.inf)
            alert = relative >= relative_alert and not small
            out[kind][name] = {"baseline": base, "current": value, "delta": delta, "alert": alert}
            if alert:
                out["alerts"].append(f"{kind} drift: {name} ({base:.4g} -> {value:.4g})")
    if small:
        out["alerts"].append("window too small to judge drift")
    return out


def within_slice_deltas(baseline: dict[str, dict[str, float]], current: dict[str, dict[str, float]],
                        ) -> dict[str, Any]:
    """Compare within-slice rates before attributing an aggregate movement (a change of MIX can
    move the aggregate while every slice is unchanged).  ``{slice: {"n", "rate"}}``."""
    def overall(rows: dict[str, dict[str, float]]) -> float | None:
        n = sum(r["n"] for r in rows.values())
        return sum(r["n"] * r["rate"] for r in rows.values()) / n if n else None

    slices = {s: {"baseline": baseline[s]["rate"], "current": current[s]["rate"],
                  "delta": current[s]["rate"] - baseline[s]["rate"]}
              for s in sorted(set(baseline) & set(current))}
    a, b = overall(baseline), overall(current)
    largest = max((abs(v["delta"]) for v in slices.values()), default=0.0)
    aggregate = None if a is None or b is None else b - a
    return {"aggregate_delta": aggregate, "slices": slices, "largest_within_slice_delta": largest,
            "mix_shift_only": aggregate is not None and abs(aggregate) > 1e-9 and largest < 1e-9}


def judge_drift(frozen_outputs: list[dict[str, Any]], rescore: Callable[[dict[str, Any]], str]) -> dict[str, Any]:
    """Re-score FROZEN outputs with the current judge.  The outputs did not change, so every
    changed verdict is judge drift, not a product change.  ``frozen_outputs``:
    ``{"id", "verdict", ...}``."""
    changed = []
    for row in frozen_outputs:
        new = rescore(row)
        if new != row["verdict"]:
            changed.append({"id": row["id"], "frozen": row["verdict"], "current": new})
    return {"n_frozen_outputs": len(frozen_outputs), "n_changed": len(changed), "changed": changed,
            "judge_drift": bool(changed),
            "agreement_with_frozen": 1.0 - len(changed) / len(frozen_outputs) if frozen_outputs else None}


def wilson_interval(numerator: float, denominator: float, z: float = 1.959964) -> tuple[float, float] | None:
    """Wilson score interval of a proportion (95% by default); ``None`` for an empty denominator."""
    if denominator <= 0:
        return None
    p = numerator / denominator
    centre = p + z * z / (2 * denominator)
    half = z * math.sqrt(p * (1 - p) / denominator + z * z / (4 * denominator * denominator))
    scale = 1 + z * z / denominator
    return max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale)


def daily_review(window: str, baseline_window: str, eligible: int, evaluated: int, versions: dict[str, str],
                 measures: dict[str, dict[str, Any]], previous: dict[str, float | None] | None = None,
                 ) -> dict[str, Any]:
    """The rows of the daily review: window, matched baseline window, eligible and evaluated
    counts, coverage, versions, uncertainty and day-over-day change."""
    previous = previous or {}
    rows = {}
    for name, m in measures.items():
        before = previous.get(name)
        rows[name] = {**m, "day_over_day": None if before is None or m.get("value") is None
                      else m["value"] - before}
    return {"window": window, "baseline_window": baseline_window, "eligible": eligible, "evaluated": evaluated,
            "coverage": evaluated / eligible if eligible else None, "versions": versions, "measures": rows,
            "untracked_measures": [m for m in TRACKED_MEASURES if m not in measures]}


def cluster_failures(failures: Iterable[dict[str, Any]], keys: tuple[str, ...] = ("stage", "error_class"),
                     ) -> list[dict[str, Any]]:
    """Group similar failures so that one boundary is changed at a time."""
    grouped: dict[tuple[Any, ...], list[str]] = defaultdict(list)
    for failure in failures:
        grouped[tuple(failure.get(k) for k in keys)].append(str(failure.get("trace_id")))
    return sorted(({**dict(zip(keys, key, strict=True)), "count": len(traces), "example_traces": traces[:3]}
                   for key, traces in grouped.items()), key=lambda r: -r["count"])


# --------------------------------------------------------------------------- #
# Release checklist and root-cause template
# --------------------------------------------------------------------------- #
RELEASE_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("contracts", "every change", "Schema, unit and dependency contracts pass"),
    ("regressions", "every change", "Affected regressions and high-risk cases pass"),
    ("full_benchmark", "material change", "Full benchmark and calibrated semantic grading were run"),
    ("reproducibility", "before exposure", "The run is reproducible from its manifest"),
    ("sample_adequacy", "before exposure", "Paired coverage and slice sizes are adequate"),
    ("privacy", "before exposure", "No restricted payload leaves its environment; trace links are not payload links"),
    ("critical_failures", "before exposure", "No confirmed critical breach"),
    ("protected_slices", "before exposure", "Protected-slice margins hold"),
    ("performance_budgets", "before exposure", "Latency and cost are within budget"),
    ("rollback_readiness", "before exposure", "Previous compatible index, bundle policy and generator are restorable"),
    ("monitoring_plan", "before canary", "Monitoring frequency, detection deadline and rollback authority are named"),
    ("owner_signature", "before exposure", "A named accountable owner signed the decision memo"),
)
ROLLBACK_STEPS = ("Withdraw the candidate", "Restore the previous compatible index, bundle policy and generator",
                  "Invalidate affected caches", "Verify current permissions before resuming research access")


def release_checklist(results: dict[str, bool | None], notes: dict[str, str] | None = None) -> dict[str, Any]:
    """``results[check]``: True = passed, False = failed, None/missing = NOT MEASURED.
    A missing mandatory measure is insufficient evidence; a confirmed critical breach blocks."""
    notes = notes or {}
    rows = []
    for key, when, text in RELEASE_CHECKS:
        value = results.get(key)
        status = "passed" if value is True else "failed" if value is False else "not_measured"
        rows.append({"check": key, "when": when, "requirement": text, "status": status, "note": notes.get(key, "")})
    failed = [r["check"] for r in rows if r["status"] == "failed"]
    missing = [r["check"] for r in rows if r["status"] == "not_measured"]
    if "critical_failures" in failed:
        verdict = "blocked"
    elif failed or missing:
        verdict = "insufficient_evidence"
    else:
        verdict = "ready_for_staged_exposure"
    return {"rows": rows, "failed": failed, "not_measured": missing, "verdict": verdict,
            "rollback_steps": list(ROLLBACK_STEPS)}


def render_checklist(checklist: dict[str, Any]) -> str:
    lines = [f"Release verdict: **{checklist['verdict']}**", "", "| Check | When | Requirement | Status | Note |",
             "|---|---|---|---|---|"]
    lines += [f"| {r['check']} | {r['when']} | {r['requirement']} | {r['status']} | {r['note']} |"
              for r in checklist["rows"]]
    lines += ["", "Rollback: " + "; ".join(checklist["rollback_steps"]) + "."]
    return "\n".join(lines) + "\n"


RCA_BOUNDARIES = ("input and prompt", "source and index", "retrieval", "ranking", "context", "generation",
                  "tool state", "post-processing", "evaluator")


def rca_template(symptom: str, trace_id: str | None, stage_of_first_loss: str | None = None) -> str:
    """Root-cause analysis record.  Only independently confirmed failures enter the regression
    collection."""
    rows = "\n".join(f"| {b} | | | |" for b in RCA_BOUNDARIES)
    return (
        f"# Root-cause analysis\n\n"
        f"- Symptom: {symptom}\n- Trace: {trace_id or 'NOT LINKED — link a trace before analysis'}\n"
        f"- First stage where the evidence was lost (from the trace): {stage_of_first_loss or 'not determined'}\n"
        f"- Owner: \n- Next review date: \n\n"
        f"## Boundary inspection (change ONE boundary at a time)\n\n"
        f"| Boundary | Observation | Competing explanation | Ruled out by |\n|---|---|---|---|\n{rows}\n\n"
        f"## Similar failures (cluster)\n\n## Repair\n\n"
        f"## Verification\n\n- [ ] the incident itself\n- [ ] neighbouring slices\n- [ ] untouched examples\n\n"
        f"## Regression collection\n\n- [ ] failure independently confirmed (required before it becomes a case)\n"
    )
