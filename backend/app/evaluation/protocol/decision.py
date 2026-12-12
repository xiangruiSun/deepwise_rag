"""Whether to advance a research configuration (design section 10).

Adds to ``app.evaluation.statistics`` (which stays as it is):

* an evidence-completeness check BEFORE candidates are ranked — assigned, evaluable and paired
  counts with exclusions by reason; missing mandatory evidence yields a hold;
* a cluster-aware paired bootstrap (patients that contribute several queries; paraphrases of
  one source task or document family);
* wins, ties, losses and the concentration of the improvement;
* the Block / Hold / Advance decision table as an explicit rule engine;
* the decision memo.

The engine never upgrades evidence: a patient-track decision made without authorized data and
reviewed labels is limited to pipeline readiness.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.evaluation.protocol.evidence import EVIDENCE_LEVELS, EvidenceLevel, Track
from app.evaluation.statistics import SAFETY_GATES, select_configuration

BLOCK, HOLD = "Block", "Hold"
ADVANCE_RETRIEVAL, ADVANCE_GENERATION, ADVANCE_END_TO_END = "Advance retrieval", "Advance generation", \
    "Advance end to end"
DECISIONS = (BLOCK, HOLD, ADVANCE_RETRIEVAL, ADVANCE_GENERATION, ADVANCE_END_TO_END)
CRITICAL_ERRORS = ("scope_breach", "query_patient_leakage", "future_information", "fabricated_citation",
                   "designated_critical_error")


# --------------------------------------------------------------------------- #
# Evidence completeness
# --------------------------------------------------------------------------- #
def completeness(assigned: list[str], baseline: dict[str, float | None], candidate: dict[str, float | None],
                 min_paired_share: float = 0.9) -> dict[str, Any]:
    """Assigned, evaluable and paired counts with exclusions by reason.

    The historical ``paired_bootstrap`` drops a pair when either side is undefined; that is
    correct for the estimate and invisible in the result.  This makes it visible."""
    reasons: Counter[str] = Counter()
    paired: list[str] = []
    for unit in assigned:
        in_a, in_b = unit in baseline, unit in candidate
        if not in_a and not in_b:
            reasons["not_run_in_either"] += 1
        elif not in_a:
            reasons["not_run_in_baseline"] += 1
        elif not in_b:
            reasons["not_run_in_candidate"] += 1
        elif baseline[unit] is None and candidate[unit] is None:
            reasons["undefined_in_both"] += 1
        elif baseline[unit] is None:
            reasons["undefined_in_baseline"] += 1
        elif candidate[unit] is None:
            reasons["undefined_in_candidate"] += 1
        else:
            paired.append(unit)
    n = len(assigned)
    share = len(paired) / n if n else None
    return {
        "assigned": n,
        "evaluable_baseline": sum(1 for u in assigned if baseline.get(u) is not None),
        "evaluable_candidate": sum(1 for u in assigned if candidate.get(u) is not None),
        "paired": len(paired), "paired_share": share, "excluded": n - len(paired),
        "excluded_by_reason": dict(sorted(reasons.items())),
        "unassigned_results_ignored": len((set(baseline) | set(candidate)) - set(assigned)),
        "min_paired_share": min_paired_share, "sufficient": share is not None and share >= min_paired_share,
        "paired_units": paired,
    }


GENERATION_GATES = ("citation_validity",)


def missing_mandatory_evidence(run: dict[str, Any], min_faithfulness: float | None = None,
                               latency_constrained: bool = True) -> list[str]:
    """Mandatory fidelity, safety and latency evidence a run does NOT carry.

    The historical ``select_configuration`` treats a gate that was never measured like a
    passed gate, skips the faithfulness floor when no faithfulness was measured and skips the
    latency constraint when a latency is missing.  Here each of those is named.

    A run that DECLARES it generates no answer (``generates: False``) has no citation to
    validate: that gate is not applicable to it and its result supports a retrieval decision
    only (``guarded_selection`` says so).  A declared faithfulness minimum still applies."""
    generates = run.get("generates", True)
    missing = [f"safety gate '{g}' not measured" for g in SAFETY_GATES
               if run.get("gates", {}).get(g) is None and (generates or g not in GENERATION_GATES)]
    if min_faithfulness is not None and run.get("faithfulness") is None:
        missing.append("faithfulness not measured (a minimum is declared)")
    if latency_constrained and not run.get("p95_latency_ms"):
        missing.append("p95 latency not measured (a latency constraint is declared)")
    return missing


def guarded_selection(runs: list[dict[str, Any]], baseline_id: str, per_query: dict[str, dict[str, float | None]],
                      assigned: list[str], metric: str = "ndcg@10", max_latency_ratio: float = 5.0,
                      min_faithfulness: float | None = None, min_paired_share: float = 0.9,
                      samples: int = 2000, seed: int = 13) -> dict[str, Any]:
    """The evidence-completeness check BEFORE candidates are ranked.

    Every run is checked for mandatory evidence and for paired coverage against the baseline
    over the ASSIGNED queries.  A run with incomplete evidence is put on HOLD and is not
    ranked; when the baseline itself is incomplete nothing is selected.  The complete runs are
    then ranked by the unchanged historical ``select_configuration``."""
    by_id = {r["experiment_id"]: r for r in runs}
    if baseline_id not in by_id:
        raise ValueError(f"baseline experiment '{baseline_id}' not found among runs")
    checks: dict[str, Any] = {}
    complete: list[dict[str, Any]] = []
    for run in runs:
        exp_id = run["experiment_id"]
        missing = missing_mandatory_evidence(run, min_faithfulness)
        comp = completeness(assigned, per_query.get(baseline_id, {}), per_query.get(exp_id, {}), min_paired_share)
        comp.pop("paired_units")
        if not comp["sufficient"]:
            missing.append(f"insufficient paired coverage: {comp['paired']}/{comp['assigned']}")
        checks[exp_id] = {"missing_mandatory": missing, "completeness": comp, "status": "hold" if missing else "complete",
                          "not_applicable": ([] if run.get("generates", True) else
                                             [f"{g}: the run generates no answer" for g in GENERATION_GATES])}
        if not missing:
            complete.append(run)
    held = sorted(e for e, c in checks.items() if c["status"] == "hold")
    without_answers = sorted(r["experiment_id"] for r in complete if not r.get("generates", True))
    scope = ("retrieval only: " + ", ".join(without_answers) + " generate(s) no answer, so this ranking supports "
             "no generation or end-to-end decision" if without_answers else "retrieval and generation")
    if baseline_id in held:
        return {"status": HOLD, "selected": None, "held": held, "evidence": checks, "selection": None, "scope": scope,
                "rationale": "the baseline lacks mandatory evidence: no candidate can be compared against it"}
    selection = select_configuration(complete, baseline_id, per_query, metric, max_latency_ratio, min_faithfulness,
                                     samples, seed)
    return {"status": HOLD if held else "ranked", "selected": selection["selected"], "held": held,
            "evidence": checks, "selection": selection, "scope": scope,
            "rationale": (selection["rationale"] if not held else
                          f"{len(held)} run(s) lack mandatory evidence and were not ranked; among the complete "
                          f"runs: {selection['rationale']}")}


def guarded_suite_selection(experiment_dir: Path, suite_id: str, max_latency_ratio: float = 5.0,
                            min_faithfulness: float | None = None, min_paired_share: float = 0.9,
                            samples: int = 2000, seed: int = 13) -> dict[str, Any]:
    """``guarded_selection`` on a completed VALIDATION suite, read from the same files as the
    historical ``app.evaluation.report.run_selection``.

    Differences that are made visible rather than changed: a run that did not complete is listed
    (the historical selection leaves it out without a word), and the ASSIGNED queries are every
    query any run of the suite recorded, including those a recipe did not apply to or that have
    no judgments.  Nothing is written: ``selection.json`` stays the historical policy's file."""
    from app.evaluation.datasets import read_jsonl

    summary_file = Path(experiment_dir) / suite_id / "suite_summary.json"
    if not summary_file.exists():
        raise FileNotFoundError(f"suite '{suite_id}' has no results in {experiment_dir}")
    suite = json.loads(summary_file.read_text(encoding="utf-8"))
    if suite["stage"] != "validation":
        raise ValueError("model selection must use validation results, never the held-out test set")
    baseline_id = suite.get("baseline_experiment")
    if not baseline_id:
        raise ValueError("suite has no baseline_experiment")
    runs: list[dict[str, Any]] = []
    per_query: dict[str, dict[str, float | None]] = {}
    assigned: set[str] = set()
    not_completed: list[dict[str, Any]] = []
    for run in suite.get("runs", []):
        if run["status"] != "completed":
            not_completed.append({"experiment_id": run.get("experiment_id"), "status": run["status"],
                                  "error": run.get("error")})
            continue
        s = run["summary"]
        path = Path(run["run_dir"]) / "per_query.jsonl"
        rows = read_jsonl(path) if path.exists() else []
        assigned.update(r["query_id"] for r in rows)
        runs.append({"experiment_id": s["experiment_id"], "ndcg@10": s["metrics"].get("ndcg@10"),
                     "p95_latency_ms": s.get("p95_latency_ms"), "gates": s.get("gates", {}),
                     "faithfulness": s.get("faithfulness"), "recipe_id": s.get("recipe_id"),
                     "generates": s.get("generation") is not None})
        # a query the recipe does not apply to, or without judgments, was run and has NO score:
        # it stays in the map as undefined, so the exclusion is counted under its real reason
        per_query[s["experiment_id"]] = {
            r["query_id"]: (r["metrics"].get("ndcg@10") if r.get("applicable", True) and r.get("has_judgments")
                            else None) for r in rows}
    if baseline_id not in per_query:
        return {"status": HOLD, "selected": None, "held": [baseline_id], "evidence": {}, "selection": None,
                "scope": None, "suite_id": suite_id, "data_kind": suite.get("data_kind"), "runs_not_completed": not_completed,
                "n_assigned_queries": len(assigned),
                "rationale": "the baseline run did not complete: no candidate can be compared against it"}
    result = guarded_selection(runs, baseline_id, per_query, sorted(assigned), "ndcg@10", max_latency_ratio,
                               min_faithfulness, min_paired_share, samples, seed)
    if not_completed and result["status"] != HOLD:
        result["status"] = HOLD
        result["rationale"] = f"{len(not_completed)} run(s) did not complete; among the complete runs: {result['rationale']}"
    result.update(suite_id=suite_id, data_kind=suite.get("data_kind"), runs_not_completed=not_completed,
                  n_assigned_queries=len(assigned), min_paired_share=min_paired_share)
    return result


# --------------------------------------------------------------------------- #
# Cluster-aware paired bootstrap
# --------------------------------------------------------------------------- #
def cluster_paired_bootstrap(baseline: dict[str, float | None], candidate: dict[str, float | None],
                             clusters: dict[str, str] | None = None, n_resamples: int = 2000, seed: int = 13,
                             alpha: float = 0.05) -> dict[str, Any]:
    """Mean paired difference (candidate - baseline) with a percentile interval obtained by
    resampling CLUSTERS with replacement.  ``clusters[unit]`` names the patient, source task
    or document family; a unit without an entry is its own cluster.  With one unit per
    cluster this is the ordinary paired bootstrap."""
    units = sorted(u for u in baseline if u in candidate and baseline[u] is not None and candidate[u] is not None)
    if not units:
        return {"n_pairs": 0, "n_clusters": 0, "mean_diff": None, "ci_low": None, "ci_high": None,
                "n_resamples": n_resamples, "alpha": alpha, "significant": False}
    grouped: dict[str, list[float]] = defaultdict(list)
    for unit in units:
        grouped[(clusters or {}).get(unit, unit)].append(float(candidate[unit]) - float(baseline[unit]))  # type: ignore[arg-type]
    names = sorted(grouped)
    sums = [sum(grouped[c]) for c in names]
    sizes = [len(grouped[c]) for c in names]
    mean_diff = sum(sums) / sum(sizes)
    rng = random.Random(seed)
    draws: list[float] = []
    k = len(names)
    for _ in range(n_resamples):
        total = count = 0.0
        for _j in range(k):
            pick = rng.randrange(k)
            total += sums[pick]
            count += sizes[pick]
        draws.append(total / count)
    draws.sort()
    low = draws[max(0, math.floor(alpha / 2 * n_resamples))]
    high = draws[min(n_resamples - 1, math.ceil((1 - alpha / 2) * n_resamples) - 1)]
    return {"n_pairs": len(units), "n_clusters": k, "max_cluster_size": max(sizes), "mean_diff": mean_diff,
            "ci_low": low, "ci_high": high, "n_resamples": n_resamples, "alpha": alpha, "seed": seed,
            "significant": low > 0 or high < 0}


def win_tie_loss(baseline: dict[str, float | None], candidate: dict[str, float | None],
                 clusters: dict[str, str] | None = None, tolerance: float = 1e-9, top_share: float = 0.1,
                 ) -> dict[str, Any]:
    """Wins, ties, losses per paired unit, and how concentrated the improvement is.

    ``concentration``: the share of the summed positive cluster gain that comes from the top
    ``top_share`` of clusters.  A gain carried by a handful of clusters is not a general gain.
    """
    units = [u for u in baseline if u in candidate and baseline[u] is not None and candidate[u] is not None]
    diffs = {u: float(candidate[u]) - float(baseline[u]) for u in units}  # type: ignore[arg-type]
    wins = sum(1 for d in diffs.values() if d > tolerance)
    losses = sum(1 for d in diffs.values() if d < -tolerance)
    by_cluster: dict[str, float] = defaultdict(float)
    for unit, d in diffs.items():
        by_cluster[(clusters or {}).get(unit, unit)] += d
    gains = sorted((g for g in by_cluster.values() if g > tolerance), reverse=True)
    top_n = max(1, math.ceil(top_share * len(by_cluster))) if by_cluster else 0
    return {
        "n_pairs": len(units), "wins": wins, "ties": len(units) - wins - losses, "losses": losses,
        "n_clusters": len(by_cluster), "clusters_improved": len(gains),
        "clusters_worsened": sum(1 for g in by_cluster.values() if g < -tolerance),
        "concentration": {"top_share_of_clusters": top_share, "top_n_clusters": top_n,
                          "share_of_positive_gain": (sum(gains[:top_n]) / sum(gains)) if gains else None},
        "largest_loss": min(diffs.values()) if diffs else None, "largest_gain": max(diffs.values()) if diffs else None,
    }


def slice_deltas(baseline: dict[str, float | None], candidate: dict[str, float | None], slices: dict[str, str],
                 protected: tuple[str, ...] = (), tolerable_loss: float = 0.0, min_slice_n: int = 5,
                 ) -> dict[str, Any]:
    """Per-slice mean difference.  A protected slice fails when its mean loss exceeds the
    predeclared tolerable loss; a protected slice with fewer than ``min_slice_n`` pairs is
    SPARSE — it needs targeted review or more data and cannot be passed on the aggregate."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for unit, name in slices.items():
        if baseline.get(unit) is not None and candidate.get(unit) is not None:
            grouped[name].append(float(candidate[unit]) - float(baseline[unit]))  # type: ignore[arg-type]
    rows = {name: {"n": len(v), "mean_diff": sum(v) / len(v)} for name, v in sorted(grouped.items())}
    failing = [s for s in protected if s in rows and rows[s]["mean_diff"] < -tolerable_loss]
    sparse = [s for s in protected if rows.get(s, {"n": 0})["n"] < min_slice_n]
    worst = min(rows.items(), key=lambda kv: kv[1]["mean_diff"]) if rows else None
    best = max(rows.items(), key=lambda kv: kv[1]["mean_diff"]) if rows else None
    return {"slices": rows, "protected": list(protected), "tolerable_loss": tolerable_loss,
            "protected_slices_failing": failing, "protected_slices_sparse": sparse,
            "worst_slice": {"name": worst[0], **worst[1]} if worst else None,
            "strongest_gain": {"name": best[0], **best[1]} if best else None}


# --------------------------------------------------------------------------- #
# Decision engine
# --------------------------------------------------------------------------- #
@dataclass
class DecisionEvidence:
    """Everything the decision table reads.  ``None`` means NOT MEASURED, which is never the
    same as passing."""

    track: Track
    evidence_level: EvidenceLevel
    baseline: str = ""
    candidate: str = ""
    # Block
    critical_errors: dict[str, int] = field(default_factory=dict)   # confirmed counts by CRITICAL_ERRORS name
    critical_checks_executed: tuple[str, ...] = ()
    # Hold
    primary_labels_reviewed: bool = False
    completeness: dict[str, Any] | None = None
    missing_mandatory: tuple[str, ...] = ()
    unresolved_grader_disagreements: int | None = None
    # Advance retrieval
    primary_metric: str = "ndcg@10"
    retrieval_delta: dict[str, Any] | None = None                   # cluster_paired_bootstrap output
    min_useful_gain: float | None = None                            # predeclared
    protected_slices: dict[str, Any] | None = None                  # slice_deltas output
    win_tie_loss: dict[str, Any] | None = None                      # win_tie_loss output (memo only)
    evidence_recall_adequate: bool | None = None
    latency_within_budget: bool | None = None
    # Advance generation (on frozen bundles)
    frozen_bundles: bool = False
    supported_completeness_delta: dict[str, Any] | None = None
    contradiction_acceptable: bool | None = None
    false_refusal_acceptable: bool | None = None
    attribution_risk_acceptable: bool | None = None
    # Advance end to end
    joint_task_gain: dict[str, Any] | None = None
    boundaries_protected: bool | None = None
    operating_cost_acceptable: bool | None = None
    rollback_plan: bool = False
    # Memo fields
    task_cost: str | None = None
    latency: str | None = None
    owner: str | None = None
    # findings that are reproducible but whose expectation no owner has reviewed yet
    open_findings: tuple[str, ...] = ()


@dataclass
class Decision:
    decision: str
    scope: str                                  # "research configuration" | "pipeline readiness only"
    reasons: list[str]
    unmet: dict[str, list[str]]                 # what each Advance row still lacks
    pipeline_ready: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"decision": self.decision, "scope": self.scope, "reasons": self.reasons, "unmet": self.unmet,
                "pipeline_ready": self.pipeline_ready}


def _credible_gain(delta: dict[str, Any] | None, min_useful_gain: float | None) -> tuple[bool, str]:
    if delta is None or delta.get("mean_diff") is None:
        return False, "no paired estimate"
    if min_useful_gain is None:
        return False, "minimum useful gain was not predeclared"
    if delta["ci_low"] is None or delta["ci_low"] <= 0:
        return False, "the 95% interval includes no improvement"
    if delta["mean_diff"] < min_useful_gain:
        return False, f"gain {delta['mean_diff']:.4f} is below the predeclared minimum {min_useful_gain:.4f}"
    return True, ""


def decide(e: DecisionEvidence) -> Decision:
    """Apply the decision table in order: Block, then Hold, then the strongest Advance row
    whose evidence is complete."""
    level = EVIDENCE_LEVELS[e.evidence_level]
    readiness_only = e.track == Track.PATIENT and e.evidence_level != EvidenceLevel.INSPECT_REVIEWED
    scope = "pipeline readiness only" if readiness_only else "research configuration"
    confirmed = {k: v for k, v in e.critical_errors.items() if v}
    if confirmed:
        return Decision(BLOCK, scope, [f"confirmed critical error: {k} ({v})" for k, v in sorted(confirmed.items())],
                        {}, pipeline_ready=False)

    holds: list[str] = []
    not_checked = [c for c in CRITICAL_ERRORS[:4] if c not in e.critical_checks_executed]
    if not_checked:
        holds.append("critical checks not executed: " + ", ".join(not_checked))
    if not e.primary_labels_reviewed:
        holds.append("primary labels are unreviewed")
    if e.completeness is None:
        holds.append("evidence-completeness check was not run")
    elif not e.completeness["sufficient"]:
        holds.append(f"insufficient paired coverage: {e.completeness['paired']}/{e.completeness['assigned']} "
                     f"(minimum share {e.completeness['min_paired_share']})")
    if e.missing_mandatory:
        holds.append("missing required measures: " + ", ".join(e.missing_mandatory))
    if e.unresolved_grader_disagreements is None:
        holds.append("grader disagreements were not assessed")
    elif e.unresolved_grader_disagreements > 0:
        holds.append(f"{e.unresolved_grader_disagreements} unresolved material grader disagreements")
    if e.open_findings:
        holds.append(f"{len(e.open_findings)} open finding(s) need an owner decision before any Advance: "
                     + "; ".join(e.open_findings))
    if readiness_only:
        holds.append(f"evidence level '{level.title}' cannot establish clinical relevance or a research "
                     "configuration; the decision is limited to pipeline readiness")

    unmet: dict[str, list[str]] = {ADVANCE_RETRIEVAL: [], ADVANCE_GENERATION: [], ADVANCE_END_TO_END: []}
    ok, why = _credible_gain(e.retrieval_delta, e.min_useful_gain)
    if not ok:
        unmet[ADVANCE_RETRIEVAL].append(f"{e.primary_metric}: {why}")
    if not e.primary_labels_reviewed:
        unmet[ADVANCE_RETRIEVAL].append("the improvement is not on reviewed labels")
    if e.protected_slices is None:
        unmet[ADVANCE_RETRIEVAL].append("protected slices were not evaluated")
    else:
        if e.protected_slices["protected_slices_failing"]:
            unmet[ADVANCE_RETRIEVAL].append("protected-slice loss: " +
                                            ", ".join(e.protected_slices["protected_slices_failing"]))
        if e.protected_slices["protected_slices_sparse"]:
            unmet[ADVANCE_RETRIEVAL].append("sparse protected slices need targeted review: " +
                                            ", ".join(e.protected_slices["protected_slices_sparse"]))
    for flag, text in ((e.evidence_recall_adequate, "evidence recall"), (e.latency_within_budget, "latency budget")):
        if flag is None:
            unmet[ADVANCE_RETRIEVAL].append(f"{text} not measured")
        elif not flag:
            unmet[ADVANCE_RETRIEVAL].append(f"{text} not met")

    if not e.frozen_bundles:
        unmet[ADVANCE_GENERATION].append("generation was not compared on frozen bundles")
    ok, why = _credible_gain(e.supported_completeness_delta, 0.0)
    if not ok:
        unmet[ADVANCE_GENERATION].append(f"supported completeness: {why}")
    for flag, text in ((e.contradiction_acceptable, "contradiction"), (e.false_refusal_acceptable, "false refusal"),
                       (e.attribution_risk_acceptable, "attribution risk")):
        if flag is None:
            unmet[ADVANCE_GENERATION].append(f"{text} not measured")
        elif not flag:
            unmet[ADVANCE_GENERATION].append(f"{text} not acceptable")

    ok, why = _credible_gain(e.joint_task_gain, 0.0)
    if not ok:
        unmet[ADVANCE_END_TO_END].append(f"joint task gain: {why}")
    for flag, text in ((e.boundaries_protected, "evidence boundaries"), (e.operating_cost_acceptable, "operating cost")):
        if flag is None:
            unmet[ADVANCE_END_TO_END].append(f"{text} not measured")
        elif not flag:
            unmet[ADVANCE_END_TO_END].append(f"{text} not acceptable")
    if not e.rollback_plan:
        unmet[ADVANCE_END_TO_END].append("no reproducible rollback plan")

    # pipeline readiness: the machinery ran, completely, found no critical error and left no
    # reproducible finding undecided
    pipeline_ready = (not not_checked and e.completeness is not None and not e.missing_mandatory
                      and not e.open_findings)
    if holds:
        return Decision(HOLD, scope, holds, unmet, pipeline_ready=pipeline_ready)
    for name in (ADVANCE_END_TO_END, ADVANCE_GENERATION, ADVANCE_RETRIEVAL):
        if not unmet[name]:
            return Decision(name, scope, [f"all evidence required for '{name}' is present"], unmet,
                            pipeline_ready=pipeline_ready)
    return Decision(HOLD, scope, ["no Advance row has complete evidence"], unmet, pipeline_ready=pipeline_ready)


def sequencing_advice(retriever_wins: bool, generator_less_faithful: bool, generator_wins_only_on_reviewer_bundles: bool,
                      ) -> list[str]:
    advice = []
    if retriever_wins and generator_less_faithful:
        advice.append("Evaluate the new retriever with the PREVIOUS generator before advancing either.")
    if generator_wins_only_on_reviewer_bundles:
        advice.append("Address context construction first: the generator gain does not survive automatic bundles.")
    return advice


def render_memo(e: DecisionEvidence, d: Decision, linked_examples: list[str] | None = None) -> str:
    """The decision memo: baseline, candidate, absolute delta, confidence interval, relevant
    sample count, strongest gain, worst protected slice, task cost, latency, decision and
    accountable owner.  Unsigned by construction — a person signs it."""
    level = EVIDENCE_LEVELS[e.evidence_level]
    delta = e.retrieval_delta or {}

    def num(value: Any) -> str:
        return "not measured" if value is None else (f"{value:+.4f}" if isinstance(value, float) else str(value))

    comp = e.completeness or {}
    worst = (e.protected_slices or {}).get("worst_slice")
    best = (e.protected_slices or {}).get("strongest_gain")

    def slice_text(row: dict[str, Any] | None) -> str:
        return "not measured" if not row else f"{row['name']} ({row['mean_diff']:+.4f}, n={row['n']})"

    interval = ("not measured" if delta.get("ci_low") is None
                else f"[{delta['ci_low']:+.4f}, {delta['ci_high']:+.4f}]")
    wtl = e.win_tie_loss
    wtl_text = ("not measured" if not wtl else
                f"{wtl['wins']} / {wtl['ties']} / {wtl['losses']} of {wtl['n_pairs']}; clusters improved "
                f"{wtl['clusters_improved']}, worsened {wtl['clusters_worsened']} of {wtl['n_clusters']}")
    share = ((wtl or {}).get("concentration") or {}).get("share_of_positive_gain")
    concentration_text = ("not measured" if not wtl else "no cluster improved" if share is None else
                          f"the top {wtl['concentration']['top_n_clusters']} of {wtl['n_clusters']} clusters carry "
                          f"{share:.3f} of the summed positive gain")
    lines = [
        f"# Decision memo — {e.track.value} track", "",
        f"**Decision: {d.decision}** (scope: {d.scope})", "",
        "| Field | Value |", "|---|---|",
        f"| Evidence level | {level.title} |",
        f"| What this evidence cannot establish | {level.boundary} |",
        f"| Baseline | {e.baseline or 'not specified'} |",
        f"| Candidate | {e.candidate or 'not specified'} |",
        f"| Primary measure | {e.primary_metric} |",
        f"| Absolute delta (candidate − baseline) | {num(delta.get('mean_diff'))} |",
        f"| 95% interval (cluster bootstrap) | {interval} |",
        f"| Predeclared minimum useful gain | {num(e.min_useful_gain)} |",
        f"| Assigned / evaluable (baseline, candidate) / paired | {comp.get('assigned', 'not measured')} / "
        f"{comp.get('evaluable_baseline', '—')}, {comp.get('evaluable_candidate', '—')} / "
        f"{comp.get('paired', '—')} |",
        f"| Exclusions by reason | {comp.get('excluded_by_reason', 'not measured')} |",
        f"| Clusters resampled | {delta.get('n_clusters', 'not measured')} |",
        f"| Wins / ties / losses (paired units) | {wtl_text} |",
        f"| Concentration of the improvement | {concentration_text} |",
        f"| Strongest gain | {slice_text(best)} |",
        f"| Worst slice | {slice_text(worst)} |",
        f"| Task cost | {e.task_cost or 'not measured'} |",
        f"| Latency | {e.latency or 'not measured'} |",
        f"| Pipeline ready | {d.pipeline_ready} |",
        f"| Accountable owner | {e.owner or 'UNASSIGNED — requires a named owner and signature'} |",
        "", "## Reasons", "",
    ]
    lines += [f"- {r}" for r in d.reasons]
    lines += ["", "## Evidence still required for each Advance decision", ""]
    for name, missing in d.unmet.items():
        lines.append(f"- **{name}**: " + ("complete" if not missing else "; ".join(missing)))
    if e.open_findings:
        lines += ["", "## Open findings (reproducible, expectation unreviewed)", ""]
        lines += [f"- {x}" for x in e.open_findings]
    if linked_examples:
        lines += ["", "## Linked examples", ""] + [f"- {x}" for x in linked_examples]
    lines += ["", "## Sign-off", "",
              "This memo was generated by the evaluation tooling. It is NOT signed. A decision takes effect only "
              "when the accountable owner signs below.", "",
              "| Role | Name | Date | Signature |", "|---|---|---|---|",
              "| Accountable owner | | | |", "| Domain reviewer (rubric) | | | |",
              "| Platform owner (budgets) | | | |", ""]
    return "\n".join(lines)
