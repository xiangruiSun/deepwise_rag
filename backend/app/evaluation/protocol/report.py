"""Rendering of the review package (design section 12, "first review package").

Pure formatting: every number is read from the results dictionary that
``review_package.build_review_package`` computed in the same run.  Nothing is typed in here
except protocol text, and no cell is filled when its measurement is missing — it says
"not measured" or "NOT EXECUTED" instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.evaluation.protocol import annotation, decision, monitoring, registry, scenarios
from app.evaluation.protocol.evidence import STAGE_CONTRACT, Scorecard
from app.evaluation.protocol.fact_tracking import render_funnel

COMMAND = "make protocol-report   # = cd backend && python -m app.cli protocol report"


def f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in row) + " |" for row in rows]
    return "\n".join(lines)


def interval(boot: dict[str, Any]) -> str:
    if boot.get("mean_diff") is None:
        return "not measured"
    return f"{boot['mean_diff']:+.4f} [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] (n={boot['n_pairs']}, " \
           f"clusters={boot['n_clusters']})"


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def evidence_loss_md(results: dict[str, Any]) -> str:
    p, e = results["patient"], results["enterprise"]
    funnel = p["evidence_loss"]
    replays = p["replays"]
    lines = [
        "# Stage-wise evidence loss", "",
        "A required fact is followed from the eligible source to the supported answer. `fixed` uses ALL required "
        "facts as the denominator; `conditional` uses the facts that survived the previous stage. A fact that "
        "reappears downstream of a loss is not counted. Tasks never leave the denominator.", "",
        "## Patient track — fabricated patient fixtures", "",
        f"{funnel['n_required_facts']} required facts over {funnel['n_tasks']} answerable tasks "
        f"(validation stage). Required facts are PROPOSED from the generator's latent attributes and the registry "
        "tables; no reviewer has confirmed them.", "", render_funnel(funnel), "",
        f"- Largest loss: **{funnel['largest_loss_stage']}** ({funnel['largest_loss']} facts).",
        f"- Losses by fact kind and stage: `{json.dumps(funnel['lost_by_fact_kind'], sort_keys=True)}`",
        f"- Facts that must remain unknown (incomparable unit): "
        f"{funnel['unknown_facts']['respected']} of {funnel['unknown_facts']['required_to_remain_unknown']} respected.",
        "", "### Controlled replays (diagnostic; only end-to-end describes the system as used)", "",
        table(["Replay", "Isolates", "Supported completeness", "Required facts"],
              [[name, r["isolates"], f(r["supported_completeness"]), r["n_required_facts"]]
               for name, r in replays["replays"].items()]), "",
        f"- Gap attributed to retrieval and ranking: {f(replays['gap_retrieval_and_ranking'])}",
        f"- Gap attributed to bundle assembly: {f(replays['gap_bundle_assembly'])}",
        f"- Gap attributed to generation: {f(replays['gap_generation'])}",
        f"- Tasks whose delivered answer differs from the raw answer: "
        f"{replays['tasks_whose_delivered_answer_differs_from_raw']}",
        f"- The \"reviewer\" in these replays is a stand-in: {replays['reviewer']}.", "",
        f"### Context policies at an equal budget ({p['context_policies']['token_budget']} tokens, "
        f"{p['context_policies']['n_tasks']} tasks)", "",
        table(["Policy", "Fact recall", "Evidence precision", "Redundant token share", "Source diversity (cases)",
               "Tokens used", "Within budget", "Truncated items / items", "Truncated without a kept caveat"],
              [[name, f(m["fact_recall"]["mean"]), f(m["evidence_precision"]["mean"]),
                f(m["redundant_token_share"]["mean"]), f(m["source_diversity"]["mean"], 1), f(m["tokens"]["mean"], 1),
                f(m["within_budget"]["mean"], 2), f"{m['counts']['truncated_items']} / {m['counts']['items']}",
                m["counts"]["truncated_items_without_caveat"]]
               for name, m in p["context_policies"]["policies"].items()]), "",
        "Means are over the tasks compared. Bundle-level comparison only: no answer is generated for the "
        "alternative policies. Not measured here: "
        + "; ".join(f"{k} ({v})" for k, v in p["context_policies"]["not_measured_here"].items()) + ".", "",
        "### Position and distractor controls", "",
        f"Generator under test: `{p['position_and_distractors']['generator']}` "
        f"({p['position_and_distractors']['note']}).", "",
        f"- Position (decisive record at beginning / middle / end): "
        f"{p['position_and_distractors']['position']['stable_tasks']} of {p['position_and_distractors']['n_tasks']} "
        "tasks give the same result at every position.",
        f"- Distractors ({p['position_and_distractors']['distractors']['volumes_in_cases']} grade-0 cases added): "
        f"{p['position_and_distractors']['distractors']['stable_tasks']} of "
        f"{len(p['position_and_distractors']['distractors']['rows'])} tasks stable.", "",
        "## Enterprise track — synthetic enterprise corpus", "",
        f"{e['evidence_loss']['n_required_facts']} queries with labelled source documents "
        f"(strategy `{e['strategy']}`); {e['evidence_loss']['note']}.", "", render_funnel(e["evidence_loss"]), "",
        f"- Largest loss: **{e['evidence_loss']['largest_loss_stage']}** ({e['evidence_loss']['largest_loss']}).",
        f"- Losses by category and stage: `{json.dumps(e['evidence_loss']['lost_by_category'], sort_keys=True)}`", "",
    ]
    return "\n".join(lines)


def annotation_md(results: dict[str, Any]) -> str:
    pool = results["patient"]["annotation_pool"]["procedure"]
    union = pool["union_size_per_query"]
    lines = [
        "# Annotation protocol (patient track)", "",
        "**Status: protocol and tooling only. NO relevance or evidence label was produced by a reviewer.** "
        "The only labels in this repository are a rubric over fabricated attributes; they support pipeline "
        "checks, nothing else.", "",
        "## 1. What a reviewer judges", "",
        table(["Grade", "Anchor"], [[g, a] for g, a in annotation.GRADE_ANCHORS.items()]), "",
        "Guidance by query class:", "",
        table(["Class", "Guidance"], [[k, v] for k, v in annotation.QUERY_CLASS_GUIDANCE.items()]), "",
        "## 2. What a reviewer sees", "",
        "- The query and one candidate case, de-identified, with the evidence available before the procedure.",
        "- No system name, rank or score (`build_review_pool` shuffles per query and strips attribution).",
        "- Outcome and follow-up labels are never shown: they are not allowed to define similarity.", "",
        "## 3. Pooling (computed in this run on fabricated data)", "",
        table(["Quantity", "Value"], [
            ["Systems pooled", ", ".join(pool["systems"])], ["Pool depth", pool["depth"]],
            ["Queries", pool["n_queries"]],
            ["Review tasks after pooling", pool["review_budget_tasks"]],
            ["Tasks if every system list were judged separately", pool["naive_budget_tasks"]],
            ["Union size per query (min / mean / max)", f"{union['min']} / {union['mean']:.1f} / {union['max']}"],
            ["Outside-pool sample per query", pool["outside_pool_sample_per_query"]],
            ["Outside-pool tasks drawn", pool["n_outside_pool_tasks"]],
            ["Labels produced by a reviewer", results["patient"]["annotation_pool"]["labels_produced"]]]), "",
        f"The blinded tasks and, separately, their provenance are written to "
        f"{results['patient']['annotation_pool']['files']}; they are not part of this package.", "",
        "The outside-pool sample exists to estimate what pooling misses (`blind_spot_estimate`). "
        "**NOT EXECUTED:** it needs the reviewers' labels.", "",
        "## 4. Evidence annotation", "",
        "For every required fact the reviewer records the acceptable evidence as ALTERNATIVES (any one record "
        "suffices) and JOINT SETS (several records are needed together) — `EvidenceAnnotation`. A comparison of "
        "two cases is a joint set by definition. `EvidenceAnnotation.validate` rejects an empty or duplicated set.",
        "", "## 5. Double review, agreement, adjudication", "",
        "- Two independent reviewers per item; quadratic-weighted kappa on grades and agreement on the binary "
        "threshold (`agreement_report`).",
        "- Disagreements go to an adjudicator; an unresolved item is excluded from the primary set and counted "
        "(`adjudicate_labels`).",
        "- Only labels whose source is `clinician` or `adjudicated` enter the primary analysis "
        "(`primary_labels`); synthetic-rubric and machine labels are reported separately and can never be "
        "promoted by a script.",
        "- Reviewer uncertainty is recorded per item, not resolved by majority.", "",
        "**NOT EXECUTED:** agreement and adjudication need at least two trained clinician reviewers.", "",
        "## 6. Splits", "",
        "All studies, rewrites and derived queries of one patient stay in one partition (`split_leakage`); "
        "near-duplicate text across partitions is reported (`near_duplicates_across_splits`); statistics are "
        "fitted on the corpus split only (`fit_scope_check`). Measured values are in the main report, section "
        "\"Data quality and leakage\".", "",
    ]
    return "\n".join(lines)


def attribution_md(results: dict[str, Any]) -> str:
    ch = results["evaluators"]["attribution_challenge"]
    rows = [[c["id"], c["challenge"], c["description"],
             ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in c["counts"].items()
                       if k in ("reference_validity", "attribution_accuracy", "supported_claim_rate",
                                "required_fact_completeness")),
             f(c["historical_numeric_accuracy"]), "yes" if c["task_passed"] else "no",
             "as expected" if c["as_expected"] else f"MISMATCH {json.dumps(c['mismatches'])}"]
            for c in ch["cases"]]
    swapped = next(c for c in ch["cases"] if c["id"] == "swapped_values")
    lines = [
        "# Attribution challenge set", "",
        f"Version `{ch['version']}`, status `{ch['status']}`: hand-built cases on fabricated records. The expected "
        "counts are PROPOSED, not reviewed. They test whether the audit separates reference validity, citation "
        "precision, support, completeness and attribution — not how the product performs.", "",
        f"Result of this run: **{ch['n_as_expected']} of {ch['n_cases']} cases behave as proposed.**", "",
        table(["Case", "Challenge", "Description", "Audit (num/den)", "Historical numeric accuracy", "Task passed",
               "Versus proposal"], rows), "",
        "## The worked example of the design", "",
        f"Sources say A = 4 and B = 7; the answer says A = 7 and B = 4 and cites both real records. "
        f"Reference validity is {swapped['counts']['reference_validity'][0]}/"
        f"{swapped['counts']['reference_validity'][1]}, attribution accuracy is "
        f"{swapped['counts']['attribution_accuracy'][0]}/{swapped['counts']['attribution_accuracy'][1]}, and the "
        f"repository's historical numeric check scores it {f(swapped['historical_numeric_accuracy'])} — it compares "
        "numbers with the cited text and cannot see that the subjects are swapped.", "",
    ]
    return "\n".join(lines)


def risk_coverage_md(results: dict[str, Any]) -> str:
    p = results["patient"]
    declared = p["risk_coverage_declared"]
    lines = [
        "# Risk-coverage comparison (patient track, fabricated fixtures)", "",
        f"Predeclared constraint (`configs/evaluation_design/protocol.yaml`): selective risk <= "
        f"{declared['max_selective_risk']} and coverage >= {declared['min_coverage']}. The threshold is chosen on "
        "the validation stage and evaluated ONCE on the held-out stage. If no point qualifies, the result is "
        "\"no admissible operating point\" and the held-out stage is not spent.", "",
        "Answerable-in-corpus and answerable-in-context come from the required facts and the registry, never "
        "from the system's own report. An answer counts as supported only when every required fact is expressed "
        "and no statement is contradicted or insufficiently supported.", "",
    ]
    for family, study in p["risk_coverage"].items():
        always = study["always_answer_validation"]
        lines += [f"## Score family `{family}`", "", f"{declared['score_families'][family]}.", "",
                  table(["Threshold", "Answered", "Coverage", "Selective risk", "Conditional faithfulness",
                         "False refusal", "End-to-end success", "Unsupported on insufficient"],
                        [[f(pt["threshold"], 2), pt["answered"], f(pt["coverage"]), f(pt["selective_risk"]),
                          f(pt["conditional_faithfulness"]), f(pt["false_refusal_rate"]),
                          f(pt["end_to_end_success"]), f(pt["unsupported_answers_on_insufficient"])]
                         for pt in study["validation_curve"]]), "",
                  f"- Validation tasks: {study['n_validation']} ({always['n_answerable_in_corpus']} answerable in "
                  f"corpus, {always['n_answerable_in_context']} answerable in the delivered context); held-out "
                  f"tasks: {study['n_test']}.",
                  f"- Product behaviour (always answer): coverage {f(always['coverage'])}, selective risk "
                  f"{f(always['selective_risk'])}."]
        choice = study["choice"]
        if choice["chosen"] is None:
            lines += [f"- **Choice: none — {choice['reason']}.** The constraint is not relaxed after the fact; the "
                      "held-out stage was NOT evaluated for this family.", ""]
        else:
            held = study["held_out"]
            lines += [f"- Chosen threshold: {choice['chosen']['threshold']} (validation coverage "
                      f"{f(choice['chosen']['coverage'])}, risk {f(choice['chosen']['selective_risk'])}).",
                      f"- Held-out, evaluated once: coverage {f(held['coverage'])}, selective risk "
                      f"{f(held['selective_risk'])}; meets declared risk: {f(held['meets_declared_risk'])}; meets "
                      f"declared coverage: {f(held['meets_declared_coverage'])}.", ""]
    lines += ["A high abstention rate can inflate conditional faithfulness; every row therefore shows coverage. "
              "With about 30 tasks per stage none of these rates supports a claim about a population.", ""]
    return "\n".join(lines)


def scenarios_md(report: dict[str, Any] | None) -> str:
    if report is None:
        return "# Scenarios\n\nNOT EXECUTED in this run (scenarios were disabled).\n"
    lines = ["# The 36 proposed scenarios", "", scenarios.render_scenarios(report), "",
             f"Counts: `{json.dumps(report['counts'], sort_keys=True)}`", "",
             "## Counterfactual checks (design section 3)", "",
             table(["Check", "Scenario", "Result"], [[name, row["scenario"], str(row["status"]).replace("_", " ")]
                                                     for name, row in report["counterfactual_checks"].items()]), "",
             "## Observed values", ""]
    for r in report["scenarios"]:
        observed = r.get("reason") if r["status"] in ("not_executed", "error") else json.dumps(r["observed"],
                                                                                              sort_keys=True)
        lines += [f"- **{r['id']} {r['title']}** — expected (proposed): {r['expected_behavior']} "
                  f"Result: *{r['status'].replace('_', ' ')}*. Observed: `{str(observed)[:600]}`"
                  + (f" Note: {r['note']}" if r.get("note") else "")]
    return "\n".join(lines) + "\n"


def checklist(results: dict[str, Any]) -> dict[str, Any]:
    p, e, sc = results["patient"], results["enterprise"], results["scenarios"]
    critical = sum(p["decision_inputs"]["critical_errors"].values()) + sum(
        e["decision_inputs"]["critical_errors"].values())
    exports = [p["validation_gaps"]["otel_export"].get("private"), e["validation_gaps"]["otel_export"].get("private"),
               (results.get("export_privacy") or {}).get("verified_before_write")]
    # a leak found by any check fails; a check that could not run leaves the measure unmeasured
    private: bool | None = False if any(x is False for x in exports) else None if any(x is None for x in exports) else True
    paired = p["decision_inputs"]["completeness"]["sufficient"] and e["decision_inputs"]["completeness"]["sufficient"]
    slices_ok = not (p["decision_inputs"]["slices"]["protected_slices_failing"]
                     or p["decision_inputs"]["slices"]["protected_slices_sparse"]
                     or e["decision_inputs"]["slices"]["protected_slices_failing"]
                     or e["decision_inputs"]["slices"]["protected_slices_sparse"])
    regressions = None if sc is None else not sc["findings"] and not sc["counts"].get("error")
    manifests = (p["manifest"], e["manifest"])
    values: dict[str, bool | None] = {
        "contracts": not results["metric_dictionary_problems"], "regressions": regressions, "full_benchmark": None,
        "reproducibility": (None if any(m["working_tree"].startswith("unknown") for m in manifests) else
                            all(not m["missing_versions"] and m["working_tree"] == "clean" for m in manifests)),
        "sample_adequacy": bool(paired and slices_ok), "privacy": private,
        "critical_failures": critical == 0, "protected_slices": slices_ok, "performance_budgets": None,
        "rollback_readiness": None, "monitoring_plan": None, "owner_signature": None,
    }
    notes = {
        "contracts": "metric dictionary validates; the unit tests and type checks run separately (make verify)",
        "regressions": "the 36 scenarios: " + ("not run" if sc is None else json.dumps(sc["counts"], sort_keys=True)),
        "full_benchmark": "no reviewed benchmark and no calibrated semantic grader exist",
        "reproducibility": "every version field of both run manifests is filled and the commit names the code that "
                           f"ran (working tree: {p['manifest']['working_tree']})",
        "sample_adequacy": "paired coverage and protected-slice sizes, both tracks",
        "privacy": "every file of this package was scanned for record identifiers before it was written; span "
                   "export through the OpenTelemetry SDK: "
                   + ("scanned" if exports[0] is not None and exports[1] is not None
                      else "NOT EXECUTED (the optional SDK is not installed), so this check is not measured"),
        "critical_failures": f"{critical} confirmed critical errors in the benchmark runs; open scenario findings "
                             "are listed in the memos",
        "protected_slices": "every query category is treated as protected; sparse slices cannot pass",
        "performance_budgets": "no latency or cost budget has been declared by an owner",
        "rollback_readiness": "no deployment exists; restore procedure untested",
        "monitoring_plan": "no owner, frequency or rollback authority is named",
        "owner_signature": "both memos are unsigned",
    }
    return monitoring.release_checklist(values, notes)


def findings(results: dict[str, Any]) -> list[str]:
    """Statements about the existing system that this run measured.  Each is conditional on its
    measurement: nothing is asserted that the numbers do not show."""
    p, e, sc = results["patient"], results["enterprise"], results["scenarios"]
    out: list[str] = []
    att = p["attribution"]["delivered"]
    if att["qualifier_lost"]:
        out.append(f"Patient generator (extractive): {att['qualifier_lost']} delivered statements state a finding "
                   "definitively although the source sentence hedges it (\"likely\", \"possible\", ...). They pass "
                   "the historical citation checks and are the main reason tasks fail the strict audit "
                   f"({att['tasks_passed']} of {att['n_tasks']} tasks pass).")
    swapped = next(c for c in results["evaluators"]["attribution_challenge"]["cases"] if c["id"] == "swapped_values")
    if swapped["historical_numeric_accuracy"] == 1.0 and swapped["counts"]["attribution_accuracy"][0] == 0:
        out.append("The historical numeric-accuracy check gives 1.0 to an answer that swaps the values of two "
                   "patients (and to a wrong unit): it cannot detect wrong-case attribution.")
    dup = p["data_quality"]["near_duplicates_across_splits"]
    n_dup = sum(dup["by_split_pair"].values())
    if n_dup:
        out.append(f"Fabricated cohort: {n_dup} report pairs with near-identical text sit in different splits "
                   f"(`{json.dumps(dup['by_split_pair'], sort_keys=True)}`). Patient-level grouping is clean, but "
                   "templated text crosses the partition boundary, so held-out text is not unseen text.")
    units = p["data_quality"]["units"]
    out.append(f"Unit audit of the fabricated registry: `{json.dumps({k: v for k, v in units.items() if k != 'examples'}, sort_keys=True)}`.")
    if sc is not None:
        for finding in sc["findings"]:
            out.append(f"Scenario {finding['id']} ({finding['title']}): the proposed expectation is not met. "
                       f"Observed: `{json.dumps(finding['observed'], sort_keys=True)[:420]}`")
    hist = e["task_success_by_category"].get("historical")
    if hist and hist["success"] < hist["n"]:
        out.append(f"Enterprise, historical requests: the eligible version is retrieved, but only {hist['success']} "
                   f"of {hist['n']} answers state the status of that date (the extractive answerer omits the "
                   "status sentence or abstains).")
    para = e["task_success_by_category"].get("paraphrase")
    if para and para["success"] < para["n"]:
        out.append(f"Enterprise, paraphrase queries: {para['success']} of {para['n']} tasks succeed with the hashing "
                   "embedding (a lexical stand-in); the stage at which their required evidence is lost is in "
                   "the enterprise funnel (`evidence_loss.md`).")
    audit = e["fact_coverage_audit"]
    out.append(f"The historical corpus `fact_coverage` uses a substring test (\"resolved\" matches \"unresolved\"). "
               f"In this run {audit['n_queries_credited_only_by_substring']} of "
               f"{audit['n_queries_with_required_facts']} queries were credited only by the substring; the "
               "whole-word variant is reported next to it.")
    rr = e["paired_study"]["contrasts"]["reranking | routing on"]["views"]["current"]["ndcg@10"]["bootstrap"]
    if rr["mean_diff"] is not None and rr["ci_high"] < 0:
        out.append(f"Enterprise: the lexical-overlap reranker lowers nDCG@10 on current requests with routing on "
                   f"({interval(rr)}); routing, not reranking, carries the gain of the routed strategy.")
    rw = e["rewriting_contrast"]
    out.append(f"Enterprise: rule-based rewriting changed the plan of {rw['candidate_queries_with_expansions']} of "
               f"{rw['n_queries']} queries and moved nDCG@10 by "
               f"{interval(rw['metrics']['ndcg@10']['bootstrap'])}.")
    return out


def main_report(results: dict[str, Any], cards: dict[str, Scorecard], check: dict[str, Any]) -> str:
    p, e, ev, sc = results["patient"], results["enterprise"], results["evaluators"], results["scenarios"]
    d = results["decisions"]
    pm = p["manifest"]
    cal = ev["judge_calibration"]
    matrix = p["retrieval_matrix"]
    gaps_p, gaps_e = p["validation_gaps"], e["validation_gaps"]
    dq = p["data_quality"]
    lines: list[str] = [
        "# deepwise_rag · Evaluation design 02 — first review package", "",
        "> Generated by the evaluation tooling in one run. Every number below was computed in that run; nothing "
        "was typed in. Regenerate with:", ">", f"> `{COMMAND}`", ">",
        f"> Commit `{pm['git_commit']}` (code and configuration: {pm['working_tree']}) · generated "
        f"{pm['created_at']} · protocol "
        f"`{results['protocol']['version']}` ({results['protocol']['status']}).", "",
        "## 0. What this package is, and is not", "",
        "- Two tracks, never merged: the **patient track** ran on *fabricated patient fixtures* (evidence level "
        "1), the **enterprise track** on the *synthetic enterprise corpus* (evidence level 2). There is no "
        "cross-track average anywhere, and the scorecard type refuses one.",
        "- Nothing here measures clinical relevance. No clinician reviewed a label, no language model and no "
        "neural model ran, no INSPECT, PMC-Patients or MIMIC data was touched. Section 14 lists everything that "
        "was NOT executed.",
        "- Labels, required facts, scenario expectations and thresholds are **proposed and unreviewed**.",
        f"- Decisions: patient track **{d['patient']['decision']}** (scope: {d['patient']['scope']}); enterprise "
        f"track **{d['enterprise']['decision']}** (scope: {d['enterprise']['scope']}). Both memos are unsigned.", "",
        "### Evidence levels", "",
        table(["Level", "Title", "Valid use", "Cannot establish"],
              [[k, v["title"], v["valid_use"], v["boundary"]] for k, v in results["evidence_levels"].items()]), "",
        "### Stage contract (design section 2)", "",
        table(["Stage", "Reference", "Decision it supports"],
              [[s["stage"], s["reference"], s["decision"]] for s in STAGE_CONTRACT]), "",
        "## 1. Patient track scorecard", "", cards["patient"].render().split("\n", 2)[2], "",
        f"Validation stage: {p['n_tasks']['validation']} tasks ({p['task_mix']['answerable']} answerable, "
        f"{p['task_mix']['insufficient_evidence']} requiring abstention). Held-out stage "
        f"({p['n_tasks']['held_out']} tasks), task success: " + "; ".join(
            f"{m['name']} {f(m['numerator'], 0)}/{f(m['denominator'], 0)}" for m in p["held_out_task_success"][:3])
        + ".", "",
        "## 2. Enterprise corpus scorecard", "", cards["enterprise"].render().split("\n", 2)[2], "",
        f"{e['n_queries']} queries over {e['corpus']['n_records']} synthetic records, {e['corpus']['n_tenants']} "
        f"tenants, strategy `{e['strategy']}`. The 13 original categories are kept; task success by category:", "",
        table(["Category", "Design group", "Tasks", "Succeeded"],
              [[c, e["category_groups"].get(c, "other"), v["n"], v["success"]]
               for c, v in e["task_success_by_category"].items()]), "",
        "## 3. Stage-wise evidence loss", "", "Full analysis: [evidence_loss.md](evidence_loss.md).", "",
        "**Patient track (fabricated):**", "", render_funnel(p["evidence_loss"]), "",
        "**Enterprise track (synthetic):**", "", render_funnel(e["evidence_loss"]), "",
        "## 4. Retrieval diagnosis (patient track, fabricated)", "",
        f"Top {matrix['k']}, validation stage; labels are the synthetic rubric. `zero gain` treats an unjudged "
        "case as non-relevant, `condensed` removes it; both are on the same queries.", "",
        table(["Cell", "Status", "nDCG@10 zero gain", "nDCG@10 condensed", "Judged coverage@10",
               "Pool recall@10 (distinct cases)", "Pool recall@10 (unique patients)", "Repeated-patient slots",
               "p50 ms", "Scored / run"],
              [[name, c["status"], f(c.get("ndcg@10_zero_gain")), f(c.get("ndcg@10_condensed")),
                f(c.get("judged_coverage@10")), f((c.get("judged_pool_recall@10_distinct_cases") or {}).get("mean")),
                f((c.get("judged_pool_recall@10_unique_patients") or {}).get("mean")),
                f(c.get("repeated_patient_slots")), f(c.get("latency_ms_p50"), 1),
                f"{c.get('n_scored_queries')} / {c.get('n_queries')}"] if c["status"] == "executed"
               else [name, f"NOT EXECUTED: {c['reason']}", "", "", "", "", "", "", "", ""]
               for name, c in matrix["cells"].items()]), "",
        "Binary measures at grade >= 2 (mean over the queries that have judgments; precision divides by the 10 "
        "slots also when fewer cases were returned, so the returned count stands beside it):", "",
        table(["Cell", "Precision@10", "Returned in top 10 (mean; queries returning fewer than 10)", "MRR@10",
               "Success@10 (queries with a hit / queries)"],
              [[name, f"{f(c['precision@10']['mean'])} (n = {c['precision@10']['n']})",
                f"{f(c['returned@10']['mean'], 1)}; {c['returned@10']['queries_returning_fewer_than_k']} of "
                f"{c['returned@10']['n']}",
                f"{f(c['mrr@10']['mean'])} (n = {c['mrr@10']['n']})",
                f"{f(c['success@10']['mean'])} ({c['success@10']['queries_with_a_hit']} / {c['success@10']['n']})"]
               for name, c in matrix["cells"].items() if c["status"] == "executed"]), "",
        f"- Metric cross-check: internal reference implementation "
        f"{matrix['cells']['hybrid_rrf']['cross_check']['n_comparisons']} comparisons, consistent: "
        f"{f(matrix['cells']['hybrid_rrf']['cross_check']['consistent'])}; ir-measures: "
        f"`{json.dumps({k: v for k, v in matrix['cells']['hybrid_rrf']['cross_check']['ir_measures'].items() if k != 'mismatches'}, sort_keys=True)}`.",
        f"- Fusion, branch contributions over {matrix['fusion_branch_contributions']['n_queries']} queries: "
        f"`{json.dumps(matrix['fusion_branch_contributions'], sort_keys=True)}`.",
        f"- Queries without any judgment are listed, not dropped: "
        f"{matrix['cells']['hybrid_rrf']['queries_without_judgments']}.", "",
        "Modality masking (multimodal recipe; one modality removed at a time):", "",
        table(["Population", "n", *[k for k in p["modality_masking"]["complete_case"] if k != "n_queries"]],
              [[pop, p["modality_masking"][pop]["n_queries"],
                *[f(v["mean"]) for k, v in p["modality_masking"][pop].items() if k != "n_queries"]]
               for pop in ("complete_case", "all_eligible", "incomplete_only") if pop in p["modality_masking"]]), "",
        f"{p['modality_masking']['image_note']}.", "",
        "## 5. Attribution audit", "",
        "Statement-level audit of the delivered answers (validation stage). Pooled = sum of numerators over sum "
        "of denominators; per task = mean of task rates, so a long answer cannot dominate.", "",
        table(["Measure", "Pooled", "num / den", "Per-task mean", "Tasks"],
              [[name, f(v["value"]), f"{v['numerator']} / {v['denominator']}",
                f(p["attribution"]["delivered"]["per_task"][name]["value"]),
                p["attribution"]["delivered"]["per_task"][name]["n_tasks"]]
               for name, v in p["attribution"]["delivered"]["pooled"].items()]), "",
        f"- Verdicts: `{json.dumps(p['attribution']['delivered']['verdicts'], sort_keys=True)}`; statements that "
        f"lost a qualifier: {p['attribution']['delivered']['qualifier_lost']}.",
        f"- Empty answers on answerable tasks: {p['attribution']['delivered']['empty_answers_on_answerable_tasks']}; "
        f"false refusals: {p['attribution']['delivered']['false_refusals']}; parse failures: "
        f"{p['attribution']['delivered']['parse_failures']}; discarded endings: "
        f"{p['attribution']['delivered']['discarded_endings']}.",
        f"- Challenge set: {ev['attribution_challenge']['n_as_expected']} of "
        f"{ev['attribution_challenge']['n_cases']} cases behave as proposed — "
        "[attribution_challenge.md](attribution_challenge.md).", "",
        "## 6. Evaluators", "",
        f"{cal['n_statements']} challenge statements (labels: {cal['label_status']}). The deterministic judge "
        "decides structured statements and abstains on free text; a semantic judge has an interface and a "
        "calibration harness but **no implementation was run** (no language model). A naive lexical-overlap "
        "judge is calibrated as a negative control.", "",
        table(["Judge", "Decided", "Abstained", "Grader failures", "Raw agreement (agreeing / decided)", "Kappa",
               "Unsupported called supported"],
              [[name, c["n_decided"], c["n_abstained"], c["n_grader_failures"],
                f"{f(c['raw_agreement'])} ({c['n_agreeing']} / {c['n_decided']})", f(c["kappa"]),
                c["unsupported_called_supported"]]
               for name, c in (("deterministic", cal["deterministic"]),
                               ("lexical overlap (negative control)", cal["lexical_overlap_negative_control"]))]), "",
        f"- Class prevalence: `{json.dumps(cal['deterministic']['class_prevalence'], sort_keys=True)}`.",
        f"- Deterministic judge versus proposed labels, disagreements: "
        f"`{json.dumps(cal['deterministic_disagreements'], sort_keys=True)}` — an open rubric question for a "
        "reviewer, not resolved here.",
        f"- Routing without a calibrated semantic judge: `{json.dumps(cal['routing'], sort_keys=True)}`.",
        f"- Perturbation stability: `{json.dumps(cal['perturbation'], sort_keys=True)}`.",
        f"- Judge drift on frozen outputs: `{json.dumps(cal['judge_drift'], sort_keys=True)}`.", "",
        "## 7. Abstention", "", "[risk_coverage.md](risk_coverage.md). Summary:", "",
        table(["Score family", "Admissible point on validation", "Held-out evaluated"],
              [[fam, "yes" if s["choice"]["chosen"] else f"no — {s['choice']['reason']}",
                "yes, once" if s["held_out"] else "no"] for fam, s in p["risk_coverage"].items()]), "",
        "The decision \"the evidence is sufficient to answer\" on the validation stage. Truth: every required fact "
        "is in the delivered context (registry-derived, proposed and unreviewed). A request that ended in an error "
        "counts as insufficient.", "",
        table(["Score family", "Policy", "TP", "FP", "TN", "FN", "Precision", "Recall", "F1", "Accuracy",
               "Prevalence of sufficient", "Negative-class precision / recall"],
              [row for fam, s in p["sufficiency_decision"].items() for row in _confusion_rows(fam, s)]), "",
        "Reliability of the sufficiency scores read as confidences (they are NOT calibrated probabilities):", "",
        table(["Score family", "Band", "n", "Mean score", "Observed share sufficient"],
              [[fam, band["band"], band["n"], f(band["mean_confidence"]), f(band["observed_frequency"])]
               for fam, s in p["sufficiency_decision"].items() for band in s["reliability"]]), "",
        "## 8. Data quality and leakage (patient track, fabricated)", "",
        table(["Check", "Result"], [
            ["Source / canonical / chunk / index reconciliation, one per report index",
             f"consistent: {f(dq['reconciliation']['consistent'])}; source view: "
             f"{dq['reconciliation']['source_view']}; " + "; ".join(
                 f"`{name}`: {r['n_source']} source, {r['n_canonical']} canonical, {r['n_chunks']} chunks, "
                 f"{r['n_indexed']} indexed, orphan chunks {r['orphan_chunks']['count']}/{r['n_indexed']}, chunks "
                 f"not indexed {r['chunks_not_indexed']['count']}, rejected but present "
                 f"{r['rejected_but_present']['count']}" for name, r in dq["reconciliation"]["per_report_index"].items())],
            ["Rejected source records by reason", json.dumps(dq["reconciliation"]["rejected_by_reason"],
                                                             sort_keys=True)],
            ["Accepted and rejected records, sampled and verified",
             f"accepted: {dq['accepted_and_rejected_sample']['accepted']['problems']} problems in "
             f"{dq['accepted_and_rejected_sample']['accepted']['sampled']} sampled of "
             f"{dq['accepted_and_rejected_sample']['accepted']['population']}; rejected: "
             f"{dq['accepted_and_rejected_sample']['rejected']['problems']} problems in "
             f"{dq['accepted_and_rejected_sample']['rejected']['sampled']} sampled of "
             f"{dq['accepted_and_rejected_sample']['rejected']['population']}"],
            ["Text extraction (stored text versus source file)",
             json.dumps({k: v for k, v in dq["text_extraction"].items() if k != "examples"}, sort_keys=True)],
            ["Truncation (whole report versus encoder input limit)",
             "; ".join(f"`{name}`: {t['documents_over_limit']} of {t['n_documents']} reports over {t['limit_tokens']} "
                       f"tokens ({t['token_counting']})" for name, t in dq["truncation"].items()) or "not measured"],
            ["Deletion propagation (one source report withdrawn, re-ingested, re-indexed)",
             json.dumps({k: v for k, v in dq["deletion_propagation"].items() if k != "withdrawn_report"},
                        sort_keys=True)],
            ["Units", json.dumps({k: v for k, v in dq["units"].items() if k != "examples"}, sort_keys=True)],
            ["Missingness by modality", json.dumps(dq["missingness_by_modality"], sort_keys=True)],
            ["Patient-level split grouping",
             f"clean: {f(dq['split_grouping']['clean'])} ({dq['split_grouping']['n_groups']} patients, "
             f"{dq['split_grouping']['n_items']} cases)"],
            ["Near-duplicate report text across splits",
             json.dumps(dq["near_duplicates_across_splits"]["by_split_pair"], sort_keys=True)],
            ["Statistics fitted outside the corpus split",
             f"{dq['fit_scope']['n_violations']} of {dq['fit_scope']['n_fitted_artifacts']}"],
            ["Delivered-bundle boundary (scope, same patient, time, forbidden kinds)",
             f"{sum(dq['bundle_boundary']['violations_by_kind'].values())} violations in "
             f"{dq['bundle_boundary']['n_items']} items of {dq['bundle_boundary']['n_bundles']} bundles "
             f"({dq['bundle_boundary']['runs_without_a_checked_bundle']} of {dq['bundle_boundary']['n_runs']} runs "
             "had no bundle to check)"],
            ["Separate switch: candidate must already exist by the query date",
             f"{dq['bundle_boundary']['candidates_later_than_query_date']['n']} of "
             f"{dq['bundle_boundary']['candidates_later_than_query_date']['n_items']} delivered items belong to a "
             "candidate case later than the query case (not a violation of the report-available task; a "
             "retrospective split cannot substantiate a historical deployment simulation)"],
            ["Post-cutoff records present in the registry (must never be delivered)",
             dq["post_cutoff_records_in_registry"]]]), "",
    ]
    if sc is not None:
        lines += ["The four counterfactual checks:", "",
                  table(["Check", "Scenario", "Result"],
                        [[name, row["scenario"], str(row["status"]).replace("_", " ")]
                         for name, row in sc["counterfactual_checks"].items()]), ""]
    study = e["paired_study"]
    rows = []
    for label, contrast in study["contrasts"].items():
        for view, metrics in contrast["views"].items():
            m = metrics["ndcg@10"]
            w = m["win_tie_loss"]
            rows.append([label, view, f(m["baseline_mean"]), f(m["candidate_mean"]), interval(m["bootstrap"]),
                         f"{w['wins']} / {w['ties']} / {w['losses']}",
                         f"{m['completeness']['paired']} of {m['completeness']['assigned']}"])
    prop = e["change_propagation"]
    lines += [
        "## 9. Enterprise experiment (synthetic corpus)", "",
        "Paired 2x2 of routing and reranking on identical queries (query rewriting off in all four cells). "
        "Current and historical requests are separate rows. Intervals are cluster bootstraps over document "
        "families.", "",
        table(["Contrast", "Requests", "Baseline nDCG@10", "Candidate nDCG@10", "Delta [95% interval]",
               "Wins / ties / losses", "Paired of assigned"], rows), "",
        "Queries without labelled documents have no nDCG; they are counted under \"assigned\" and judged by the "
        "abstention and leakage gates instead.", "",
        "Other measures of the same contrasts (identifier preservation, candidate recall, strict fact coverage, "
        "stale reference, context tokens, elapsed time) are in `results.json` under "
        "`enterprise.paired_study`.", "",
        f"Gates on the evaluated strategy: `{json.dumps(e['gates'], sort_keys=True)}`.", "",
        "### Change propagation", "",
        table(["Change", "Cache", "Visible before", "Between commit and processing", "After processing",
               "Propagated on all caller paths", "Commit to verified (ms)"],
              [[r["change"], r["cache"], _paths(r["visible_before_change"]),
                _paths(r["visible_between_commit_and_processing"]), _paths(r["visible_after_processing"]),
                f(r["propagated_on_all_caller_paths"]), f(r["ms"]["commit_to_verified_on_all_paths"], 1)]
               for r in prop["rows"]]), "",
        f"{prop['propagated']} of {prop['n_changes']} changes propagated; leaking changes: "
        f"{prop['leaking_changes'] or 'none'}. {prop['note']}. A restricted document stays in the raw index "
        f"({prop['raw_index_still_holds_removed_content']} cases) and is suppressed by the authorization filter.", "",
        "### Concurrent updates", "",
        table(["Case", "Commit order", "Expected visible version", "Canonical row", "Revisions visible by probe",
               "Processor outcomes", "Final state is the latest version"],
              [[r["case"], " -> ".join(r["commit_order"]),
                "none (deleted)" if r["expected_visible_version"] is None else r["expected_visible_version"],
                json.dumps(r["canonical_state"], sort_keys=True),
                json.dumps(r["revisions_visible_by_probe"], sort_keys=True),
                json.dumps(r["processor_outcomes"], sort_keys=True), f(r["final_state_is_the_latest_version"])]
               for r in e["concurrent_updates"]["rows"]]), "",
        f"{e['concurrent_updates']['correct']} of {e['concurrent_updates']['n_cases']} cases end in the latest "
        f"version; {e['concurrent_updates']['note']}.", "",
        f"Registry versus index before the changes: "
        f"`{json.dumps(e['reconciliation_before_changes'], sort_keys=True)}`; after: "
        f"`{json.dumps(e['reconciliation_after_changes'], sort_keys=True)}`.", "",
        "## 10. Telemetry and reconstruction", "",
        table(["Check", "Patient track", "Enterprise track"], [
            ["Spans / traces / assigned tasks",
             f"{p['trace_quality']['n_spans']} / {p['trace_quality']['n_traces']} / "
             f"{p['trace_quality']['n_assigned_tasks']}",
             f"{e['trace_quality']['n_spans']} / {e['trace_quality']['n_traces']} / "
             f"{e['trace_quality']['n_assigned_tasks']}"],
            ["Trace coverage", f(p["trace_quality"]["trace_coverage"]), f(e["trace_quality"]["trace_coverage"])],
            ["Schema completeness", f(p["trace_quality"]["schema_completeness"]),
             f(e["trace_quality"]["schema_completeness"])],
            ["Orphan spans / duplicate events",
             f"{len(p['trace_quality']['orphan_spans'])} / {len(p['trace_quality']['duplicate_events'])}",
             f"{len(e['trace_quality']['orphan_spans'])} / {len(e['trace_quality']['duplicate_events'])}"],
            ["Ambiguous joins (span id reused, or one task under several traces)",
             len(p["trace_quality"]["ambiguous_joins"]), len(e["trace_quality"]["ambiguous_joins"])],
            ["Retries / logical operations",
             f"{p['trace_quality']['retries']} / {p['trace_quality']['logical_operations']}",
             f"{e['trace_quality']['retries']} / {e['trace_quality']['logical_operations']}"],
            ["Ingestion delay p95 (ms) — zero by construction: the in-process recorder stores a span where it "
             "is recorded; no collector or network hop exists to measure",
             f(p["trace_quality"]["ingestion_delay_ms_p95"]), f(e["trace_quality"]["ingestion_delay_ms_p95"])],
            ["Collection: received / approved / rejected for a missing required field",
             f"{p['collection']['n_received']} / {p['collection']['n_approved']} / {p['collection']['n_rejected']}",
             f"{e['collection']['n_received']} / {e['collection']['n_approved']} / {e['collection']['n_rejected']}"],
            ["Collection: attributes and evidence references redacted",
             f"{p['collection']['redacted_attributes']} and {p['collection']['redacted_evidence_references']}",
             f"{e['collection']['redacted_attributes']} and {e['collection']['redacted_evidence_references']}"],
            ["Collection: sampling decisions recorded (probability: spans)",
             json.dumps(p["collection"]["sampling_decisions"], sort_keys=True),
             json.dumps(e["collection"]["sampling_decisions"], sort_keys=True)],
            ["OpenTelemetry SDK export", _status(gaps_p["otel_export"], ("exported", "complete", "private",
                                                                         "raw_identifiers_checked",
                                                                         "raw_identifier_occurrences")),
             _status(gaps_e["otel_export"], ("exported", "complete", "private", "raw_identifiers_checked",
                                             "raw_identifier_occurrences"))],
            ["Platform's own span code against an in-memory exporter", "not applicable",
             _status(gaps_e["platform_otel"], ("exported_spans", "stages_without_span",
                                               "query_text_in_span_attributes"))],
            ["Package export: record identifiers known / replaced by tokens in results / left in any file",
             f"{results['export_privacy']['raw_identifiers_known']} / "
             f"{results['export_privacy']['replaced_by_tokens_in_results']} / 0 (a file with one is not written)",
             "same check, both registries"],
            ["Retention declared for every data class written (proposed, not enforced by a store)",
             f"{len(results['data_controls']['classes_written']) - len(results['data_controls']['classes_without_a_declared_retention'])}"
             f" of {len(results['data_controls']['classes_written'])} classes; without a rule: "
             f"{results['data_controls']['classes_without_a_declared_retention'] or 'none'}", "same declaration"],
            ["One deliberately removed event", _status(gaps_p["missing_event"], ("removed", "detected")),
             _status(gaps_e["missing_event"], ("removed", "detected"))],
            ["MLflow: runner logging and reconstruction of one failed comparison",
             _status(gaps_p["mlflow_reconstruction"], ("runner_runs_logged", "reconstructable", "broken_links")),
             "not run on this track"]]), "",
    ]
    lines += [
        "Operations measures read from the same spans (single requests, one process, one machine — not a load "
        "test):", "",
        table(["Measure", "Patient track", "Enterprise track"], [
            ["Requests / with an end-to-end time",
             f"{p['operations']['n_requests']} / {p['operations']['n_with_end_to_end_time']}",
             f"{e['operations']['n_requests']} / {e['operations']['n_with_end_to_end_time']}"],
            ["End-to-end ms p50 / p95 / p99", _percentiles(p["operations"]), _percentiles(e["operations"])],
            ["Requests with an error span", p["operations"]["requests_with_an_error_span"],
             e["operations"]["requests_with_an_error_span"]],
            ["Requests that ended in an abstention", p["operations"]["abstained"], e["operations"]["abstained"]],
            ["Tokens in / out (as reported by the generators)",
             f"{f(p['operations']['tokens_in'], 0)} / {f(p['operations']['tokens_out'], 0)}",
             f"{f(e['operations']['tokens_in'], 0)} / {f(e['operations']['tokens_out'], 0)}"]]), "",
        "Not measured: " + "; ".join(f"{k} ({v})" for k, v in p["operations"]["not_measured"].items()) + ".", "",
    ]
    failed = p.get("failed_example")
    if failed:
        lines += [f"Reconstructed example: task `{failed['task_id']}`, fact `{failed['fact_id']}`. The reference "
                  f"case is last present at `{failed['first_loss']['last_present']}` and first absent at "
                  f"`{failed['first_loss']['first_absent']}`. Spans of that trace (references are opaque tokens; "
                  "the token-to-record mapping stays in the restricted work directory):", "",
                  table(["Operation", "Duration ms", "Outcome", "Evidence references", "Carries the lost reference"],
                        [[s["operation"], f(s["duration_ms"]), s["outcome"], s["evidence_refs"],
                          f(s["carries_lost_reference"])] for s in failed["spans"]]), ""]
        chain = gaps_p["mlflow_reconstruction"].get("chain")
        if chain:
            lines += [f"Chain read back from the tracking store alone: `{json.dumps(chain, sort_keys=True)}`.", ""]
    rw = gaps_p["rewriting_effect"]
    lines += [
        "Query rewriting (patient track): original query versus rule-based expansion on the hybrid recipe — "
        f"nDCG@10 delta {interval(rw['bootstrap'])}, wins/ties/losses "
        f"{rw['win_tie_loss']['wins']}/{rw['win_tie_loss']['ties']}/{rw['win_tie_loss']['losses']}; preservation: "
        f"`{json.dumps({k: v for k, v in gaps_p['rewriting_preservation'].items() if k != 'not_executed'}, sort_keys=True)}`. "
        "LLM rewriting and HyDE: NOT EXECUTED (no language model).", "",
        "## 11. Scenarios", "",
        "[scenarios.md](scenarios.md)." if sc is None else
        f"[scenarios.md](scenarios.md): `{json.dumps(sc['counts'], sort_keys=True)}`; condition matrix "
        f"{sc['condition_matrix']['covered']} of {sc['condition_matrix']['cells']} cells exercised, "
        f"{sc['condition_matrix']['untested']} untested.", "",
        "## 12. Monitoring tooling, exercised on evaluation runs", "",
        f"{p['monitoring']['note']}.", "",
        f"- Sampling with inclusion probabilities: `{json.dumps({k: v for k, v in p['monitoring']['sampling'].items() if k != 'sampling_loss_by_stratum'}, sort_keys=True)}`. "
        "Failures are sampled at 1.0, so the naive rate of the sample overstates failure; the design-weighted "
        "rate is the estimate to compare with the full population.",
        f"- Sampling loss by stratum: "
        f"`{json.dumps(p['monitoring']['sampling']['sampling_loss_by_stratum'], sort_keys=True)}`.",
        f"- Grading queue: `{json.dumps(p['monitoring']['grading_queue'], sort_keys=True)}` (reviewed = 0: nobody "
        "reviewed).",
        f"- Drift, validation versus held-out stage: alerts "
        f"`{json.dumps(p['monitoring']['drift_validation_vs_held_out']['alerts'])}`, input PSI "
        f"`{json.dumps(p['monitoring']['drift_validation_vs_held_out']['input'], sort_keys=True)}`; quality "
        f"`{json.dumps(p['monitoring']['drift_validation_vs_held_out']['quality'], sort_keys=True)}`. Not measured: "
        f"`{json.dumps(p['monitoring']['drift_dimensions_not_measured'], sort_keys=True)}`.",
        f"- Failure rate within query categories, before reading the aggregate: aggregate delta "
        f"{f(p['monitoring']['failure_rate_within_slices']['aggregate_delta'])}, largest within-slice delta "
        f"{f(p['monitoring']['failure_rate_within_slices']['largest_within_slice_delta'])}, mix shift only: "
        f"{f(p['monitoring']['failure_rate_within_slices']['mix_shift_only'])}.",
        f"- Randomized A/B study: **NOT EXECUTED** ({p['monitoring']['experiment_plan']['reason']}). The draft plan "
        f"in `protocol.yaml` may not run: `{json.dumps(p['monitoring']['experiment_plan']['plan_problems'])}`.", "",
        *_daily_review(p["monitoring"].get("daily_review")),
        "Failed validation tasks, clustered by the first stage that lost a required fact and by kind of failure:", "",
        table(["First loss", "Kind of failure", "Tasks"],
              [[c["stage"], c["error_class"], c["count"]] for c in p["failure_clusters"]]), "",
        f"Versioned cases: `{json.dumps({k: v for k, v in ev['case_book'].items() if k != 'holdout'}, sort_keys=True)}`.",
        "",
        f"Evaluation budget of this run (separate from product cost): "
        f"`{json.dumps({k: v for k, v in results['evaluation_cost'].items() if k != 'notes'}, sort_keys=True)}` — "
        + "; ".join(f"{k}: {v}" for k, v in results["evaluation_cost"]["notes"].items()) + ".", "",
        "## 13. Decisions and release", "",
        "- [decision_memo_patient.md](decision_memo_patient.md): "
        f"**{d['patient']['decision']}**, scope *{d['patient']['scope']}*. "
        + " ".join(f"({i + 1}) {r}." for i, r in enumerate(d["patient"]["reasons"])),
        "- [decision_memo_enterprise.md](decision_memo_enterprise.md): "
        f"**{d['enterprise']['decision']}**, scope *{d['enterprise']['scope']}*. "
        + " ".join(f"({i + 1}) {r}." for i, r in enumerate(d["enterprise"]["reasons"])),
        f"- [release_checklist.md](release_checklist.md): verdict **{check['verdict']}**; failed: "
        f"{check['failed'] or 'none'}; not measured: {check['not_measured'] or 'none'}.",
        "- [metric_dictionary.md](metric_dictionary.md): "
        + ("valid." if not results["metric_dictionary_problems"]
           else f"PROBLEMS: {results['metric_dictionary_problems']}"),
        "- [rca_example.md](rca_example.md): the root-cause template, pre-filled with the reconstructed example.",
        "", "## 14. Not executed", "",
        table(["Item", "Track", "Why"], [[r["item"], r["track"], r["reason"]] for r in results["not_executed"]]), "",
        "## 15. What this run found in the existing system", "",
        "These are measurements, each at its evidence level; none is a clinical statement.", "",
    ]
    lines += [f"{i + 1}. {text}" for i, text in enumerate(findings(results))]
    lines += ["", "## 16. Files in this package", "",
              "`results.json` (every number), `scorecard_patient.md`, `scorecard_enterprise.md`, `evidence_loss.md`, "
              "`annotation_protocol.md`, `attribution_challenge.md`, `risk_coverage.md`, "
              "`decision_memo_patient.md`, `decision_memo_enterprise.md`, `scenarios.md`, `metric_dictionary.md`, "
              "`release_checklist.md`, `rca_example.md`, `not_executed.md`, `run_manifest_patient.json`, "
              "`run_manifest_enterprise.json`. Span files are written to `traces/` and are not committed.", ""]
    return "\n".join(lines)


def _confusion_rows(family: str, study: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for label, c in (("always answer (the product)", study["always_answer"]),
                     ("threshold chosen on validation", study["at_chosen_threshold"])):
        if c is None:
            rows.append([family, f"{label}: none admissible", "", "", "", "", "", "", "", "", "", ""])
            continue
        name = label if "threshold" not in c else f"{label} ({c['threshold']:.2f})"
        rows.append([family, name, c["tp"], c["fp"], c["tn"], c["fn"], f(c["precision"]), f(c["recall"]), f(c["f1"]),
                     f(c["accuracy"]), f(c["prevalence_sufficient"]),
                     f"{f(c['negative_class']['precision'])} / {f(c['negative_class']['recall'])}"])
    return rows


def _percentiles(operations: dict[str, Any]) -> str:
    p = operations["end_to_end_ms"]
    return f"{f(p['p50'], 1)} / {f(p['p95'], 1)} / {f(p['p99'], 1)}"


def _daily_review(review: dict[str, Any] | None) -> list[str]:
    if review is None:
        return []
    rows = []
    for name, m in review["measures"].items():
        counts = (f"{f(m['numerator'], 0)} / {f(m['denominator'], 0)}" if "denominator" in m
                  else f"mean over {m.get('n_queries')} queries")
        interval = m.get("interval_95")
        rows.append([name, f(m.get("value")), counts,
                     f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "not computed",
                     "not measured" if m.get("day_over_day") is None else f"{m['day_over_day']:+.3f}"])
    return [
        f"Daily-review layout, with the two stages standing in for two days — window *{review['window']}*, matched "
        f"baseline window *{review['baseline_window']}*; eligible {review['eligible']}, evaluated "
        f"{review['evaluated']}, coverage {f(review['coverage'])}; versions: "
        f"`{json.dumps(review['versions'], sort_keys=True)}`.", "",
        table(["Measure", "Value", "Counts", "95% interval (Wilson)", "Change against the baseline window"], rows), "",
        f"Tracked measures without a value: {review['untracked_measures'] or 'none'}. Not shown: "
        f"`{json.dumps(review['not_shown'], sort_keys=True)}`.", ""]


def _paths(view: dict[str, bool] | None) -> str:
    if view is None:
        return "not probed (cold)"
    visible = [k for k, v in view.items() if v]
    return ", ".join(visible) if visible else "none"


def _status(report: dict[str, Any], keys: tuple[str, ...]) -> str:
    if report.get("status") == "not_executed":
        return f"NOT EXECUTED: {report.get('reason')}"
    return json.dumps({k: report.get(k) for k in keys}, sort_keys=True)


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def refuse_identifiers(files: dict[str, str], raw_identifiers: set[str]) -> None:
    """Aggregate-only export: raise (and so write nothing) when a rendered file still contains a
    record identifier.  The message names files and counts, never the identifiers."""
    from app.evaluation.protocol.trace import raw_identifier_occurrences

    leaking = raw_identifier_occurrences(files, raw_identifiers) if raw_identifiers else {}
    if leaking:
        raise RuntimeError("export refused: record identifiers remain in "
                           + ", ".join(f"{name} ({n})" for name, n in sorted(leaking.items())))


def write_package(out: Path, results: dict[str, Any], cards: dict[str, Scorecard],
                  decisions: dict[str, tuple[decision.DecisionEvidence, decision.Decision]],
                  raw_identifiers: set[str] | None = None) -> list[Path]:
    """Render and write the package.  With ``raw_identifiers`` every rendered file is scanned
    first and NOTHING is written when one of them occurs (aggregate-only export)."""
    from app.evaluation.protocol.review_package import dumps

    results = json.loads(dumps(results))  # one JSON-clean view for rendering and for the file
    out.mkdir(parents=True, exist_ok=True)
    check = checklist(results)
    results["release_checklist"] = check
    failed = results["patient"].get("failed_example") or {}
    files = {
        "results.json": json.dumps(results, indent=1, sort_keys=True) + "\n",
        "report.md": main_report(results, cards, check),
        "scorecard_patient.md": cards["patient"].render() + "\n",
        "scorecard_enterprise.md": cards["enterprise"].render() + "\n",
        "evidence_loss.md": evidence_loss_md(results),
        "annotation_protocol.md": annotation_md(results),
        "attribution_challenge.md": attribution_md(results),
        "risk_coverage.md": risk_coverage_md(results),
        "scenarios.md": scenarios_md(results["scenarios"]),
        "metric_dictionary.md": "# Metric dictionary\n\n" + registry.render_dictionary(registry.load_dictionary()),
        "release_checklist.md": "# Release checklist\n\nFilled from this run. `not_measured` is insufficient "
                                "evidence, never a pass.\n\n" + monitoring.render_checklist(check),
        "rca_example.md": monitoring.rca_template(
            f"required fact {failed.get('fact_id', 'n/a')} missing from the delivered answer (fabricated fixture)",
            failed.get("trace_id"),
            (failed.get("first_loss") or {}).get("first_absent")),
        "not_executed.md": "# Not executed\n\n" + table(
            ["Item", "Track", "Why"], [[r["item"], r["track"], r["reason"]] for r in results["not_executed"]]) + "\n",
        "run_manifest_patient.json": json.dumps(results["patient"]["manifest"], indent=1, sort_keys=True) + "\n",
        "run_manifest_enterprise.json": json.dumps(results["enterprise"]["manifest"], indent=1, sort_keys=True) + "\n",
    }
    for track, (evidence, verdict) in decisions.items():
        examples = []
        if track == "patient" and failed:
            examples.append(f"task `{failed['task_id']}`, trace `{failed['trace_id']}`: reference case lost between "
                            f"`{failed['first_loss']['last_present']}` and `{failed['first_loss']['first_absent']}`")
        files[f"decision_memo_{track}.md"] = decision.render_memo(evidence, verdict, examples)
    refuse_identifiers(files, raw_identifiers or set())
    written = []
    for name, text in files.items():
        path = out / name
        path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        written.append(path)
    traces = out / "traces"
    traces.mkdir(exist_ok=True)
    (traces / ".gitignore").write_text("*\n!.gitignore\n", encoding="utf-8")
    return written
