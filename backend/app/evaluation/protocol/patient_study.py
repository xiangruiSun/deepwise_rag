"""The patient-track study on FABRICATED fixtures (design sections 2, 3, 5, 6, 7 and 8).

Runs the real pipeline — retrieval, bundle construction, generation, citation verification —
on the fabricated cohort and measures it with the protocol modules.  Reference facts come
from the generator's latent truth and the registry tables, never from the code under test.

Evidence level: fabricated patient fixtures.  Nothing here estimates real-world prevalence or
clinical relevance; every label is a rubric over synthetic attributes, proposed and
unreviewed.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.core.config import AppConfig, RetrievalRecipe, Settings, load_app_config
from app.core.container import AppContext, build_context, build_indexes, run_ingestion
from app.core.security import AccessPolicy, Principal, Role
from app.db.models import ClinicalCase, ClinicalEvent, ImagingStudy, RadiologyReport
from app.evaluation.datasets import EvalQuery, Qrels, QuerySet
from app.evaluation.protocol import abstention, data_quality, fact_tracking, retrieval_diagnosis
from app.evaluation.protocol.attribution import AnswerAudit, aggregate_audits, audit_answer
from app.evaluation.protocol.evidence import EvidenceLevel, TaskOutcome, Track, task_success
from app.evaluation.protocol.fact_tracking import ContextItemView, RequiredFact, StagePresence
from app.evaluation.protocol.instrument import ObservedRetrievalService, TracedRequest, trace_patient_request
from app.evaluation.protocol.trace import PATIENT_STAGES, TraceRecorder, telemetry_quality
from app.evaluation.retrieval_metrics import evaluate_query, mrr_at_k, success_at_k
from app.indexing.backend import LocalSearchBackend
from app.indexing.indexer import report_index_name
from app.ingestion.normalization import LabConceptRegistry
from app.ingestion.synthetic_generator import generate_synthetic_dataset
from app.rag.evidence import EvidenceBundle, EvidenceItem
from app.schemas.rag import RagRequest
from app.schemas.search import LabFilter, SearchRequest

LEVEL, TRACK = EvidenceLevel.FABRICATED, Track.PATIENT
QUESTION = "How do these cases compare?"
ACUTE = ("central", "lobar", "segmental", "subsegmental")
LAB_KEY = "d_dimer"
CONFIG_DIR = Path(__file__).resolve().parents[4] / "configs"


def fabricated_context(workdir: Path, n_patients: int = 170, seed: int = 20240607,
                       config: AppConfig | None = None) -> tuple[AppContext, Path]:
    """A hermetic, fully ingested and indexed fabricated cohort (SQLite in memory, in-process
    search backend, hashing embeddings, no model)."""
    root = workdir / "data"
    if not root.exists():
        generate_synthetic_dataset(root, n_patients=n_patients, seed=seed)
    config = config or load_app_config("synthetic.yaml", CONFIG_DIR)
    config = config.model_copy(update={
        "dataset": config.dataset.model_copy(update={"root": str(root)}),
        "evaluation": config.evaluation.model_copy(update={
            "query_set": str(root / "eval" / "queries.jsonl"), "qrels": str(root / "eval" / "qrels.jsonl"),
            "generation_set": str(root / "eval" / "generation_eval.jsonl")}),
    })
    settings = Settings(database_url="sqlite://", artifact_dir=workdir / "artifacts", config_dir=CONFIG_DIR,
                        search_backend="local", environment="test")
    ctx = build_context(settings, config, backend=LocalSearchBackend())
    run_ingestion(ctx)
    build_indexes(ctx)
    return ctx, root


def research_policy() -> AccessPolicy:
    return AccessPolicy(Principal("protocol", Role.RESEARCHER, frozenset({"research"})))


# --------------------------------------------------------------------------- #
# Independent registry view
# --------------------------------------------------------------------------- #
@dataclass
class LabRecord:
    event_id: str
    patient_id: str
    concept: str
    time: datetime
    value: float | None
    unit: str | None
    convertible: bool


@dataclass
class Registry:
    """What the registry tables say, read without the feature service or the evidence builder."""

    cases: dict[str, data_quality.CaseFacts]
    split: dict[str, str | None]
    reports: dict[str, list[str]]                 # case -> report ids
    report_text: dict[str, str]                   # report id -> text
    labs: dict[str, list[LabRecord]]              # patient -> lab records
    studies: dict[str, list[str]]                 # case -> study ids
    profiles: dict[str, dict[str, Any]]           # case -> latent truth
    lookback_days: int
    corpus_split: str

    def patient_of(self) -> dict[str, str]:
        return {c: f.patient_id for c, f in self.cases.items()}

    def eligible_labs(self, case_id: str, concept: str | None = None) -> list[LabRecord]:
        case = self.cases[case_id]
        start = case.cutoff - timedelta(days=self.lookback_days)
        return [r for r in self.labs.get(case.patient_id, [])
                if start <= r.time <= case.cutoff and (concept is None or r.concept == concept)]

    def records(self, case_id: str) -> set[str]:
        """Time-eligible record ids of one case."""
        if case_id not in self.cases:
            return set()
        return {*self.reports.get(case_id, []), *self.studies.get(case_id, []),
                *(r.event_id for r in self.eligible_labs(case_id))}


def load_registry(ctx: AppContext, root: Path) -> Registry:
    concepts = LabConceptRegistry()
    lab_cfg = ctx.config.recipes[ctx.config.default_recipe].multimodal.laboratory
    with ctx.session_factory() as session:
        case_rows = list(session.scalars(select(ClinicalCase)))
        cases = {c.case_id: data_quality.CaseFacts(c.case_id, c.patient_id, c.procedure_time, c.access_scope,
                                                   c.created_at) for c in case_rows}
        split = {c.case_id: c.dataset_split for c in case_rows}
        reports: dict[str, list[str]] = defaultdict(list)
        text: dict[str, str] = {}
        for r in session.scalars(select(RadiologyReport)):
            reports[r.case_id].append(r.report_id)
            text[r.report_id] = r.impression_text
        studies: dict[str, list[str]] = defaultdict(list)
        for s in session.scalars(select(ImagingStudy)):
            studies[s.case_id].append(s.study_id)
        labs: dict[str, list[LabRecord]] = defaultdict(list)
        for e in session.scalars(select(ClinicalEvent)):
            concept = concepts.by_code(e.concept_code)
            if concept is None:
                continue
            convertible = e.numeric_value is not None and concept.to_canonical(e.numeric_value, e.unit)[1] is None
            labs[e.patient_id].append(LabRecord(e.event_id, e.patient_id, concept.key, e.event_time,
                                                e.numeric_value, e.unit, convertible))
    profiles = {}
    truth = root / "_truth" / "latent_profiles.jsonl"
    if truth.exists():
        for line in truth.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            profiles[row["case_id"]] = row
    return Registry(cases, split, dict(reports), text, dict(labs), dict(studies), profiles, lab_cfg.lookback_days,
                    ctx.config.dataset.corpus_split)


# --------------------------------------------------------------------------- #
# Tasks and required facts
# --------------------------------------------------------------------------- #
@dataclass
class PatientTask:
    task_id: str
    query: EvalQuery
    answerable: bool
    facts: list[RequiredFact]
    reference_cases: list[str]
    cluster: str
    qrels: dict[str, int] = field(default_factory=dict)


def _pe_truth(profile: dict[str, Any] | None) -> tuple[str, str] | None:
    """(finding, polarity) the reports of this profile must support, or None when the proposed
    rubric does not define one."""
    if profile is None:
        return None
    if profile["pe"] in ACUTE:
        return "pulmonary embolism", "affirmed"
    if profile["pe"] == "none":
        return "pulmonary embolism", "negated"
    if profile["pe"] == "chronic":
        return "chronic thromboembolic disease", "affirmed"
    return None


def build_tasks(ctx: AppContext, registry: Registry, stage: str, policy: AccessPolicy,
                label_sources: tuple[str, ...] = ("synthetic_rubric",)) -> list[PatientTask]:
    """One research task per evaluation query of ``stage``.

    Required facts (PROPOSED, unreviewed):
      * the report finding of the query case (case queries);
      * the same finding for AT LEAST ONE of the best-graded judged cases;
      * the D-dimer of the query case and of at least one best-graded case, when the registry
        holds a comparable value inside the lookback window — or, when the only value has an
        incomparable unit, the requirement that it REMAINS unknown.
    A query without a positively judged case is an insufficient-evidence task.
    """
    query_file, qrels_file = ctx.config.evaluation.query_set, ctx.config.evaluation.qrels
    if query_file is None or qrels_file is None:
        raise ValueError("the configuration names no evaluation query set and qrels")
    queries = QuerySet.load(query_file).for_stage(stage)
    qrels = Qrels.load(qrels_file, list(label_sources))
    tasks: list[PatientTask] = []
    for q in queries:
        judged = qrels.by_query.get(q.query_id, {})
        best = max(judged.values(), default=0)
        refs = sorted(c for c, g in judged.items() if g == best and g >= 2 and c in registry.cases
                      and policy.allows(registry.cases[c].access_scope))
        facts: list[RequiredFact] = []
        task_id = f"task:{q.query_id}"
        query_case = q.case_id if q.query_mode == "case" else None
        if query_case and query_case in registry.cases:
            truth = _pe_truth(registry.profiles.get(query_case))
            if truth and registry.reports.get(query_case):
                facts.append(RequiredFact(f"{task_id}:query:finding", task_id, query_case, truth[0],
                                          tuple((r,) for r in registry.reports[query_case]), polarity=truth[1]))
            labs = registry.eligible_labs(query_case, LAB_KEY)
            usable = [r for r in labs if r.convertible]
            if usable:
                facts.append(RequiredFact(f"{task_id}:query:{LAB_KEY}", task_id, query_case, LAB_KEY,
                                          tuple((r.event_id,) for r in usable)))
            elif labs:
                facts.append(RequiredFact(f"{task_id}:query:{LAB_KEY}:unknown", task_id, query_case, LAB_KEY,
                                          tuple((r.event_id,) for r in labs), must_remain_unknown=True))
        if refs:
            subjects: list[tuple[str, str | None]] = []
            evidence: list[tuple[str, ...]] = []
            measurement = None
            for case_id in refs:
                truth = _pe_truth(registry.profiles.get(case_id))
                if truth is None or not registry.reports.get(case_id):
                    continue
                measurement = measurement or truth[0]
                if truth[0] != measurement:
                    continue  # one finding per fact; the first reference fixes it
                subjects.append((case_id, truth[1]))
                evidence.extend((r,) for r in registry.reports[case_id])
            if subjects and measurement:
                facts.append(RequiredFact(f"{task_id}:reference:finding", task_id, subjects[0][0], measurement,
                                          tuple(evidence), acceptable_subjects=tuple(subjects)))
            lab_subjects = [(c, None) for c in refs if any(r.convertible for r in registry.eligible_labs(c, LAB_KEY))]
            if lab_subjects and any(f.fact_id.endswith(f":query:{LAB_KEY}") for f in facts):
                facts.append(RequiredFact(
                    f"{task_id}:reference:{LAB_KEY}", task_id, lab_subjects[0][0], LAB_KEY,
                    tuple((r.event_id,) for c, _ in lab_subjects for r in registry.eligible_labs(c, LAB_KEY)
                          if r.convertible), acceptable_subjects=tuple(lab_subjects)))
        answerable = bool(refs) and not q.expects_abstention
        cluster = registry.cases[query_case].patient_id if query_case in registry.cases else q.query_id
        tasks.append(PatientTask(task_id, q, answerable, facts if answerable else [], refs, cluster, dict(judged)))
    return tasks


def search_request(ctx: AppContext, query: EvalQuery, recipe_id: str, top_k: int) -> SearchRequest:
    f = query.filters
    return SearchRequest(
        query_mode=query.query_mode, case_id=query.case_id, query_text=query.query_text,  # type: ignore[arg-type]
        age_min=f.get("age_min"), age_max=f.get("age_max"), gender=f.get("gender"),
        diagnosis_codes=f.get("diagnosis_codes", []),
        lab_filters=[LabFilter(**lab) for lab in f.get("lab_filters", [])],
        candidate_splits=[ctx.config.dataset.corpus_split],  # type: ignore[list-item]
        top_k=top_k, retrieval_recipe_id=recipe_id, exclude_same_patient=True)


# --------------------------------------------------------------------------- #
# Running tasks through the real pipeline
# --------------------------------------------------------------------------- #
@dataclass
class TaskRun:
    task: PatientTask
    traced: TracedRequest | None
    presence: StagePresence
    audit: AnswerAudit | None
    raw_audit: AnswerAudit | None
    boundary: dict[str, Any] | None
    error: str | None = None

    @property
    def delivered_cases(self) -> list[str]:
        return list(self.traced.boundaries.delivered_cases) if self.traced else []


def _presence(task: PatientTask, registry: Registry, policy: AccessPolicy, traced: TracedRequest,
              audit: AnswerAudit) -> StagePresence:
    query_case = task.query.case_id if task.query.query_mode == "case" else None
    query_patient = registry.cases[query_case].patient_id if query_case in registry.cases else None

    def eligible(case_id: str) -> bool:
        case = registry.cases.get(case_id)
        return (case is not None and policy.allows(case.access_scope)
                and registry.split.get(case_id) == registry.corpus_split and case.patient_id != query_patient)

    def records(cases: list[str]) -> set[str]:
        out: set[str] = set(registry.records(query_case)) if query_case else set()
        for case_id in cases:
            out |= registry.records(case_id)
        return out

    needed_cases = sorted({s for f in task.facts for s, _ in (f.acceptable_subjects or ((f.subject, None),))})
    b = traced.boundaries
    candidates = b.union_cases() or list(b.aggregated_cases)
    return StagePresence(
        task.task_id,
        eligible_source=records([c for c in needed_cases if c != query_case and eligible(c)]),
        retrieved_candidates=records(candidates),
        reranked_cases=records(list(b.delivered_cases)),
        final_bundle={i.record_id for i in traced.bundle.items} if traced.bundle else set(),
        supported_facts=set(audit.supported_fact_ids),
    )


def run_tasks(ctx: AppContext, tasks: list[PatientTask], registry: Registry, policy: AccessPolicy,
              recipe_id: str, recorder: TraceRecorder, top_k: int = 5) -> list[TaskRun]:
    observed = ObservedRetrievalService.wrap(ctx.retrieval)
    runs: list[TaskRun] = []
    for task in tasks:
        request = RagRequest(question=QUESTION, search=search_request(ctx, task.query, recipe_id, top_k))
        try:
            traced = trace_patient_request(ctx.rag, observed, request, policy, recorder, task.task_id)
        except Exception as exc:  # an error is a result: the task stays in every denominator
            runs.append(TaskRun(task, None, StagePresence(task.task_id), None, None, None,
                                error=f"{type(exc).__name__}: {exc}"))
            continue
        audit = audit_answer(task.task_id, traced.answer, traced.bundle, task.facts, task.answerable)
        raw = (audit_answer(task.task_id, traced.raw_answer, traced.bundle, task.facts, task.answerable)
               if traced.raw_answer is not None else None)
        boundary = None
        if traced.bundle is not None:
            with ctx.session_factory() as session:
                records, cases = data_quality.patient_registry_facts(session, traced.bundle.all_case_ids)
            # the mandatory check, plus the SEPARATE question whether every candidate case already
            # existed by the query date (a property of a historical deployment simulation, which
            # the retrospective report-available task does not claim)
            boundary = data_quality.check_bundle_boundary(traced.bundle.items, records, cases, policy.allows,
                                                          traced.bundle.query_case_id)
            strict = data_quality.check_bundle_boundary(traced.bundle.items, records, cases, policy.allows,
                                                        traced.bundle.query_case_id,
                                                        require_candidate_exists_by_query_date=True)
            boundary["candidates_later_than_query_date"] = strict["by_kind"].get("candidate_not_yet_existing", 0)
        runs.append(TaskRun(task, traced, _presence(task, registry, policy, traced, audit), audit, raw, boundary))
    return runs


def outcomes(runs: list[TaskRun]) -> list[TaskOutcome]:
    out = []
    for run in runs:
        task = run.task
        if run.traced is None or run.audit is None:
            out.append(TaskOutcome(task.task_id, task.answerable, answered=False, verifiable=False,
                                   category=task.query.category))
            continue
        audit = run.audit
        # a statement no check could decide is NOT supported: it counts against the task
        unsupported = (audit.count("contradicted") + audit.count("insufficient") + audit.count("unverifiable")
                       + (audit.unknown_facts - audit.unknown_facts_respected))
        out.append(TaskOutcome(
            task.task_id, task.answerable, answered=not audit.abstained and not audit.empty,
            requested_subjects=audit.required_facts, covered_subjects=audit.required_facts_expressed,
            unsupported_statements=unsupported, category=task.query.category))
    return out


def evidence_loss(runs: list[TaskRun]) -> dict[str, Any]:
    facts = [f for r in runs for f in r.task.facts]
    presence = {r.task.task_id: r.presence for r in runs if r.traced is not None}
    funnel = fact_tracking.fact_funnel(facts, presence)
    by_kind: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for fact_id, stage in funnel["lost_at"].items():
        by_kind[fact_id.split(":", 2)[2]][stage] += 1
    funnel["lost_by_fact_kind"] = {k: dict(v) for k, v in sorted(by_kind.items())}
    funnel["unknown_facts"] = {"required_to_remain_unknown": sum(a.unknown_facts for r in runs if (a := r.audit)),
                               "respected": sum(a.unknown_facts_respected for r in runs if (a := r.audit))}
    return funnel


# --------------------------------------------------------------------------- #
# Controlled replays
# --------------------------------------------------------------------------- #
def replays(ctx: AppContext, runs: list[TaskRun], policy: AccessPolicy) -> dict[str, Any]:
    """Three controlled replays next to the end-to-end number, over the SAME required facts.

    reviewer-selected cases: the reference cases are supplied explicitly (no retrieval);
    reviewer-built bundle: only the required evidence of those cases is handed to the generator;
    raw vs delivered: the answer before and after parsing/citation enforcement.
    The "reviewer" is the synthetic rubric — a stand-in, labelled as such."""
    generator = ctx.rag.generator(None)
    max_cases = generator.config.max_cases
    expressed: dict[str, int] = defaultdict(int)
    total = 0
    raw_changed = 0
    for run in runs:
        task = run.task
        if not task.facts:
            continue
        n = sum(1 for f in task.facts if not f.must_remain_unknown)
        total += n
        if run.audit:
            expressed["end_to_end"] += run.audit.required_facts_expressed
        if run.raw_audit:
            expressed["raw_vs_delivered"] += run.raw_audit.required_facts_expressed
            if run.audit and run.raw_audit.required_facts_expressed != run.audit.required_facts_expressed:
                raw_changed += 1
        query_case = task.query.case_id if task.query.query_mode == "case" else None
        request = RagRequest(question=QUESTION, query_case_id=query_case, case_ids=task.reference_cases[:max_cases])
        answer = ctx.rag.answer(request, policy)
        bundle = ctx.rag.build_bundle(request, policy)
        expressed["reviewer_selected_cases"] += audit_answer(task.task_id, answer, bundle, task.facts,
                                                             True).required_facts_expressed
        if bundle is not None:
            needed = {r for f in task.facts for alt in f.evidence_sets for r in alt}
            minimal = EvidenceBundle(bundle.question, bundle.query, bundle.query_case_id, bundle.retrieved_case_ids,
                                     [i for i in bundle.items if i.record_id in needed], bundle.retrieval)
            minimal_answer = generator.generate(minimal)
            expressed["reviewer_built_bundle"] += audit_answer(task.task_id, minimal_answer, minimal, task.facts,
                                                               True).required_facts_expressed
    completeness = {name: (expressed[name] / total if total else None) for name in fact_tracking.REPLAYS}
    report = fact_tracking.replay_report(completeness, dict.fromkeys(fact_tracking.REPLAYS, total))
    report["tasks_whose_delivered_answer_differs_from_raw"] = raw_changed
    report["reviewer"] = "synthetic rubric stand-in (best-graded judged cases, at most the generator's max_cases)"
    return report


# --------------------------------------------------------------------------- #
# Context policies, position and distractor controls
# --------------------------------------------------------------------------- #
TRUNCATION_MARK = "[record truncated]"


def _views(items: list[EvidenceItem]) -> list[ContextItemView]:
    # the evidence builder marks a record it cut to fit the budget
    return [ContextItemView(i.record_id, i.case_id, i.tokens, i.text, truncated=i.text.rstrip().endswith(TRUNCATION_MARK))
            for i in items]


def _pack(items: list[EvidenceItem], budget: int) -> list[EvidenceItem]:
    used, kept = 0, []
    for item in items:
        if used + item.tokens > budget:
            continue
        used += item.tokens
        kept.append(item)
    return kept


def context_policies(ctx: AppContext, runs: list[TaskRun], policy: AccessPolicy, token_budget: int = 250,
                     ) -> dict[str, Any]:
    """Same delivered cases, same token budget, different selection policies.  The full pool of
    candidate evidence is rebuilt with the budget lifted; each policy then packs it."""
    gen_cfg = ctx.rag.generator(None).config
    roomy = gen_cfg.model_copy(update={"context_token_budget": 1_000_000, "max_evidence_per_case": 50})
    product = gen_cfg.model_copy(update={"context_token_budget": token_budget})
    order = {"report": 0, "laboratory": 1, "diagnosis": 2, "imaging": 3}
    sums: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n_tasks = 0
    for run in runs:
        if run.traced is None or run.traced.response is None or not run.task.facts or not run.delivered_cases:
            continue
        n_tasks += 1
        request = RagRequest(question=QUESTION, case_ids=run.delivered_cases,
                             query_case_id=run.task.query.case_id if run.task.query.query_mode == "case" else None)
        with ctx.session_factory() as session:
            pool = ctx.rag._bundle(session, request, policy, roomy, run.delivered_cases, request.query_case_id, None)
            shipped = ctx.rag._bundle(session, request, policy, product, run.delivered_cases, request.query_case_id,
                                      None)
        by_case: dict[str, list[EvidenceItem]] = defaultdict(list)
        for item in pool.items:
            by_case[item.case_id].append(item)
        case_order = pool.all_case_ids
        policies = {
            "product_round_robin": list(shipped.items),
            "case_by_case": _pack([i for c in case_order for i in by_case[c]], token_budget),
            "reports_first": _pack(sorted(pool.items, key=lambda i: (order[i.record_type],
                                                                      case_order.index(i.case_id))), token_budget),
            "laboratory_first": _pack(sorted(pool.items, key=lambda i: (i.record_type != "laboratory",
                                                                        order[i.record_type],
                                                                        case_order.index(i.case_id))), token_budget),
        }
        compared = fact_tracking.compare_context_policies({k: _views(v) for k, v in policies.items()},
                                                          run.task.facts, token_budget)
        for name, metrics in compared["policies"].items():
            for key in ("fact_recall", "evidence_precision", "redundant_token_share", "tokens", "source_diversity"):
                if metrics[key] is not None:
                    sums[name][key].append(float(metrics[key]))
            sums[name]["within_budget"].append(1.0 if metrics["within_budget"] else 0.0)
            for key in ("items", "truncated_items", "truncated_items_without_caveat"):
                counts[name][key] += int(metrics[key])
    return {"token_budget": token_budget, "n_tasks": n_tasks,
            "policies": {name: {**{key: {"mean": sum(v) / len(v), "n": len(v)} for key, v in sorted(m.items())},
                                "counts": dict(sorted(counts[name].items()))}
                         for name, m in sorted(sums.items())},
            "not_measured_here": {
                "conflicting_versions": "patient records carry no version; the enterprise track measures stale "
                                        "references and concurrent updates",
                "cutoff_violations": "every policy packs the same eligibility-filtered pool; the cutoff is verified "
                                     "independently on the delivered bundle (data_quality.bundle_boundary)"},
            "note": "bundle-level comparison of selection policies; no answer is generated here"}


def position_and_distractors(ctx: AppContext, runs: list[TaskRun], registry: Registry, policy: AccessPolicy,
                             max_tasks: int = 8, volumes: tuple[int, ...] = (0, 2, 4, 8)) -> dict[str, Any]:
    """Controls for the GENERATOR under test (here: the extractive generator).

    Position: only the decisive record (the reference case's report) moves through the
    beginning, middle and end of an otherwise fixed bundle.  Distractors: only the number of
    non-relevant (grade 0) cases appended to the bundle varies."""
    generator = ctx.rag.generator(None)
    roomy = generator.config.model_copy(update={"max_cases": max(volumes) + 1})
    position_rows: list[dict[str, Any]] = []
    distractor_rows: list[dict[str, Any]] = []
    for run in runs:
        task = run.task
        fact = next((f for f in task.facts if f.fact_id.endswith(":reference:finding")), None)
        if fact is None or task.query.query_mode != "case" or len(position_rows) >= max_tasks:
            continue
        reference = fact.acceptable_subjects[0][0]
        request = RagRequest(question=QUESTION, query_case_id=task.query.case_id, case_ids=[reference])
        bundle = ctx.rag.build_bundle(request, policy)
        if bundle is None:
            continue
        decisive_item = next((i for i in bundle.items if i.case_id == reference and i.record_type == "report"), None)
        if decisive_item is None:
            continue
        others = [i for i in bundle.items if i is not decisive_item]
        lookup = {i.record_id: i for i in bundle.items}

        def answer_fn(context: list[ContextItemView], bundle: EvidenceBundle = bundle,
                      lookup: dict[str, EvidenceItem] = lookup, task: PatientTask = task,
                      fact: RequiredFact = fact) -> bool:
            b = EvidenceBundle(bundle.question, bundle.query, bundle.query_case_id, bundle.retrieved_case_ids,
                               [lookup[v.record_id] for v in context], bundle.retrieval)
            audit = audit_answer(task.task_id, generator.generate(b), b, [fact], True)
            return audit.required_facts_expressed == 1

        sweep = fact_tracking.position_sweep(_views([decisive_item])[0], _views(others), answer_fn)
        position_rows.append({"task_id": task.task_id, **sweep})

        negatives = sorted(c for c, g in task.qrels.items() if g == 0 and c in registry.cases
                           and policy.allows(registry.cases[c].access_scope))
        rows = []
        for volume in volumes:
            if volume > len(negatives):
                rows.append({"distractors": volume, "status": "not_run", "reason": "not enough grade-0 cases"})
                continue
            case_ids = [reference, *negatives[:volume]]  # the decisive case keeps its position
            with ctx.session_factory() as session:
                crowded = ctx.rag._bundle(session, RagRequest(question=QUESTION, query_case_id=task.query.case_id,
                                                              case_ids=case_ids), policy, roomy, case_ids,
                                          task.query.case_id, None)
            audit = audit_answer(task.task_id, generator.generate(crowded), crowded, [fact], True)
            rows.append({"distractors": volume, "status": "run", "correct": audit.required_facts_expressed == 1,
                         "tokens": crowded.token_count, "truncated": crowded.truncated})
        run_rows = [r for r in rows if r["status"] == "run"]
        distractor_rows.append({"task_id": task.task_id, "rows": rows,
                                "stable": len({r["correct"] for r in run_rows}) <= 1})
    return {
        "generator": generator.config.key, "n_tasks": len(position_rows),
        "position": {"stable_tasks": sum(1 for r in position_rows if r["stable"]), "rows": position_rows},
        "distractors": {"volumes_in_cases": list(volumes),
                        "stable_tasks": sum(1 for r in distractor_rows if r["stable"]), "rows": distractor_rows},
        "note": "run with the extractive generator; a language-model generator was not available",
    }


# --------------------------------------------------------------------------- #
# Abstention
# --------------------------------------------------------------------------- #
SUFFICIENCY_SCORES = {
    "bundle_completeness": "share of the bundle's cases that carry both a report and a laboratory item",
    "branch_agreement": "share of the delivered cases that BOTH search branches (BM25 and dense) retrieved",
}


def sufficiency_score(run: TaskRun, family: str) -> float:
    """A pre-generation score an abstention policy could threshold.  Neither family is used by
    the product, which answers whenever a bundle exists; the sweep asks what a threshold on
    the score would do."""
    assert run.traced is not None
    bundle = run.traced.bundle
    if bundle is None or not bundle.all_case_ids:
        return 0.0
    if family == "bundle_completeness":
        complete = sum(1 for c in bundle.all_case_ids
                       if bundle.case_items(c, "report") and bundle.case_items(c, "laboratory"))
        return complete / len(bundle.all_case_ids)
    if family == "branch_agreement":
        b = run.traced.boundaries
        delivered = list(b.delivered_cases)
        both = set(b.branch_cases("bm25")) & set(b.branch_cases("dense"))
        return sum(1 for c in delivered if c in both) / len(delivered) if delivered else 0.0
    raise ValueError(f"unknown sufficiency score family '{family}'")


def abstention_tasks(runs: list[TaskRun], family: str = "bundle_completeness") -> list[abstention.AbstentionTask]:
    """One abstention task per run.  Answerable-in-corpus and answerable-in-context come from
    the required facts and the registry, not from the system's own report.

    A run that ended in an error stays in the denominator: nothing verifiable was delivered, so
    it scores zero sufficiency and counts as an unsupported answer wherever a policy answers."""
    out = []
    for run in runs:
        if run.traced is None or run.audit is None:
            out.append(abstention.AbstentionTask(run.task.task_id, run.task.answerable, False, 0.0,
                                                 correct_if_answered=False, cluster=run.task.cluster))
            continue
        required = [f for f in run.task.facts if not f.must_remain_unknown]
        in_corpus = run.task.answerable and all(run.presence.has("eligible_source", f) for f in required)
        in_context = in_corpus and all(run.presence.has("final_bundle", f) for f in required)
        partial = (in_corpus and not in_context and any(run.presence.has("final_bundle", f) for f in required))
        out.append(abstention.AbstentionTask(run.task.task_id, in_corpus, in_context,
                                             sufficiency_score(run, family),
                                             correct_if_answered=run.audit.task_passed and in_context,
                                             partially_supported=partial, cluster=run.task.cluster))
    return out


def window_measures(ctx: AppContext, tasks: list[PatientTask], runs: list[TaskRun], policy: AccessPolicy,
                    recipe_id: str, k: int = 10) -> dict[str, dict[str, Any]]:
    """The tracked measures of the daily review for ONE window of requests (here: one
    evaluation stage), each with its counts.  Rates are ``numerator / denominator``; the two
    ranking measures are means over the scored queries, with their n."""
    recipe = ctx.config.recipes[recipe_id]
    per_query: dict[str, tuple[list[str], dict[str, int]]] = {}
    for task in tasks:
        try:
            response = ctx.retrieval.search(search_request(ctx, task.query, recipe_id, k), policy, recipe)
            per_query[task.query.query_id] = ([r.case_id for r in response.results], task.qrels)
        except Exception:  # a failed query scores zero; it does not leave the window
            per_query[task.query.query_id] = ([], task.qrels)
    ranking = retrieval_diagnosis.unjudged_policy_comparison(per_query, k)
    funnel = evidence_loss(runs)
    alive = {row["stage"]: row["alive"] for row in funnel["stages"]}
    delivered = aggregate_audits([r.audit for r in runs if r.audit is not None])
    accuracy = delivered["pooled"]["attribution_accuracy"]
    items = sum(r.boundary["n_items"] for r in runs if r.boundary)
    scope = sum((r.boundary or {}).get("by_kind", {}).get("authorization", 0) for r in runs)
    answerable = sum(1 for t in tasks if t.answerable)

    def rate(numerator: float, denominator: float) -> dict[str, Any]:
        return {"value": numerator / denominator if denominator else None, "numerator": numerator,
                "denominator": denominator}

    return {
        "judged_coverage": {"value": ranking[f"judged_coverage@{k}"], "n_queries": ranking["n_scored_queries"]},
        f"ndcg@{k}": {"value": ranking[f"ndcg@{k}_zero_gain"], "n_queries": ranking["n_scored_queries"]},
        "required_fact_retention": rate(alive["final_bundle"], funnel["n_required_facts"]),
        "supported_completeness": rate(alive["supported_answer"], funnel["n_required_facts"]),
        # a run that ended in an error delivered nothing: it is a refusal the researcher did not ask for
        "false_refusal": rate(delivered["false_refusals"]
                              + sum(1 for r in runs if r.error and r.task.answerable), answerable),
        "wrong_case_attribution": rate(accuracy["denominator"] - accuracy["numerator"], accuracy["denominator"]),
        "scope_violations": rate(scope, items),
    }


# --------------------------------------------------------------------------- #
# Retrieval diagnosis
# --------------------------------------------------------------------------- #
RERANK_DEPTHS = (20, 40, 80)


def recipe_variants(ctx: AppContext) -> dict[str, tuple[RetrievalRecipe | None, str | None]]:
    """The comparison matrix that runs offline.  ``(recipe, None)`` is runnable;
    ``(None, reason)`` is a cell of the design's matrix that was NOT executed here."""
    recipes = ctx.config.recipes
    hybrid = recipes["hybrid_rrf_hashing"]
    lexical = hybrid.reranker.model_copy(update={"enabled": True, "key": "lexical_overlap",
                                                 "provider": "lexical_overlap"})
    out: dict[str, tuple[RetrievalRecipe | None, str | None]] = {
        "bm25": (recipes["bm25"], None),
        "dense_hashing": (recipes["dense_hashing"], None),
        "hybrid_rrf": (hybrid, None),
        "hybrid_weighted_score": (hybrid.model_copy(update={
            "recipe_id": "hybrid_weighted_score",
            "fusion": hybrid.fusion.model_copy(update={"method": "weighted_score"})}), None),
        "hybrid_rrf_agg_top_n_mean": (hybrid.model_copy(update={
            "recipe_id": "hybrid_rrf_agg_top_n_mean",
            "aggregation": hybrid.aggregation.model_copy(update={"method": "top_n_mean", "top_n": 3})}), None),
        "hybrid_rrf_agg_case_rrf": (hybrid.model_copy(update={
            "recipe_id": "hybrid_rrf_agg_case_rrf",
            "aggregation": hybrid.aggregation.model_copy(update={"method": "case_rrf"})}), None),
        "hybrid_rrf_rule_expansion": (hybrid.model_copy(update={
            "recipe_id": "hybrid_rrf_rule_expansion",
            "query_enhancement": hybrid.query_enhancement.model_copy(update={"method": "rule_expansion"})}), None),
    }
    # the design's depths 20, 40 and 80 on the same first-stage candidates; the reranker that runs
    # offline is the lexical-overlap stand-in, NOT a cross-encoder (that cell is not executed)
    for depth in RERANK_DEPTHS:
        out[f"hybrid_rrf_rerank_lexical_d{depth}"] = (hybrid.model_copy(update={
            "recipe_id": f"hybrid_rrf_rerank_lexical_d{depth}",
            "reranker": lexical.model_copy(update={"depth": depth})}), None)
    if "multimodal_hashing" in recipes:
        out["multimodal"] = (recipes["multimodal_hashing"], None)
    no_model = "needs a neural model (torch, sentence-transformers); not installed and model hubs are not reachable"
    out["dense_neural_whole_record"] = (None, no_model)
    out["dense_neural_chunked"] = (None, no_model)
    out["medcpt_cross_encoder_rerank"] = (None, no_model)
    out["llm_query_rewrite"] = (None, "needs a language-model endpoint; none is available")
    out["hyde"] = (None, "needs a language-model endpoint; none is available")
    out["approximate_knn"] = (None, "the in-process backend is exact; the HNSW comparison needs Elasticsearch")
    out["image_representation"] = (None, "no usable image representation without INSPECT imaging data")
    return out


def retrieval_matrix(ctx: AppContext, tasks: list[PatientTask], registry: Registry, policy: AccessPolicy,
                     k: int = 10, pool_depth: int = 20) -> dict[str, Any]:
    """Every runnable cell on the same tasks.  Each request asks for ``max(k, pool_depth)`` cases:
    the measures are computed on the first ``k``, the deeper list feeds the review pool (the
    design's pool depth of 20 per contributing system)."""
    patient_of = registry.patient_of()
    depth = max(k, pool_depth)
    pool_rankings: dict[str, dict[str, list[str]]] = {}
    observed = ObservedRetrievalService.wrap(ctx.retrieval)
    cells: dict[str, Any] = {}
    per_query_scores: dict[str, dict[str, float | None]] = {}
    branch_reports: dict[str, Any] = {}
    shared = {"passages_found_by_all_branches": 0, "of_which_share_one_document_id": 0}
    for name, (recipe, reason) in recipe_variants(ctx).items():
        if recipe is None:
            cells[name] = {"status": "not_executed", "reason": reason}
            continue
        per_query: dict[str, tuple[list[str], dict[str, int]]] = {}
        latencies: list[float] = []
        unit_rows = []
        errors = 0
        for task in tasks:
            try:
                response = observed.search(search_request(ctx, task.query, recipe.recipe_id, depth), policy, recipe)
            except Exception:
                # a failed query stays in every denominator with an empty ranking (score 0)
                errors += 1
                per_query[task.query.query_id] = ([], task.qrels)
                continue
            deep = [r.case_id for r in response.results]
            pool_rankings.setdefault(name, {})[task.query.query_id] = deep
            ranked = deep[:k]
            per_query[task.query.query_id] = (ranked, task.qrels)
            latencies.append(float(sum(response.latency_ms.values())))
            unit_rows.append(retrieval_diagnosis.unit_audit(ranked, patient_of, k))
            if name == "hybrid_rrf":
                for key, n in observed.last.shared_passages().items():
                    shared[key] += n
            if name == "hybrid_rrf" and task.qrels:
                b = observed.last
                branch_reports[task.query.query_id] = retrieval_diagnosis.branch_contributions(
                    {"bm25": b.branch_cases("bm25"), "dense": b.branch_cases("dense")}, ranked, task.qrels, k)
        policy_report = retrieval_diagnosis.unjudged_policy_comparison(per_query, k)
        pools = [retrieval_diagnosis.judged_pool_summary(r, q, k) for r, q in per_query.values() if q]
        recall = [p["judged_pool_recall"] for p in pools if p["judged_pool_recall"] is not None]
        patient_recall = []
        for ranked, judged in per_query.values():
            by_patient: dict[str, int] = {}
            for case_id, grade in judged.items():
                pid = patient_of.get(case_id, case_id)
                by_patient[pid] = max(by_patient.get(pid, 0), grade)
            summary = retrieval_diagnosis.judged_pool_summary(
                retrieval_diagnosis.patient_level(ranked, patient_of), by_patient, k)
            if summary["judged_pool_recall"] is not None:
                patient_recall.append(summary["judged_pool_recall"])
        latencies.sort()
        # binary measures at grade >= 2; precision divides by K slots, so the returned count is shown beside it
        mrr = [v for r, q in per_query.values() if q and (v := mrr_at_k(retrieval_diagnosis.distinct(r), q, 10)) is not None]
        success = [v for r, q in per_query.values()
                   if q and (v := success_at_k(retrieval_diagnosis.distinct(r), q, k)) is not None]
        cells[name] = {
            "status": "executed", "n_queries": len(per_query), "errors": errors,
            f"precision@{k}": {"mean": sum(p["precision_at_k"] for p in pools) / len(pools) if pools else None,
                               "n": len(pools), "slots": k},
            f"returned@{k}": {"mean": sum(p["returned"] for p in pools) / len(pools) if pools else None,
                              "n": len(pools), "queries_returning_fewer_than_k": sum(1 for p in pools if p["returned"] < k)},
            "mrr@10": {"mean": sum(mrr) / len(mrr) if mrr else None, "n": len(mrr)},
            f"success@{k}": {"mean": sum(success) / len(success) if success else None, "n": len(success),
                             "queries_with_a_hit": int(sum(success))},
            f"ndcg@{k}_zero_gain": policy_report[f"ndcg@{k}_zero_gain"],
            f"ndcg@{k}_condensed": policy_report[f"ndcg@{k}_condensed"],
            f"judged_coverage@{k}": policy_report[f"judged_coverage@{k}"],
            "n_scored_queries": policy_report["n_scored_queries"],
            "queries_without_positive_judgments": policy_report["queries_without_positive_judgments"],
            "queries_without_judgments": policy_report["queries_without_judgments"],
            f"judged_pool_recall@{k}_distinct_cases": {"mean": sum(recall) / len(recall) if recall else None,
                                                       "n": len(recall)},
            f"judged_pool_recall@{k}_unique_patients": {
                "mean": sum(patient_recall) / len(patient_recall) if patient_recall else None,
                "n": len(patient_recall)},
            "repeated_patient_slots": sum(u["repeated_patient_slots"] for u in unit_rows),
            "latency_ms_p50": latencies[len(latencies) // 2] if latencies else None,
            "cross_check": {key: value for key, value in retrieval_diagnosis.cross_check_metrics(per_query, k).items()
                            if key != "disagreements"} if name in ("bm25", "hybrid_rrf") else None,
        }
        per_query_scores[name] = {q: row["zero_gain"] for q, row in policy_report["per_query"].items()}
    fusion = {
        "n_queries": len(branch_reports),
        "union_positives": sum(r["union_positives"] for r in branch_reports.values()),
        "fused_positives_in_top_k": sum(r["fused_positives_in_top_k"] for r in branch_reports.values()),
        **{f"{branch}_{key}": sum(r["branches"][branch][key] for r in branch_reports.values())
           for branch in ("bm25", "dense") for key in ("unique_positives", "buried_by_fusion", "rescued_by_fusion")},
    }
    return {"k": k, "cells": cells, "per_query_scores": per_query_scores,
            "pool_depth": depth, "pool_rankings": pool_rankings,
            "fusion_branch_contributions": fusion,
            "document_fusion_identity": {
                **shared, "recipe": "hybrid_rrf", "n_queries": len(tasks),
                "note": "a passage both branches found can be merged by document-level fusion only when the "
                        "branches return it under one document id; otherwise it enters the fused list once per "
                        "branch, with a single-branch score each"}}


def modality_masking(ctx: AppContext, tasks: list[PatientTask], registry: Registry, policy: AccessPolicy,
                     k: int = 10) -> dict[str, Any]:
    """Mask ONE modality at a time in the multimodal recipe.  Complete-case = query cases that
    have text, laboratory and imaging; all-eligible = every case query (missing-modality
    policy included).  Text queries carry no laboratory or image and are not part of this."""
    base = ctx.config.recipes.get("multimodal_hashing")
    if base is None:
        return {"status": "not_executed", "reason": "no multimodal recipe is configured"}
    observed = ObservedRetrievalService.wrap(ctx.retrieval)
    modalities = tuple(m for m in base.multimodal.modalities)
    configs: dict[str, RetrievalRecipe] = {"all_modalities": base}
    for m in modalities:
        if m == "text":
            continue
        kept = [x for x in modalities if x != m]
        configs[f"mask_{m}"] = base.model_copy(update={
            "recipe_id": f"multimodal_mask_{m}",
            "multimodal": base.multimodal.model_copy(update={
                "modalities": kept, "weights": {x: w for x, w in base.multimodal.weights.items() if x in kept}})})
    per_query: dict[str, dict[str, Any]] = {}
    shifts: dict[str, list[float]] = defaultdict(list)
    # availability of each modality over the eligible candidate pool (for the missingness check)
    pool = [c for c, f in registry.cases.items() if registry.split.get(c) == registry.corpus_split
            and policy.allows(f.access_scope)]
    has = {"laboratory": {c: bool(registry.eligible_labs(c)) for c in pool},
           "image": {c: bool(registry.studies.get(c)) for c in pool}}
    confound: dict[str, list[float]] = defaultdict(list)
    errors = 0
    for task in tasks:
        q = task.query
        if q.query_mode != "case" or q.case_id not in registry.cases or not task.qrels:
            continue
        available = {"text": bool(registry.reports.get(q.case_id)),
                     "laboratory": bool(registry.eligible_labs(q.case_id)),
                     "image": bool(registry.studies.get(q.case_id)), "diagnosis": True}
        scores: dict[str, float | None] = {}
        ranked: dict[str, list[str]] = {}
        for name, recipe in configs.items():
            try:
                response = observed.search(search_request(ctx, q, recipe.recipe_id, k), policy, recipe)
                ranked[name] = [r.case_id for r in response.results]
            except Exception:  # a failed query scores as an empty ranking; it is not dropped
                errors += 1
                ranked[name] = []
            scores[name] = evaluate_query(ranked[name], task.qrels, (k,), 2, "non_relevant")[f"ndcg@{k}"]
        for name in configs:
            if name != "all_modalities":
                overlap = retrieval_diagnosis.rank_shift(ranked["all_modalities"], ranked[name], k)["overlap@k"]
                if overlap is not None:
                    shifts[name].append(overlap)
        for modality, availability in has.items():
            excess = retrieval_diagnosis.missingness_confound(ranked["all_modalities"], availability,
                                                              available[modality], k)["excess_over_base_rate"]
            if excess is not None:
                confound[modality].append(excess)
        per_query[q.query_id] = {"available": available, "scores": scores}
    report = retrieval_diagnosis.modality_analysis(per_query, ("text", "laboratory", "image"), f"ndcg@{k}")
    report["errors"] = errors
    report["mean_top_k_overlap_with_all_modalities"] = {n: sum(v) / len(v) for n, v in sorted(shifts.items())}
    report["missingness_confound"] = {
        modality: {"mean_excess_same_availability_share_over_base_rate": sum(v) / len(v), "n_queries": len(v)}
        for modality, v in sorted(confound.items())}
    report["missingness_note"] = ("share of the top results whose availability of the modality equals the query "
                                  "case's, minus the same share in the eligible pool; a large positive value means "
                                  "missingness itself drives similarity")
    report["image_note"] = ("the fabricated cohort's image features are a toy intensity histogram: this exercises "
                            "the masking machinery and says nothing about image retrieval")
    return report


# --------------------------------------------------------------------------- #
# Data-quality and leakage gate on the fabricated cohort
# --------------------------------------------------------------------------- #
def source_reports(root: Path) -> dict[str, str]:
    """Report id -> impression text exactly as the SOURCE file holds it (first occurrence)."""
    out: dict[str, str] = {}
    with (root / "impressions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out.setdefault(row["impression_id"], row["impressions"])
    return out


def rejected_records(ctx: AppContext, stage: str = "reports") -> list[dict[str, Any]]:
    """The rows the ingestion REFUSED, from its own rejection log (identifiers and reasons only)."""
    rows: list[dict[str, Any]] = []
    for path in sorted((ctx.settings.artifact_dir / "ingestion").glob("*/failed_rows.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("stage") == stage:
                rows.append({"id": row.get("identifiers", {}).get("report_ref"), "reason": row["reason"],
                             "keeps_id": "first occurrence kept" in row["reason"]})
    return rows


def data_quality_gate(ctx: AppContext, registry: Registry, runs: list[TaskRun], root: Path | None = None,
                      ) -> dict[str, Any]:
    """The independent gate on the fabricated cohort.

    Source view = the generated source files and the ingestion's rejection log; canonical view
    = the registry tables; chunk view = the chunk rows; index view = what each search index
    actually returns.  One reconciliation per report index, so a chunk held by one index can
    never hide its absence from another."""
    from app.db.models import LabNormalizationStat, RetrievalDocument

    with ctx.session_factory() as session:
        documents = list(session.scalars(select(RetrievalDocument)))
        reports = list(session.scalars(select(RadiologyReport)))
        events = list(session.scalars(select(ClinicalEvent)))
        stats = list(session.scalars(select(LabNormalizationStat)))
    concepts = LabConceptRegistry()
    canonical = [{"id": r.report_id, "source_id": r.report_id, "version": 1, "deleted": False} for r in reports]
    rejected = rejected_records(ctx)
    if root is not None:
        raw = source_reports(root)
        refused = {r["id"] for r in rejected if not r["keeps_id"]}
        source = [{"id": report_id} for report_id in raw if report_id not in refused]
        source_view = "source files (impressions.csv) minus the ingestion's rejection log"
    else:
        raw, source = {}, [{"id": r.report_id} for r in reports]
        source_view = "NOT INDEPENDENT: no source directory was given, the registry table was used"
    per_index: dict[str, Any] = {}
    consistent = True
    content_mismatch = 0
    for name in sorted(ctx.backend.list_indexes()):
        if not name.startswith(ctx.config.index.report_index_prefix):
            continue
        chunk_rows = [d for d in documents if d.index_version == name]
        hits, total = ctx.backend.filter_search(name, None, max(ctx.backend.count(name), 1))
        chunk_hash = {d.document_id: d.content_hash for d in chunk_rows}
        content_mismatch += sum(1 for h in hits if h.id in chunk_hash
                                and h.source.get("content_hash") != chunk_hash[h.id])
        rec = data_quality.reconcile(
            source=source, canonical=canonical,
            chunks=[{"id": d.document_id, "parent_id": d.source_id, "version": None} for d in chunk_rows],
            indexed=[{"id": h.id, "parent_id": h.source.get("source_id"), "version": None} for h in hits],
            rejected=rejected)
        # an indexed document without a chunk row is an orphan too (its parent may exist)
        unknown = sorted(h.id for h in hits if h.id not in chunk_hash)
        rec.orphan_chunks = sorted({*rec.orphan_chunks, *unknown})
        per_index[name] = {**rec.as_dict(), "index_reports_documents": total}
        consistent = consistent and rec.consistent and not unknown and total == len(hits)
    by_id = {r.report_id: r for r in reports}
    extraction = data_quality.text_extraction_audit(
        (report_id, text, by_id[report_id].impression_text) for report_id, text in raw.items() if report_id in by_id)

    def accepted_ok(row: Mapping[str, Any]) -> str | None:
        report = by_id.get(str(row["id"]))
        if report is None:
            return "accepted source record has no canonical report"
        if " ".join(raw[str(row["id"])].split()) != " ".join(report.impression_text.split()):
            return "canonical text differs from the source text"
        return None if report.case_id in registry.cases else "report is attached to an unknown case"

    def rejected_ok(row: Mapping[str, Any]) -> str | None:
        if row.get("keeps_id"):
            return None if str(row["id"]) in by_id else "the kept first occurrence is missing"
        return "rejected record is present in the registry" if str(row.get("id")) in by_id else None

    sampling = data_quality.sample_records(source if root is not None else [], rejected, accepted_ok, rejected_ok,
                                           n=25, seed=17)
    truncation: dict[str, Any] = {}
    texts_by_report = [{"id": r.report_id, "text": r.impression_text} for r in reports]
    for key in ctx.embeddings.keys():  # noqa: SIM118 - a registry method, not a dict
        name = report_index_name(ctx.config.index.report_index_prefix, key, "whole_impression")
        if name not in per_index:
            continue
        provider = ctx.embeddings.provider(key)
        tokenizer = provider.tokenizer()
        limit = provider.max_document_content_tokens - len(tokenizer.token_spans(provider.config.document_prefix))
        def count_tokens(text: str, t: Any = tokenizer) -> int:
            return len(t.token_spans(text))

        truncation[name] = {**retrieval_diagnosis.truncation_exposure(texts_by_report, limit, count_tokens),
            "token_counting": f"the tokenizer of embedding '{key}' ({type(tokenizer).__name__})",
            "relevant_evidence_note": "relevant-evidence offsets need annotated passages: not executed"}
    measurements = []
    for e in events:
        concept = concepts.by_code(e.concept_code)
        if concept is not None:
            measurements.append({"id": e.event_id, "concept_key": concept.key, "value": e.numeric_value,
                                 "unit": e.unit})
    cases = [{"id": c, "available": {"text": bool(registry.reports.get(c)),
                                     "laboratory": bool(registry.eligible_labs(c)),
                                     "image": bool(registry.studies.get(c))}} for c in sorted(registry.cases)]
    splits = [{"id": c, "group": f.patient_id, "split": registry.split.get(c)} for c, f in registry.cases.items()]
    texts = [{"id": rid, "group": registry.cases[c].patient_id, "split": registry.split.get(c),
              "text": registry.report_text[rid]} for c, rids in registry.reports.items() if c in registry.cases
             for rid in rids]
    boundary_items = sum(r.boundary["n_items"] for r in runs if r.boundary)
    boundary_by_kind: dict[str, int] = defaultdict(int)
    for r in runs:
        for kind, n in (r.boundary or {}).get("by_kind", {}).items():
            boundary_by_kind[kind] += n
    later = sum(1 for e in events if (c := _case_of(registry, e)) and e.event_time > registry.cases[c].cutoff)
    n_bundles = sum(1 for r in runs if r.boundary)
    return {
        "reconciliation": {"source_view": source_view, "consistent": consistent, "per_report_index": per_index,
                           "indexed_documents_whose_content_differs_from_the_chunk_row": content_mismatch,
                           "rejected_by_reason": dict(sorted(defaultdict(int, _reasons(rejected)).items()))},
        "text_extraction": extraction,
        "accepted_and_rejected_sample": sampling,
        "truncation": truncation,
        "units": data_quality.unit_audit(measurements, concepts),
        "missingness_by_modality": data_quality.missingness_by_modality(cases, ("text", "laboratory", "image")),
        "split_grouping": data_quality.split_leakage(splits),
        "near_duplicates_across_splits": data_quality.near_duplicates_across_splits(texts, threshold=0.9),
        "fit_scope": data_quality.fit_scope_check(
            [{"name": f"lab_normalization:{s.concept_key}", "fitted_split": s.fitted_split} for s in stats],
            permitted=(registry.corpus_split,)),
        "bundle_boundary": {"n_runs": len(runs), "n_bundles": n_bundles,
                            "runs_without_a_checked_bundle": len(runs) - n_bundles, "n_items": boundary_items,
                            "violations_by_kind": dict(sorted(boundary_by_kind.items())),
                            "clean": not boundary_by_kind and n_bundles > 0,
                            "candidates_later_than_query_date": {
                                "n": sum(r.boundary["candidates_later_than_query_date"] for r in runs if r.boundary),
                                "n_items": boundary_items,
                                "note": "SEPARATE switch, not a violation of the report-available task: delivered "
                                        "items of candidate cases whose procedure is later than the query case's"}},
        "post_cutoff_records_in_registry": later,
    }


def _reasons(rejected: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for row in rejected:
        out[str(row["reason"])] += 1
    return out


def deletion_propagation(workdir: Path, n_patients: int = 30, seed: int = 11) -> dict[str, Any]:
    """Counterfactual: withdraw ONE source report, re-run ingestion and indexing, and check that
    it is gone from the registry and from every search index (and that nothing else changed).

    Runs on its own small fabricated cohort because it rewrites the source file."""
    ctx, root = fabricated_context(workdir, n_patients, seed)
    with ctx.session_factory() as session:
        before = {r.report_id for r in session.scalars(select(RadiologyReport))}
    victim = sorted(before)[len(before) // 2]
    source = root / "impressions.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if r["impression_id"] != victim)
    run_ingestion(ctx)
    build_indexes(ctx)
    with ctx.session_factory() as session:
        after = {r.report_id for r in session.scalars(select(RadiologyReport))}
    visible: dict[str, int] = {}
    survivors: dict[str, int] = {}
    for name in sorted(ctx.backend.list_indexes()):
        if not name.startswith(ctx.config.index.report_index_prefix):
            continue
        hits, _total = ctx.backend.filter_search(name, None, max(ctx.backend.count(name), 1))
        visible[name] = sum(1 for h in hits if h.source.get("source_id") == victim)
        survivors[name] = len({h.source.get("source_id") for h in hits})
    return {"withdrawn_report": "one report of a fabricated cohort", "n_reports_before": len(before),
            "n_reports_after": len(after), "still_in_registry": victim in after,
            "other_reports_lost": len(before - after - {victim}),
            "indexed_documents_of_the_withdrawn_report": visible, "distinct_reports_per_index": survivors,
            "propagated": victim not in after and not any(visible.values()) and len(before - after) == 1
            and all(n == len(after) for n in survivors.values())}


def _case_of(registry: Registry, event: ClinicalEvent) -> str | None:
    if event.case_id and event.case_id in registry.cases:
        return event.case_id
    owned = [c for c, f in registry.cases.items() if f.patient_id == event.patient_id]
    return owned[0] if len(owned) == 1 else None


def trace_quality(recorder: TraceRecorder, tasks: list[PatientTask]) -> dict[str, Any]:
    return telemetry_quality(recorder.spans, PATIENT_STAGES, [t.task_id for t in tasks])


def attribution_summary(runs: list[TaskRun]) -> dict[str, Any]:
    delivered = aggregate_audits([r.audit for r in runs if r.audit is not None])
    raw = aggregate_audits([r.raw_audit for r in runs if r.raw_audit is not None])
    return {"delivered": delivered, "raw": raw,
            "tasks_in_error": [r.task.task_id for r in runs if r.error]}


def success_measurements(runs: list[TaskRun], source: str) -> list[Any]:
    return task_success(outcomes(runs), TRACK, LEVEL, source)
