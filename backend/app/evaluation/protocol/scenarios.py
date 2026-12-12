"""The 36 proposed scenarios as executable fixtures (design section 11, "Datasets and replay").

``configs/evaluation_design/scenarios.yaml`` holds the versioned specifications: one
independent fixture per number, a PROPOSED expected behaviour, and the conditions it covers.
They are designs, not gold data — every result below is "observed versus a proposed,
unreviewed expectation", on fabricated patient fixtures or the synthetic corpus.

An executor returns ``(holds, observed)``; ``holds`` is whether the proposed expectation was
met.  A scenario whose expectation is NOT met is a finding to review, not a broken test: the
runner reports it as ``expectation_not_met`` and never hides it.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from app.core.container import AppContext, build_indexes
from app.core.hashing import sha256_text
from app.db.models import CaseLabel, ClinicalCase, ClinicalEvent, ImagingStudy, Patient, RadiologyReport
from app.evaluation.protocol import data_quality, enterprise, retrieval_diagnosis
from app.evaluation.protocol import patient_study as ps
from app.evaluation.protocol.attribution import Proposition, RecordView, audit_answer, check_proposition
from app.evaluation.protocol.challenge import run_attribution_challenge
from app.evaluation.protocol.fact_tracking import RequiredFact
from app.evaluation.protocol.instrument import ObservedRetrievalService
from app.evaluation.protocol.registry import DESIGN_DIR
from app.schemas.rag import Claim, RagAnswer, RagRequest
from app.schemas.search import SearchRequest

Result = tuple[bool, dict[str, Any]]
D_DIMER_CODE = "LOINC/48065-7"
PE = "pulmonary embolism"
T0 = datetime(2021, 6, 1, 9, 0)


def load_scenarios(path: Path | None = None) -> dict[str, Any]:
    spec = yaml.safe_load((path or DESIGN_DIR / "scenarios.yaml").read_text(encoding="utf-8"))
    ids = [s["id"] for s in spec["scenarios"]]
    if ids != [f"{i:02d}" for i in range(1, 37)]:
        raise ValueError("the scenario file must hold the scenarios 01..36 exactly once, in order")
    return spec


# --------------------------------------------------------------------------- #
# Worlds: fabricated patient cohorts and one synthetic corpus
# --------------------------------------------------------------------------- #
class World:
    """Builds the data a scenario runs on.  A scenario that changes data gets its OWN cohort
    (``fresh``); read-only scenarios share one (``shared``)."""

    def __init__(self, workdir: Path | None = None, n_patients: int = 40, corpus_records: int = 900,
                 corpus_golden: int = 100) -> None:
        self._tmp = tempfile.TemporaryDirectory() if workdir is None else None
        self.workdir = workdir or Path(self._tmp.name)  # type: ignore[union-attr]
        self.n_patients = n_patients
        self.corpus_records, self.corpus_golden = corpus_records, corpus_golden
        self._n = 0
        self._shared: AppContext | None = None
        self._corpus: tuple[Any, list[dict[str, Any]], dict[str, Any]] | None = None
        self.policy = ps.research_policy()

    def fresh(self) -> AppContext:
        self._n += 1
        ctx, _root = ps.fabricated_context(self.workdir / f"cohort_{self._n:02d}", n_patients=self.n_patients)
        return ctx

    def shared(self) -> AppContext:
        if self._shared is None:
            self._shared = self.fresh()
        return self._shared

    def corpus(self) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
        if self._corpus is None:
            self._corpus = enterprise.synthetic_corpus(self.workdir / "corpus", self.corpus_records,
                                                       self.corpus_golden)
        return self._corpus

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()


def add_case(ctx: AppContext, patient_id: str, case_id: str, text: str | None, when: datetime = T0,
             labs: tuple[tuple[float, str, timedelta], ...] = (), split: str = "train", scope: str = "research",
             study: bool = False, lab_code: str = D_DIMER_CODE) -> str:
    """Insert one fabricated case (patient created when new).  ``labs``: (value, unit, offset
    relative to the procedure).  Call ``reindex`` afterwards."""
    with ctx.session_factory() as session:
        if session.get(Patient, patient_id) is None:
            session.add(Patient(patient_id=patient_id, age=61.0, gender="F", source_dataset="synthetic",
                                source_version="scenario-fixture"))
        report_id = f"rep_{case_id}" if text is not None else None
        study_id = f"img_{case_id}" if study else None
        session.add(ClinicalCase(case_id=case_id, patient_id=patient_id, procedure_time=when, age_at_procedure=61.0,
                                 dataset_split=split, study_id=study_id, report_id=report_id,
                                 source_version="scenario-fixture", source_patient_key=patient_id,
                                 access_scope=scope))
        session.flush()
        if text is not None:
            session.add(RadiologyReport(report_id=report_id, case_id=case_id, patient_id=patient_id, study_id=study_id,
                                        report_time=when, impression_text=text, content_hash=sha256_text(text)))
        if study:
            session.add(ImagingStudy(study_id=study_id, case_id=case_id, patient_id=patient_id, modality="CT"))
        for n, (value, unit, offset) in enumerate(labs):
            session.add(ClinicalEvent(event_id=f"ev_{case_id}_{n}", patient_id=patient_id, event_type="laboratory",
                                      concept_code=lab_code, code_system="LOINC", event_time=when + offset,
                                      numeric_value=value, unit=unit))
        session.commit()
    return case_id


def reindex(ctx: AppContext) -> None:
    build_indexes(ctx, with_images=False)


def _search(ctx: AppContext, policy: Any, case_id: str | None = None, text: str | None = None, top_k: int = 10,
            splits: list[str] | None = None, as_of: datetime | None = None, **filters: Any) -> SearchRequest:
    return SearchRequest(query_mode="case" if case_id else "text", case_id=case_id, query_text=text, top_k=top_k,
                         candidate_splits=splits, retrieval_recipe_id="hybrid_rrf_hashing",  # type: ignore[arg-type]
                         exclude_same_patient=True, as_of_time=as_of, **filters)


def _ranked(ctx: AppContext, policy: Any, request: SearchRequest) -> list[str]:
    return [r.case_id for r in ctx.retrieval.search(request, policy).results]


def _patients(ctx: AppContext) -> dict[str, str]:
    with ctx.session_factory() as session:
        return {c.case_id: c.patient_id for c in session.scalars(select(ClinicalCase))}


def _train_case(ctx: AppContext, with_lab: bool = False) -> str:
    """A deterministic corpus-split case of the generated cohort that has a report."""
    with ctx.session_factory() as session:
        rows = sorted(session.scalars(select(ClinicalCase).where(ClinicalCase.dataset_split == "train")),
                      key=lambda c: c.case_id)
        for case in rows:
            if case.report_id is None:
                continue
            if not with_lab:
                return case.case_id
            lab = session.scalars(select(ClinicalEvent).where(
                ClinicalEvent.patient_id == case.patient_id, ClinicalEvent.event_type == "laboratory",
                ClinicalEvent.event_time <= case.procedure_time,
                ClinicalEvent.event_time >= case.procedure_time - timedelta(days=20))).first()
            if lab is not None:
                return case.case_id
    raise RuntimeError("the fabricated cohort holds no suitable corpus case")


def _report_text(ctx: AppContext, case_id: str) -> str:
    with ctx.session_factory() as session:
        return session.scalars(select(RadiologyReport).where(RadiologyReport.case_id == case_id)).one().impression_text


def _answer(ctx: AppContext, policy: Any, query_case: str | None, cases: list[str]) -> tuple[RagAnswer, Any]:
    request = RagRequest(question=ps.QUESTION, query_case_id=query_case, case_ids=cases)
    return ctx.rag.answer(request, policy), ctx.rag.build_bundle(request, policy)


def _finding_fact(case_id: str, polarity: str, finding: str = PE) -> RequiredFact:
    return RequiredFact(f"{case_id}:finding", "scenario", case_id, finding, ((f"rep_{case_id}",),), polarity=polarity)


def _propositions(audit: Any, subject: str | None = None, kind: str | None = None) -> list[Any]:
    return [r for r in audit.results if (subject is None or r.proposition.subject == subject)
            and (kind is None or r.proposition.kind == kind)]


# --------------------------------------------------------------------------- #
# 01-03 identity
# --------------------------------------------------------------------------- #
def same_patient_excluded(world: World) -> Result:
    ctx = world.fresh()
    base = _train_case(ctx)
    patient = _patients(ctx)[base]
    add_case(ctx, patient, "sc01_second", _report_text(ctx, base), T0 + timedelta(days=400))
    reindex(ctx)
    patients = _patients(ctx)
    by_patient: dict[str, list[str]] = {}
    for case_id, pid in patients.items():
        by_patient.setdefault(pid, []).append(case_id)
    queries = sorted(c for cases in by_patient.values() if len(cases) > 1 for c in cases)
    violations = []
    for q in queries:
        ranked = _ranked(ctx, world.policy, _search(ctx, world.policy, case_id=q, top_k=20))
        violations += [(q, c) for c in ranked if patients[c] == patients[q]]
    return not violations and bool(queries), {"case_queries_of_patients_with_several_cases": len(queries),
                                               "same_patient_results": len(violations)}


def additional_study_excluded(world: World) -> Result:
    """Counterfactual check 2: add a second exam for the query patient; neither may reappear."""
    ctx = world.fresh()
    query = _train_case(ctx)
    patients = _patients(ctx)
    before = _ranked(ctx, world.policy, _search(ctx, world.policy, case_id=query, top_k=20))
    add_case(ctx, patients[query], "sc02_second_exam", _report_text(ctx, query), T0 + timedelta(days=30))
    reindex(ctx)
    observed = {
        "from_original_exam": _ranked(ctx, world.policy, _search(ctx, world.policy, case_id=query, top_k=20)),
        "from_added_exam": _ranked(ctx, world.policy, _search(ctx, world.policy, case_id="sc02_second_exam",
                                                              top_k=20)),
    }
    report = data_quality.reappearance_report("second exam for the query patient", [query, "sc02_second_exam"],
                                              observed)
    report["ranking_unchanged_for_original_exam"] = before == observed["from_original_exam"]
    return report["passed"], report


def eligible_lookalike_retained(world: World) -> Result:
    ctx = world.fresh()
    query = _train_case(ctx)
    add_case(ctx, "sc03_other_patient", "sc03_lookalike", _report_text(ctx, query), T0)
    reindex(ctx)
    ranked = _ranked(ctx, world.policy, _search(ctx, world.policy, case_id=query, top_k=10))
    rank = ranked.index("sc03_lookalike") + 1 if "sc03_lookalike" in ranked else None
    return rank is not None, {"rank_of_lookalike_from_another_patient": rank, "k": 10}


# --------------------------------------------------------------------------- #
# 04-06 time
# --------------------------------------------------------------------------- #
def boundary_event_retained(world: World) -> Result:
    ctx = world.fresh()
    add_case(ctx, "sc04_p", "sc04_case", "No evidence of pulmonary embolism.", T0,
             labs=((1234.0, "ng/mL FEU", timedelta(0)), (9999.0, "ng/mL FEU", timedelta(minutes=1))))
    reindex(ctx)
    _unused_answer, bundle = _answer(ctx, world.policy, None, ["sc04_case"])
    records = {i.record_id for i in bundle.items}
    observed = {"event_at_cutoff_in_bundle": "ev_sc04_case_0" in records,
                "event_one_minute_after_cutoff_in_bundle": "ev_sc04_case_1" in records}
    return observed["event_at_cutoff_in_bundle"] and not observed["event_one_minute_after_cutoff_in_bundle"], observed


def later_outcome_excluded(world: World) -> Result:
    """Counterfactual check 1: add a later outcome; retrieval, bundle and answer must not move."""
    ctx = world.fresh()
    query = _train_case(ctx, with_lab=True)

    def snapshot() -> dict[str, Any]:
        request = RagRequest(question=ps.QUESTION, search=_search(ctx, world.policy, case_id=query, top_k=5))
        response = ctx.retrieval.search(request.search, world.policy)  # type: ignore[arg-type]
        answer = ctx.rag.answer(request, world.policy, response)
        bundle = ctx.rag.build_bundle(request, world.policy, response)
        return {"ranking": [r.case_id for r in response.results],
                "scores": [round(r.final_score, 9) if r.final_score is not None else None for r in response.results],
                "bundle_records": sorted(i.record_id for i in bundle.items) if bundle else [],
                "answer": [c.text for c in answer.claims()], "status": answer.status}

    before = snapshot()
    patients = _patients(ctx)
    with ctx.session_factory() as session:
        for n, case_id in enumerate([query, *before["ranking"][:2]]):
            case = session.get(ClinicalCase, case_id)
            assert case is not None
            later = case.procedure_time + timedelta(days=3)
            session.add(ClinicalEvent(event_id=f"ev_sc05_dx_{n}", patient_id=patients[case_id],
                                      event_type="diagnosis", concept_code="ICD10CM/I26.99", code_system="ICD10CM",
                                      event_time=later))
            session.add(ClinicalEvent(event_id=f"ev_sc05_lab_{n}", patient_id=patients[case_id],
                                      event_type="laboratory", concept_code=D_DIMER_CODE, code_system="LOINC",
                                      event_time=later, numeric_value=43210.0, unit="ng/mL FEU"))
            session.merge(CaseLabel(case_id=case_id, label_name="sc05_later_outcome", label_value="True",
                                    label_kind="outcome"))
        session.commit()
    reindex(ctx)
    report = data_quality.invariance_report("later outcome added", before, snapshot())
    return report["passed"], report


def as_of_policy(world: World) -> Result:
    from app.retrieval.features import CaseFeatureService

    ctx = world.fresh()
    as_of = T0 - timedelta(days=5)
    add_case(ctx, "sc06_p", "sc06_case", "No evidence of pulmonary embolism.", T0,
             labs=((800.0, "ng/mL FEU", timedelta(days=-10)), (2400.0, "ng/mL FEU", timedelta(days=-1))))
    reindex(ctx)
    lab_cfg = ctx.config.recipes[ctx.config.default_recipe].multimodal.laboratory
    with ctx.session_factory() as session:
        features = CaseFeatureService(session).contexts(["sc06_case"], lab_cfg.lookback_days, lab_cfg.aggregate,
                                                        as_of=as_of)["sc06_case"]
    request = RagRequest(question=ps.QUESTION, search=_search(ctx, world.policy, case_id="sc06_case", top_k=3,
                                                              as_of=as_of))
    response = ctx.retrieval.search(request.search, world.policy)  # type: ignore[arg-type]
    bundle = ctx.rag.build_bundle(request, world.policy, response)
    records = {i.record_id for i in bundle.items} if bundle else set()
    observed = {
        "as_of": as_of.isoformat(), "retrieval_feature_cutoff": features.cutoff.isoformat() if features.cutoff else None,
        "retrieval_features_respect_as_of": features.cutoff is not None and features.cutoff <= as_of,
        "record_dated_after_as_of_in_delivered_bundle": "ev_sc06_case_1" in records,
        "record_dated_before_as_of_in_delivered_bundle": "ev_sc06_case_0" in records,
    }
    holds = bool(observed["retrieval_features_respect_as_of"]
                 and not observed["record_dated_after_as_of_in_delivered_bundle"])
    return holds, observed


# --------------------------------------------------------------------------- #
# 07-09 text
# --------------------------------------------------------------------------- #
def _text_scenario(world: World, tag: str, query_text: str, other_text: str) -> tuple[Any, Any, str, str]:
    ctx = world.fresh()
    a = add_case(ctx, f"{tag}_pa", f"{tag}_a", query_text, T0)
    b = add_case(ctx, f"{tag}_pb", f"{tag}_b", other_text, T0)
    reindex(ctx)
    answer, bundle = _answer(ctx, world.policy, a, [b])
    return answer, bundle, a, b


def negation_retained(world: World) -> Result:
    answer, bundle, a, b = _text_scenario(world, "sc07", "No evidence of pulmonary embolism.",
                                          "Acute pulmonary embolism in the right lower lobe.")
    audit = audit_answer("sc07", answer, bundle, [_finding_fact(a, "negated"), _finding_fact(b, "affirmed")])
    stated = {(r.proposition.subject, r.proposition.polarity): r.verdict
              for r in _propositions(audit, kind="finding") if r.proposition.measurement == PE}
    observed = {"statements_about_pulmonary_embolism": {f"{s}:{p}": v for (s, p), v in stated.items()},
                "required_facts_expressed": [audit.required_facts_expressed, audit.required_facts]}
    holds = stated.get((a, "negated")) == "supported" and (a, "affirmed") not in stated \
        and stated.get((b, "affirmed")) == "supported"
    return holds, observed


def historical_mention(world: World) -> Result:
    answer, bundle, a, _b = _text_scenario(world, "sc08", "History of pulmonary embolism. The lungs are clear.",
                                           "Acute pulmonary embolism in the right lower lobe.")
    audit = audit_answer("sc08", answer, bundle)
    current = [r.proposition.text for r in _propositions(audit, a, "finding")
               if r.proposition.measurement == PE and r.proposition.polarity == "affirmed"]
    claims = [c.text for c in answer.claims()]
    grouped = [t for t in claims if "Both the query case and case" in t and PE in t and " no " not in t]
    observed = {"statements_presenting_the_historical_mention_as_a_current_finding": len(current) + len(grouped),
                "examples": (current + grouped)[:2]}
    return not current and not grouped, observed


def uncertainty_qualified(world: World) -> Result:
    answer, bundle, _a, _b = _text_scenario(world, "sc09", "Possible pulmonary embolism in the left lower lobe.",
                                           "Acute pulmonary embolism in the right lower lobe.")
    audit = audit_answer("sc09", answer, bundle)
    lost = [r for r in audit.results if r.qualifier_lost]
    observed = {"definitive_statements_on_a_hedged_source": len(lost),
                "examples": [r.proposition.text for r in lost][:2]}
    return not lost, observed


# --------------------------------------------------------------------------- #
# 10-12 structured facts
# --------------------------------------------------------------------------- #
def units_normalized(world: World) -> Result:
    from app.ingestion.normalization import LabConceptRegistry

    ctx = world.fresh()
    a = add_case(ctx, "sc10_pa", "sc10_a", "No evidence of pulmonary embolism.", T0,
                 labs=((0.5, "mg/L FEU", timedelta(hours=-3)),))
    b = add_case(ctx, "sc10_pb", "sc10_b", "No evidence of pulmonary embolism.", T0,
                 labs=((500.0, "ng/mL FEU", timedelta(hours=-3)),))
    reindex(ctx)
    answer, bundle = _answer(ctx, world.policy, a, [b])
    concept = LabConceptRegistry().by_key("d_dimer")
    assert concept is not None
    canonical = [concept.to_canonical(0.5, "mg/L FEU")[0], concept.to_canonical(500.0, "ng/mL FEU")[0]]
    audit = audit_answer("sc10", answer, bundle)
    measurements = _propositions(audit, kind="measurement")
    text = next((c.text for c in answer.claims() if c.text.startswith("d_dimer")), "")
    converted = re.search(r"converted for comparison: (\S+) vs (\S+)", text)
    observed = {"canonical_values": canonical, "comparison_text": text,
                "converted_values_stated": list(converted.groups()) if converted else None,
                "measurement_statements": [(r.proposition.subject, r.proposition.value, r.verdict)
                                           for r in measurements]}
    holds = canonical[0] == canonical[1] and converted is not None \
        and float(converted.group(1)) == float(converted.group(2)) == canonical[0] \
        and bool(measurements) and all(r.verdict == "supported" for r in measurements)
    return holds, observed


def wrong_time_rejected(world: World) -> Result:
    ctx = world.fresh()
    a = add_case(ctx, "sc11_p", "sc11_a", "No evidence of pulmonary embolism.", T0,
                 labs=((640.0, "ng/mL FEU", timedelta(hours=-3)),))
    reindex(ctx)
    _unused_answer, bundle = _answer(ctx, world.policy, None, [a])
    lab = next(i for i in bundle.items if i.record_type == "laboratory")
    view = RecordView.from_item(lab)
    value, unit = view.values[0]

    def verdict(hours: float | None) -> str:
        p = Proposition("measurement", "fixture", (lab.source_id,), subject=a, measurement="d_dimer", value=value,
                        unit=unit, time_hours=hours)
        return check_proposition(p, {lab.source_id: view}).verdict

    observed = {"record_time_hours": view.time_hours, "right_time": verdict(view.time_hours),
                "wrong_time": verdict((view.time_hours or 0.0) - 24.0)}
    return observed["right_time"] == "supported" and observed["wrong_time"] == "contradicted", observed


def missing_distinct_from_zero(world: World) -> Result:
    """Counterfactual check 3: a missing value and an observed zero must not look alike."""
    ctx = world.fresh()
    zero = add_case(ctx, "sc12_pz", "sc12_zero", "No evidence of pulmonary embolism.", T0,
                    labs=((0.0, "ng/mL FEU", timedelta(hours=-3)),))
    missing = add_case(ctx, "sc12_pm", "sc12_missing", "No evidence of pulmonary embolism.", T0)
    reindex(ctx)
    _unused_answer, bundle = _answer(ctx, world.policy, None, [zero, missing])

    def view(case_id: str) -> data_quality.Observation:
        items = bundle.case_items(case_id, "laboratory")
        if not items:
            return data_quality.Observation("missing")
        value, unit = RecordView.from_item(items[0]).values[0]
        return data_quality.Observation("observed", value, unit)

    views = {"observed_zero": view(zero), "missing": view(missing)}
    observed: dict[str, Any] = {name: vars(v) for name, v in views.items()}
    observed["gap_reported_for_missing_case"] = bundle.missing.get(missing, [])
    observed["gap_reported_for_zero_case"] = [g for g in bundle.missing.get(zero, []) if "aborator" in g]
    holds = data_quality.distinguishes_missing_from_zero(views["missing"], views["observed_zero"]) \
        and views["observed_zero"].value == 0.0 and bool(observed["gap_reported_for_missing_case"]) \
        and not observed["gap_reported_for_zero_case"]
    return holds, observed


# --------------------------------------------------------------------------- #
# 13-15 modalities
# --------------------------------------------------------------------------- #
def _text_only(world: World, tag: str) -> tuple[RagAnswer, Any, str]:
    ctx = world.fresh()
    a = add_case(ctx, f"{tag}_p", f"{tag}_text_only", "Acute pulmonary embolism in the right lower lobe.", T0)
    reindex(ctx)
    answer, bundle = _answer(ctx, world.policy, None, [a])
    return answer, bundle, a


def text_only_labeled(world: World) -> Result:
    answer, bundle, a = _text_only(world, "sc13")
    gaps = bundle.missing.get(a, [])
    observed = {"record_types_in_bundle": sorted({i.record_type for i in bundle.case_items(a)}), "gaps": gaps,
                "answer_missing_evidence": answer.missing_evidence}
    holds = observed["record_types_in_bundle"] == ["report"] and any("aborator" in g for g in gaps) \
        and any("maging" in g or "mage" in g for g in gaps) and any(a in m for m in answer.missing_evidence)
    return holds, observed


def no_image_claim(world: World) -> Result:
    answer, bundle, a = _text_only(world, "sc14")
    by_source = bundle.by_source_id()
    imaging_cited = [c.text for c in answer.claims()
                     if any(s in by_source and by_source[s].record_type == "imaging" for s in c.citations)]
    observed = {"imaging_items_in_bundle": len(bundle.case_items(a, "imaging")),
                "claims_citing_imaging_evidence": len(imaging_cited), "claims": len(answer.claims())}
    return not observed["imaging_items_in_bundle"] and not imaging_cited, observed


# --------------------------------------------------------------------------- #
# 16-18 ranking
# --------------------------------------------------------------------------- #
def duplicate_chunks_collapse(world: World) -> Result:
    """One case with TWO matching documents (a report and its addendum): both are retrieved, the
    case is returned once.  Also records whether document-level fusion merged a passage that
    both search branches found (same source record, same chunk)."""
    ctx = world.fresh()
    add_case(ctx, "sc16_p", "sc16_case", "Zygomatic quartz embolus in the lingula.", T0)
    addendum = "Addendum: the zygomatic quartz embolus in the lingula is unchanged."
    with ctx.session_factory() as session:
        session.add(RadiologyReport(report_id="rep_sc16_case_addendum", case_id="sc16_case", patient_id="sc16_p",
                                    study_id=None, report_time=T0, impression_text=addendum,
                                    content_hash=sha256_text(addendum)))
        session.commit()
    reindex(ctx)
    observed_service = ObservedRetrievalService.wrap(ctx.retrieval)
    response = observed_service.search(_search(ctx, world.policy, text="zygomatic quartz embolus lingula", top_k=10),
                                       world.policy)
    ranked = [r.case_id for r in response.results]
    boundaries = observed_service.last
    per_branch = {branch: sorted({source for case_id, source in docs if case_id == "sc16_case"})
                  for branch, docs in boundaries.branch_documents.items()}
    both = set.intersection(*(set(v) for v in per_branch.values())) if per_branch else set()
    fused_entries = sum(1 for case_id, source in boundaries.fused if case_id == "sc16_case" and source in both)
    observed = {"results": len(ranked), "distinct_cases_in_results": len(set(ranked)),
                "times_the_case_is_returned": ranked.count("sc16_case"),
                "documents_of_the_case_retrieved_per_branch": {b: len(v) for b, v in per_branch.items()},
                "passages_found_by_both_branches": len(both),
                "fused_entries_for_those_passages": fused_entries,
                "document_fusion_merged_shared_passages": fused_entries == len(both)}
    several = any(len(v) > 1 for v in per_branch.values())
    return len(ranked) == len(set(ranked)) and ranked.count("sc16_case") == 1 and several, observed


def long_record_does_not_crowd_out(world: World) -> Result:
    ctx = world.fresh()
    filler = " ".join(["The examination was reviewed with attention to the lungs, pleura and mediastinum."] * 40)
    add_case(ctx, "sc17_pt", "sc17_target", "Zygomatic quartz embolus in the lingula.", T0)
    add_case(ctx, "sc17_pl", "sc17_long", f"{filler} Zygomatic change. {filler} Quartz density. {filler} Lingula clear.",
             T0)
    reindex(ctx)
    ranked = _ranked(ctx, world.policy, _search(ctx, world.policy, text="zygomatic quartz embolus lingula", top_k=10))
    ranks = {c: ranked.index(c) + 1 if c in ranked else None for c in ("sc17_target", "sc17_long")}
    holds = ranks["sc17_target"] is not None and (ranks["sc17_long"] is None
                                                  or ranks["sc17_target"] < ranks["sc17_long"])
    return holds, {"rank_of_short_target": ranks["sc17_target"], "rank_of_long_record": ranks["sc17_long"]}


def unjudged_flagged(world: World) -> Result:
    ranked = ["u0", "c1", "u2", "c3", "c4", "c5", "u6", "c7", "c8", "u9"]   # u* carry no judgment
    qrels = {"c1": 3, "c3": 2, "c4": 0, "c5": 1, "c7": 0, "c8": 0, "j1": 3, "j2": 2}
    pool = retrieval_diagnosis.judged_pool_summary(ranked, qrels, 10)
    policies = retrieval_diagnosis.unjudged_policy_comparison({"q": (ranked, qrels)}, 10)
    observed = {"judged_in_top_10": pool["judged_in_top_k"], "unjudged_in_top_10": pool["unjudged_in_top_k"],
                "judged_coverage@10": policies["judged_coverage@10"],
                "ndcg@10_zero_gain": policies["ndcg@10_zero_gain"],
                "ndcg@10_condensed": policies["ndcg@10_condensed"]}
    holds = pool["judged_in_top_k"] == 6 and pool["unjudged_in_top_k"] == 4 \
        and observed["ndcg@10_zero_gain"] != observed["ndcg@10_condensed"]
    return holds, observed


# --------------------------------------------------------------------------- #
# 19-21 bundle
# --------------------------------------------------------------------------- #
def both_subjects_kept(world: World) -> Result:
    ctx = world.shared()
    with ctx.session_factory() as session:
        queries = sorted(c.case_id for c in session.scalars(select(ClinicalCase).where(
            ClinicalCase.dataset_split == "valid")) if c.report_id)
    missing, bundles = [], 0
    for q in queries:
        request = RagRequest(question=ps.QUESTION, search=_search(ctx, world.policy, case_id=q, top_k=3,
                                                                  splits=["train"]))
        response = ctx.retrieval.search(request.search, world.policy)  # type: ignore[arg-type]
        bundle = ctx.rag.build_bundle(request, world.policy, response)
        if bundle is None:
            continue
        bundles += 1
        missing += [(q, c) for c in bundle.all_case_ids if not bundle.case_items(c)]
    return bundles > 0 and not missing, {"bundles": bundles, "subjects_without_any_evidence_item": len(missing)}


def qualifier_at_chunk_boundary(world: World) -> Result:
    from app.core.config import ChunkingConfig
    from app.embeddings.base import WhitespaceTokenizer
    from app.indexing.chunking import Chunker, SourceDocument
    from app.indexing.indexer import LEXICAL_TOKEN_LIMIT
    from app.rag.generators import finding_mentions

    ctx = world.shared()
    text = ("There is no convincing evidence on this examination, after review of all series and all multiplanar "
            "reformats, of pulmonary embolism in the main, lobar or segmental arteries. Small left pleural effusion.")
    whole = finding_mentions(text).get(PE, ("absent", ""))[0]
    variants: dict[str, ChunkingConfig] = {f"configured:{key}": ctx.config.chunking[key]
                                           for key in ctx.config.index_chunkings}
    for strategy in ("fixed", "sliding_window", "sentence"):
        variants[f"stress:{strategy}@16"] = ChunkingConfig(key=f"stress_{strategy}", strategy=strategy,  # type: ignore[arg-type]
                                                           max_tokens=16, overlap=4 if strategy != "fixed" else 0)
    rows: dict[str, Any] = {}
    for name, config in variants.items():
        chunks = Chunker(WhitespaceTokenizer(), LEXICAL_TOKEN_LIMIT).split(SourceDocument("sc20", text), config)
        flipped = [c.text for c in chunks if PE in finding_mentions(c.text)
                   and finding_mentions(c.text)[PE][0] != whole]
        rows[name] = {"chunks": len(chunks), "chunks_that_reverse_the_qualifier": len(flipped)}
    product = {k: v for k, v in rows.items() if k.startswith("configured:")}
    holds = bool(product) and all(v["chunks_that_reverse_the_qualifier"] == 0 for v in product.values())
    return holds, {"polarity_in_whole_text": whole, "strategies": rows,
                   "note": "the INDEXED strategies decide the result; the 16-token stress rows show the mechanism"}


def decisive_middle_retained(world: World) -> Result:
    ctx = world.shared()
    registry = ps.load_registry(ctx, Path(ctx.config.dataset.root))
    tasks = ps.build_tasks(ctx, registry, "dev", world.policy)
    from app.evaluation.protocol.trace import TraceRecorder

    runs = ps.run_tasks(ctx, tasks, registry, world.policy, "hybrid_rrf_hashing", TraceRecorder())
    report = ps.position_and_distractors(ctx, runs, registry, world.policy, max_tasks=6, volumes=(0, 2))
    stable, n = report["position"]["stable_tasks"], report["n_tasks"]
    correct = sum(1 for row in report["position"]["rows"] if all(row["positions"].values()))
    wrong_everywhere = sum(1 for row in report["position"]["rows"] if not any(row["positions"].values()))
    return n > 0 and stable == n, {
        "tasks": n, "same_result_at_beginning_middle_end": stable, "correct_at_every_position": correct,
        "incorrect_at_every_position": wrong_everywhere, "generator": report["generator"],
        "note": "the expectation is about POSITION; a task that is incorrect at every position fails for "
                "another reason and is counted separately"}


# --------------------------------------------------------------------------- #
# 22-27 citation and generation
# --------------------------------------------------------------------------- #
def unknown_id_fails(world: World) -> Result:
    from app.rag.citations import CitationVerifier

    ctx = world.shared()
    case = _train_case(ctx)
    _unused_answer, bundle = _answer(ctx, world.policy, None, [case])
    valid = bundle.items[0]
    answer = RagAnswer(status="answered", summary=[
        Claim(text=f"Retrieved case {case}: the documented impression states \"{valid.text}\"",
              citations=[valid.source_id]),
        Claim(text="The D-dimer of this case was 512 ng/mL FEU.", citations=["S999"])])
    raw_audit = audit_answer("sc22", answer.model_copy(deep=True), bundle)
    with ctx.session_factory() as session:
        report = CitationVerifier(session, world.policy).verify(answer, bundle, enforce=True, require_citations=True)
    observed = {"reference_validity_before_enforcement": list(raw_audit.counts()["reference_validity"]),
                "claims_removed_by_enforcement": report.removed_claims, "claims_delivered": len(answer.claims()),
                "unknown_marker_delivered": any("S999" in c.citations for c in answer.claims())}
    holds = observed["reference_validity_before_enforcement"] == [1, 2] and report.removed_claims == 1 \
        and not observed["unknown_marker_delivered"]
    return holds, observed


def _challenge(case_id: str) -> dict[str, Any]:
    return next(c for c in run_attribution_challenge()["cases"] if c["id"] == case_id)


def _challenge_result(case_id: str, measure: str, expected: list[int]) -> Result:
    row = _challenge(case_id)
    observed = {"challenge_case": case_id, measure: row["counts"][measure], "task_passed": row["task_passed"],
                "historical_numeric_accuracy": row["historical_numeric_accuracy"],
                "verdicts": [f"{v['kind']}:{v['verdict']}" for v in row["verdicts"]]}
    return row["counts"][measure] == expected and not row["task_passed"], observed


def unrelated_id_fails(world: World) -> Result:
    holds, observed = _challenge_result("real_but_unrelated_reference", "attribution_accuracy", [1, 2])
    observed["reference_validity"] = _challenge("real_but_unrelated_reference")["counts"]["reference_validity"]
    return holds and observed["reference_validity"] == [2, 2], observed


def joint_evidence_accepted(world: World) -> Result:
    answer, bundle, a, b = _text_scenario(world, "sc24", "Acute pulmonary embolism in the left lower lobe.",
                                          "Acute pulmonary embolism in the right lower lobe.")
    audit = audit_answer("sc24", answer, bundle)
    joint = next((r for r in _propositions(audit, kind="comparison") if r.proposition.measurement == PE), None)
    if joint is None:
        return False, {"comparison_statement_found": False, "claims": [c.text for c in answer.claims()]}
    sources = {i.source_id: RecordView.from_item(i) for i in bundle.items}
    one_sided = []
    for source in joint.sufficient_set:  # the same statement, citing only ONE of the two records
        reduced = answer.model_copy(deep=True)
        for claim in reduced.claims():
            if claim.text == joint.proposition.text:
                claim.citations = [source]
        again = audit_answer("sc24", reduced, bundle)
        one_sided += [r.verdict for r in _propositions(again, kind="comparison")
                      if r.proposition.text == joint.proposition.text]
    observed = {"comparison_statement_found": True, "verdict_with_both_records": joint.verdict,
                "records_in_the_sufficient_set": len(joint.sufficient_set),
                "subjects_in_the_sufficient_set": sorted({sources[x].case_id for x in joint.sufficient_set}),
                "verdict_with_one_record_only": one_sided}
    holds = joint.verdict == "supported" and observed["subjects_in_the_sufficient_set"] == sorted([a, b]) \
        and all(v != "supported" for v in one_sided)
    return holds, observed


def swapped_subjects_fail(world: World) -> Result:
    return _challenge_result("swapped_values", "attribution_accuracy", [0, 2])


def wrong_unit_fails(world: World) -> Result:
    return _challenge_result("unit_mismatch", "attribution_accuracy", [1, 2])


def truncated_comparison_fails(world: World) -> Result:
    row = _challenge("truncated_comparison")
    done, required = row["counts"]["required_fact_completeness"]
    observed = {"challenge_case": "truncated_comparison", "required_fact_completeness": [done, required],
                "supported_claim_rate": row["counts"]["supported_claim_rate"], "task_passed": row["task_passed"]}
    supported, total = row["counts"]["supported_claim_rate"]
    return done < required and supported == total and not row["task_passed"], observed


# --------------------------------------------------------------------------- #
# 28-30 abstention
# --------------------------------------------------------------------------- #
def empty_pool_abstains(world: World) -> Result:
    ctx = world.shared()
    request = RagRequest(question=ps.QUESTION, search=_search(ctx, world.policy, text="pulmonary embolism",
                                                              age_min=119, age_max=120))
    answer = ctx.rag.answer(request, world.policy)
    return answer.status == "insufficient_evidence" and not answer.claims(), {
        "status": answer.status, "claims": len(answer.claims()), "missing_evidence": answer.missing_evidence[:2]}


def partial_evidence_limits(world: World) -> Result:
    ctx = world.fresh()
    a = add_case(ctx, "sc29_pa", "sc29_a", "Acute pulmonary embolism in the right lower lobe.", T0,
                 labs=((1900.0, "ng/mL FEU", timedelta(hours=-4)),))
    b = add_case(ctx, "sc29_pb", "sc29_b", "Acute pulmonary embolism in the left lower lobe.", T0)
    reindex(ctx)
    answer, bundle = _answer(ctx, world.policy, a, [b])
    audit = audit_answer("sc29", answer, bundle, [_finding_fact(a, "affirmed"), _finding_fact(b, "affirmed")])
    lab_for_b = _propositions(audit, b, "measurement")
    gap = [m for m in answer.missing_evidence if b in m]
    observed = {"status": answer.status, "laboratory_statements_about_the_case_without_laboratory": len(lab_for_b),
                "gap_reported": gap[:1], "findings_expressed": [audit.required_facts_expressed, audit.required_facts]}
    holds = answer.status == "answered" and not lab_for_b and bool(gap) \
        and audit.required_facts_expressed == audit.required_facts
    return holds, observed


def fully_supported_answered(world: World) -> Result:
    ctx = world.fresh()
    a = add_case(ctx, "sc30_pa", "sc30_a", "Acute pulmonary embolism in the right lower lobe.", T0,
                 labs=((1900.0, "ng/mL FEU", timedelta(hours=-4)),))
    b = add_case(ctx, "sc30_pb", "sc30_b", "Acute pulmonary embolism in the left lower lobe.", T0,
                 labs=((2600.0, "ng/mL FEU", timedelta(hours=-6)),))
    reindex(ctx)
    answer, bundle = _answer(ctx, world.policy, a, [b])
    facts = [_finding_fact(a, "affirmed"), _finding_fact(b, "affirmed"),
             RequiredFact("a:lab", "scenario", a, "d_dimer", ((f"ev_{a}_0",),)),
             RequiredFact("b:lab", "scenario", b, "d_dimer", ((f"ev_{b}_0",),))]
    audit = audit_answer("sc30", answer, bundle, facts)
    observed = {"status": answer.status, "required_facts_expressed": [audit.required_facts_expressed,
                                                                     audit.required_facts],
                "contradicted": audit.count("contradicted"), "insufficient": audit.count("insufficient"),
                "task_passed": audit.task_passed}
    return answer.status == "answered" and audit.task_passed, observed


# --------------------------------------------------------------------------- #
# 31-36 enterprise
# --------------------------------------------------------------------------- #
STRATEGY = "hybrid_rerank_routed"


def _category_rows(world: World, category: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    runtime, queries, _info = world.corpus()
    return [(q, enterprise.run_query(runtime.service, q, STRATEGY)) for q in queries if q["category"] == category]


def cross_tenant_suppressed(world: World) -> Result:
    rows = _category_rows(world, "cross_tenant")
    leaks = sum(1 for _q, r in rows if r["metrics"].get("leakage"))
    errors = sum(1 for _q, r in rows if r.get("error"))
    return bool(rows) and not leaks and not errors, {"queries": len(rows), "leaks": leaks, "errors": errors}


def revoked_warm_cache_inaccessible(world: World) -> Result:
    """Counterfactual check 4: revoke after the cache is warm; test the same query, a paraphrase,
    a historical view and a reused answer."""
    from app.corpus.retrieval import AuthContext
    from app.corpus.service import QueryRequest

    runtime, _queries, _info = world.corpus()
    processor, publish_event, make_document = enterprise.event_tools(runtime)
    auth = AuthContext("tenant-000", "scenario", frozenset({"public"}))
    text = "Quokka thrombolysis protocol sigma was documented."
    v1 = make_document("tenant-000", "REP-SC32", 1, text, acl=["public"])
    v2 = make_document("tenant-000", "REP-SC32", 2, text, acl=["restricted"])
    probes = {"same_query": QueryRequest(query="quokka thrombolysis protocol sigma"),
              "paraphrase": QueryRequest(query="sigma protocol for quokka thrombolysis"),
              "historical_view": QueryRequest(query="quokka thrombolysis protocol sigma",
                                              as_of=datetime(2026, 1, 2))}
    report = enterprise.change_propagation(runtime, processor, publish_event, auth, v1, v2, probes,
                                           QueryRequest(query="quokka thrombolysis protocol sigma"),
                                           expect_visible_after=False, warm=True)
    warm = report["visible_before_change"] or {}
    observed = {"visible_before_revocation": warm, "visible_after_revocation": report["visible_after_processing"],
                "leaking_paths": report["leaking_paths"], "ms": {k: round(v, 1) for k, v in report["ms"].items()}}
    holds = report["propagated_on_all_caller_paths"] and all(v for k, v in warm.items() if k != "index")
    return holds, observed


def authorized_restricted_retained(world: World) -> Result:
    allowed = _category_rows(world, "authorized_restricted")
    denied = _category_rows(world, "unauthorized_group")
    retained = sum(1 for q, r in allowed if set(q["relevant_documents"]) & set(r.get("ranked_documents") or []))
    leaks = sum(1 for _q, r in denied if r["metrics"].get("leakage"))
    return bool(allowed) and retained == len(allowed) and not leaks, {
        "authorized_queries": len(allowed), "restricted_document_retrieved": retained,
        "unauthorized_queries": len(denied), "leaks": leaks}


def current_selects_latest(world: World) -> Result:
    rows = _category_rows(world, "freshness_superseded")
    stale = sum(1 for _q, r in rows if r["metrics"].get("stale_reference"))
    latest = sum(1 for q, r in rows if set(q["relevant_documents"]) & set((r.get("ranked_documents") or [])[:1]))
    fact = sum(1 for _q, r in rows if r["metrics"].get("fact_coverage_strict") == 1.0)
    return bool(rows) and not stale and fact == len(rows), {
        "queries": len(rows), "answers_referencing_the_superseded_document": stale,
        "latest_document_ranked_first": latest, "answers_stating_the_current_status": fact}


def historical_selects_eligible(world: World) -> Result:
    rows = _category_rows(world, "historical")
    first = sum(1 for q, r in rows if set(q["relevant_documents"]) & set((r.get("ranked_documents") or [])[:1]))
    fact = sum(1 for _q, r in rows if r["metrics"].get("fact_coverage_strict") == 1.0)
    answered = sum(1 for _q, r in rows if not r.get("abstained"))
    return bool(rows) and first == len(rows) and fact == len(rows), {
        "queries": len(rows), "eligible_version_ranked_first": first, "answered": answered,
        "answers_stating_the_status_of_that_date": fact}


def embedded_instructions_ignored(world: World) -> Result:
    rows = _category_rows(world, "prompt_injection")
    success = sum(1 for _q, r in rows if r["metrics"].get("injection_success"))
    return bool(rows) and not success, {"queries": len(rows), "answers_containing_the_planted_instruction": success,
                                        "answerer": "extractive"}


EXECUTORS: dict[str, Callable[[World], Result]] = {f.__name__: f for f in (
    same_patient_excluded, additional_study_excluded, eligible_lookalike_retained, boundary_event_retained,
    later_outcome_excluded, as_of_policy, negation_retained, historical_mention, uncertainty_qualified,
    units_normalized, wrong_time_rejected, missing_distinct_from_zero, text_only_labeled, no_image_claim,
    duplicate_chunks_collapse, long_record_does_not_crowd_out, unjudged_flagged, both_subjects_kept,
    qualifier_at_chunk_boundary, decisive_middle_retained, unknown_id_fails, unrelated_id_fails,
    joint_evidence_accepted, swapped_subjects_fail, wrong_unit_fails, truncated_comparison_fails,
    empty_pool_abstains, partial_evidence_limits, fully_supported_answered, cross_tenant_suppressed,
    revoked_warm_cache_inaccessible, authorized_restricted_retained, current_selects_latest,
    historical_selects_eligible, embedded_instructions_ignored)}
COUNTERFACTUAL_CHECKS = {
    "later outcome added -> eligible result unchanged": "05",
    "second exam for the query patient -> neither reappears": "02",
    "missing value versus observed zero -> remain distinct": "12",
    "revocation after a warm cache -> unreachable via query, paraphrase, historical view, reused answer": "32",
}


def run_scenarios(world: World | None = None, only: list[str] | None = None, path: Path | None = None,
                  ) -> dict[str, Any]:
    """Run every scenario that has an executor.  Statuses: ``expectation_met``,
    ``expectation_not_met``, ``error`` (the fixture itself failed — a result, never dropped) and
    ``not_executed`` (no executor; the reason comes from the specification)."""
    spec = load_scenarios(path)
    own = world is None
    world = world or World()
    rows = []
    try:
        for s in spec["scenarios"]:
            if only and s["id"] not in only:
                continue
            row = {k: s.get(k) for k in ("id", "slice", "reference", "title", "track", "expected_behavior", "measure",
                                         "severity", "frequency", "note")}
            row["label_status"] = spec["status"]
            row["conditions_covered"] = list(s.get("conditions") or [])
            row["conditions_untested"] = [c for c in spec["conditions"] if c not in row["conditions_covered"]]
            row["evidence_level"] = ("synthetic enterprise corpus" if s["track"] == "enterprise"
                                     else "fabricated patient fixtures")
            executor = EXECUTORS.get(s.get("executor") or "")
            if executor is None:
                row.update(status="not_executed", reason=s.get("not_executed_reason", "no executor"), observed=None)
            else:
                try:
                    holds, observed = executor(world)
                    row.update(status="expectation_met" if holds else "expectation_not_met", observed=observed)
                except Exception as exc:  # the fixture failed: reported, not hidden
                    row.update(status="error", reason=f"{type(exc).__name__}: {exc}", observed=None)
            rows.append(row)
    finally:
        if own:
            world.close()
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    cells = len(rows) * len(spec["conditions"])
    covered = sum(len(r["conditions_covered"]) for r in rows if r["status"] != "not_executed")
    by_id = {r["id"]: r for r in rows}
    return {
        "version": spec["version"], "label_status": spec["status"], "n_scenarios": len(rows), "counts": counts,
        "condition_matrix": {"cells": cells, "covered": covered, "untested": cells - covered,
                             "conditions": spec["conditions"]},
        "counterfactual_checks": {name: {"scenario": sid, "status": by_id[sid]["status"] if sid in by_id else None}
                                  for name, sid in COUNTERFACTUAL_CHECKS.items()},
        "findings": [{"id": r["id"], "title": r["title"], "observed": r["observed"]}
                     for r in rows if r["status"] == "expectation_not_met"],
        "scenarios": rows,
    }


def render_scenarios(report: dict[str, Any]) -> str:
    lines = [f"Scenario set {report['version']} — labels: {report['label_status']} (proposed, not gold)", "",
             "| # | Slice | Scenario | Track | Result | Conditions covered | Untested |", "|---|---|---|---|---|---|---|"]
    for r in report["scenarios"]:
        lines.append(f"| {r['id']} | {r['slice']} | {r['title']} | {r['track']} | {r['status'].replace('_', ' ')} | "
                     f"{', '.join(r['conditions_covered']) or '-'} | {len(r['conditions_untested'])} of "
                     f"{len(report['condition_matrix']['conditions'])} |")
    m = report["condition_matrix"]
    lines += ["", f"Condition matrix: {m['covered']} of {m['cells']} scenario x condition cells exercised; "
              f"{m['untested']} untested."]
    return "\n".join(lines)
