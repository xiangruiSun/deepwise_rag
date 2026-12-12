# Evaluation design 02 — as built

This document maps every section of [evaluation_design_02.md](evaluation_design_02.md) to the code
that implements it, the command that runs it, the file it writes and its status.

Status words used below:

* **EXECUTED** — the code ran in this repository and its output is committed under
  [`experiments/evaluation_design_02/`](../experiments/evaluation_design_02/report.md).
* **TOOLING ONLY** — the code exists and is covered by tests on constructed inputs, but the package
  had nothing real to apply it to (no reviewer, no second generator, no time series).
* **NOT EXECUTED** — needs something that does not exist here (Elasticsearch, a neural or language
  model, the INSPECT data, PMC-Patients / MIMIC files, reviewers, a deployment). The reason and the
  tooling that would run it are given.

Read this first:

* Every number in the committed package was computed by the command shown in
  [ENVIRONMENT.md](../experiments/evaluation_design_02/ENVIRONMENT.md). Nothing was typed in.
* The patient track ran on **FABRICATED** patient fixtures (evidence level 1). The enterprise track ran
  on the **SYNTHETIC** enterprise corpus (evidence level 2). Neither says anything about clinical
  relevance, INSPECT, or real documents. The two tracks are never averaged.
* Labels, required facts, scenario expectations, challenge-set expectations and thresholds are
  **PROPOSED and UNREVIEWED**. No clinician, domain owner or product owner has looked at them.
  No reviewer label, reviewer agreement or signed decision exists anywhere in this repository.
* No language model and no neural model ran. Generation results are for the extractive generators.
* Both decisions are **Hold**, and both memos are unsigned.

## How to run it

```bash
make protocol-check        # metric dictionary, attribution challenge set, scenario specification
make protocol-scenarios    # the 36 proposed scenarios (STRICT=1 fails on an unmet expectation)
make protocol-report       # both tracks -> experiments/evaluation_design_02/  (QUICK=1: smoke run)
make protocol-select SUITE=smoke   # evidence-completeness check before model selection
make test-protocol         # tests of the protocol package only
make verify                # ruff, mypy, all hermetic tests, security gates, protocol-check
```

The same commands are `python -m app.cli protocol {check,scenarios,report,select,dictionary}` from
`backend/`. CI runs `protocol check` and `protocol scenarios` in the backend job, after the existing
lint, type and test steps, which are unchanged. The protocol tests in `backend/tests/protocol/` are
collected by the existing `pytest -m "not neural"` step.

Three optional packages decide whether three cross-checks run: `opentelemetry-sdk` (span export and
its privacy scan), `mlflow-skinny` (reconstruction of one failed comparison from the tracking store)
and `ir-measures` (independent metric check). They are optional extras of `backend/pyproject.toml`
and are **not** in the CI lock files. Without them each check reports NOT EXECUTED and the release
checklist's privacy row becomes "not measured". For the committed run they were installed locally;
the versions are in ENVIRONMENT.md.

## Section by section

Code is under `backend/app/evaluation/protocol/`; configuration is under
`configs/evaluation_design/`; outputs are under `experiments/evaluation_design_02/`.

### 1 · Two tracks and four evidence levels

| Design item | Code | Output | Status |
|---|---|---|---|
| Separate tracks, labels and scorecards | `evidence.Track`, `evidence.Scorecard` (refuses a measurement of the other track) | `scorecard_patient.md`, `scorecard_enterprise.md` | EXECUTED |
| Evidence level on every number | `evidence.EvidenceLevel`, `Measurement` | every scorecard row; `report.md` section 0 | EXECUTED |
| Level 1, fabricated patient fixtures | `patient_study.fabricated_context` | patient scorecard | EXECUTED (FABRICATED) |
| Level 2 as used here, synthetic enterprise corpus | `enterprise.synthetic_corpus` | enterprise scorecard | EXECUTED (SYNTHETIC) |
| PMC-Patients PPR, MIMIC-IV demo | — | `not_executed.md` | NOT EXECUTED: the datasets are not present here. The historical reports under `experiments/open_data/` are untouched and were not re-run |
| Authorized INSPECT with reviewer labels | — | `not_executed.md` | NOT EXECUTED: credentialed data and clinician reviewers |
| "Where do required facts disappear?" | `fact_tracking.fact_funnel` | `evidence_loss.md` | EXECUTED on both tracks |

### 2 · Product contract and observable evidence

| Design item | Code | Output | Status |
|---|---|---|---|
| Stage contract (ingestion … research task) | `evidence.STAGE_CONTRACT` | `report.md` section 0 | EXECUTED |
| Success over all assigned tasks, and separately for answerable and insufficient-evidence tasks | `evidence.task_success` | first rows of both scorecards | EXECUTED |
| Unverifiable tasks count against success | `evidence.TaskOutcome`, `patient_study.outcomes` | `unverifiable_trials` row | EXECUTED |
| A span per stage: scope, query representation, each search branch, fusion, aggregation, reranking, bundle selection, generation, validation, delivery | `trace.TraceRecorder`, `instrument.trace_patient_request`, `enterprise.record_traces` | `report.md` section 10; span files in `traces/` (git-ignored) | EXECUTED |
| OpenTelemetry GenAI conventions | `trace.export_to_otel`, `validation_gaps.otel_export_check` | `report.md` section 10 | EXECUTED when `opentelemetry-sdk` is installed (in-memory exporter, no collector) |
| Lineage through source snapshot and index version | `trace.RunManifest` | `run_manifest_*.json` | EXECUTED |
| Restricted evidence references; first loss identifiable | `trace.RestrictedEvidenceStore`, `trace.first_loss` | "Reconstructed example" in section 10, `rca_example.md` | EXECUTED |
| Text and identifiers stay inside the research environment | `trace.tokenize_identifiers`, `report.refuse_identifiers` | "Package export" row of section 10 | EXECUTED: a package file containing a record identifier is not written |

### 3 · Data-quality and leakage gate

| Design item | Code | Output | Status |
|---|---|---|---|
| Report-available task with a procedure-time cutoff | `data_quality.check_bundle_boundary` | `report.md` section 8, boundary row | EXECUTED |
| Pre-report task (impression hidden) | — | `not_executed.md` | NOT EXECUTED: needs its own benchmark; none exists |
| "Candidate must already exist by the query date" as a separate switch | `check_bundle_boundary(require_candidate_exists_by_query_date=…)` | section 8, "Separate switch" row | EXECUTED, reported, not enforced |
| Source ↔ canonical ↔ chunks ↔ index reconciliation, per index | `data_quality.reconcile`, `patient_study.data_quality_gate` | section 8 | EXECUTED; the source view is read from the source files, not from the registry |
| Duplicate joins, unit conversions, missingness, truncation, text extraction | `data_quality.unit_audit`, `missingness_by_modality`, `text_extraction_audit`, `retrieval_diagnosis.truncation_exposure` | section 8 | EXECUTED |
| Deletion propagation | `patient_study.deletion_propagation` | section 8 | EXECUTED on a separate small cohort |
| Sample accepted and rejected records | `data_quality.sample_records` | section 8 | EXECUTED |
| Orphan chunks per indexed chunk, invalid units per applicable measurement, stale versions per update | `reconcile`, `unit_audit`, `enterprise.propagation_suite` | sections 8 and 9 | EXECUTED |
| Authorization and cutoff verified at the bundle boundary, independently | `check_bundle_boundary` against `patient_registry_facts` | section 8 | EXECUTED |
| Four counterfactual checks | scenarios 05, 02, 12, 32 (`scenarios.COUNTERFACTUAL_CHECKS`) | section 8, `scenarios.md` | EXECUTED |
| Splits grouped by person; near-duplicate text across partitions; fit scope | `data_quality.split_leakage`, `near_duplicates_across_splits`, `fit_scope_check` | section 8 | EXECUTED |

### 4 · Benchmark with clinical review

| Design item | Code | Output | Status |
|---|---|---|---|
| Six query classes and guidance per class | `annotation.QUERY_CLASS_GUIDANCE` | `annotation_protocol.md` | EXECUTED (protocol text) |
| Pool depth 20 per system, deduplicated, budget from the union | `annotation.build_review_pool` | `annotation_protocol.md` section 3 | EXECUTED on fabricated data |
| Outside-pool sample with inclusion probabilities | `build_review_pool(eligible=…)` | same table | EXECUTED (the sample is drawn) |
| Blind-spot estimate | `annotation.blind_spot_estimate` | — | NOT EXECUTED: needs reviewer labels. TOOLING ONLY |
| System, score and rank hidden; provenance kept separately | two files in the restricted work directory | not in the package | EXECUTED |
| Case grade and evidence annotation (alternatives and joint sets) | `annotation.GRADE_ANCHORS`, `EvidenceAnnotation` | `annotation_protocol.md` | TOOLING ONLY |
| Two reviewers, exact agreement, weighted kappa, adjudication | `annotation.agreement_report`, `weighted_kappa`, `adjudicate_labels` | — | NOT EXECUTED: needs two trained clinician reviewers and an adjudicator. No label and no agreement number exists |
| Weak labels excluded from the reviewed primary estimate | `annotation.primary_labels` (a label without a declared source is not primary) | — | TOOLING ONLY |

### 5 · Retrieval diagnosis

| Design item | Code | Output | Status |
|---|---|---|---|
| BM25 versus dense | cells `bm25`, `dense_hashing` | `report.md` section 4 | EXECUTED with the hashing embedding, a lexical stand-in |
| MiniLM, E5, BGE, MedCPT | cells `dense_neural_*` | section 4 | NOT EXECUTED: torch and model weights are not installed. The existing suites in `configs/experiments/` run them (`make run-neural-experiments`) |
| Whole record versus sections versus parent–child | `truncation_exposure`; cell `dense_neural_chunked` | sections 4 and 8 | truncation exposure EXECUTED; the neural comparison NOT EXECUTED |
| Exact versus approximate neighbours | `retrieval_diagnosis.neighbour_overlap`; cell `approximate_knn` | section 4 | NOT EXECUTED: the in-process backend is exact; needs Elasticsearch. TOOLING ONLY |
| Union versus RRF versus normalized score fusion | cells `hybrid_rrf`, `hybrid_weighted_score`; `branch_contributions` | section 4 | EXECUTED |
| Best chunk versus capped aggregation | cells `hybrid_rrf_agg_*` | section 4 | EXECUTED |
| Reranking depths 20, 40, 80 | cells `hybrid_rrf_rerank_lexical_d{20,40,80}` | section 4 | EXECUTED with the lexical-overlap reranker; the cross-encoder cell is NOT EXECUTED |
| Text, structured EHR, images and combinations | `patient_study.modality_masking`, `retrieval_diagnosis.modality_analysis`, `missingness_confound` | section 4, masking table | EXECUTED; the image features are a toy histogram, so this exercises the machinery only |
| Complete-case and all-eligible analyses | `modality_analysis` | masking table | EXECUTED |
| Distinct cases and unique patients | `retrieval_diagnosis.distinct`, `patient_level`, `unit_audit` | section 4 | EXECUTED |
| nDCG@10 with gain 2^grade − 1; Precision@K over K slots; judged-pool recall; MRR@10; Success@K; judged coverage; returned count | `app.evaluation.retrieval_metrics` (unchanged), `judged_pool_summary` | section 4, both tables | EXECUTED |
| Zero-gain versus condensed; queries without positive judgments separate | `unjudged_policy_comparison` | section 4 | EXECUTED |
| ir-measures cross-check | `retrieval_diagnosis.cross_check_metrics` | "Metric cross-check" line | EXECUTED when `ir-measures` is installed; an internal reference implementation always runs |
| Elasticsearch rank evaluation | — | `not_executed.md` | NOT EXECUTED: needs Elasticsearch |

### 6 · Required facts from source to answer

| Design item | Code | Output | Status |
|---|---|---|---|
| Required facts, sufficient evidence sets, facts that must remain unknown | `fact_tracking.RequiredFact`, `patient_study.build_tasks` | `evidence_loss.md` | EXECUTED; the facts are derived from the generator's latent truth and are unreviewed |
| Five stages, fixed denominator and conditional survival | `fact_funnel` | `evidence_loss.md`, `report.md` section 3 | EXECUTED on both tracks |
| The design's 10 → 9 → 8 → 5 → 4 example | `tests/protocol/test_evidence_and_funnel.py` | test | EXECUTED as a test |
| Context policies at an equal budget | `fact_tracking.compare_context_policies`, `patient_study.context_policies` | `evidence_loss.md` | EXECUTED. Conflicting versions and cutoff violations are named as not measured in that table |
| Position of decisive evidence, then distractor volume | `fact_tracking.position_sweep`, `patient_study.position_and_distractors` | `evidence_loss.md` | EXECUTED for the extractive generator; NOT EXECUTED for an LLM |
| Three controlled replays, reported apart from the end-to-end result | `fact_tracking.replay_report`, `patient_study.replays` | `evidence_loss.md` | EXECUTED; the "reviewer" is a scripted stand-in that reads the latent truth, and the file says so |

### 7 · Statement-level grading

| Design item | Code | Output | Status |
|---|---|---|---|
| Historical metrics preserved | `app.evaluation.generation_metrics` is unchanged | — | unchanged |
| Propositions with subject, measurement, value, unit, time, polarity, uncertainty, source version | `attribution.split_claim`, `Proposition`, `check_proposition` | `report.md` section 5 | EXECUTED |
| The eight measures with their denominators | `attribution.audit_answer`, `aggregate_audits` | section 5 | EXECUTED |
| Pooled rates beside per-task means | `aggregate_audits` | section 5 | EXECUTED |
| Empty answers, parser failures, discarded endings | `AnswerAudit` | section 5 | EXECUTED |
| Insufficient-evidence tasks audited for unsupported assertions | `unsafe_answer` | section 5 | EXECUTED |
| Worked swap audit and the identical-number, different-unit companion | `configs/evaluation_design/attribution_challenge.yaml`, `challenge.run_attribution_challenge` | `attribution_challenge.md` | EXECUTED on FABRICATED records with proposed expectations |
| Raw versus delivered answer | replay `raw_vs_delivered` | `evidence_loss.md` | EXECUTED |
| Ragas faithfulness | — | `not_executed.md` | NOT EXECUTED: needs a language model |

### 8 · Judges and abstention

| Design item | Code | Output | Status |
|---|---|---|---|
| Deterministic checks for identity, units, time, membership | `judges.DeterministicJudge` | `report.md` section 6 | EXECUTED |
| Semantic grader | `judges.SemanticJudge` (interface), `judges.calibrate` | section 6 | NOT EXECUTED: no language model. A lexical-overlap judge is calibrated as a negative control |
| Calibration statements (negation flips, patient swaps, missing context, hedging, numeric distractors, terse answers) | `configs/evaluation_design/judge_calibration.yaml` | section 6 | EXECUTED against PROPOSED labels; not blinded and not independently labelled, because there is no reviewer |
| Reviewers resolve consequential uncertainty | `judges.route` | routing line of section 6 | EXECUTED as routing; nobody reviewed the queue |
| Answerable in corpus versus in context | `abstention.classify` | `risk_coverage.md` | EXECUTED |
| Partial answers only under an explicit policy | scenario 29 | `scenarios.md` | EXECUTED |
| Threshold sweep on validation, risk constraint, one held-out test | `abstention.risk_coverage_study` | `risk_coverage.md` | EXECUTED. No admissible operating point was found on validation, so the held-out test of a threshold was not spent |

### 9 · Enterprise corpus experiment

| Design item | Code | Output | Status |
|---|---|---|---|
| 13 original categories and the design's groups | `enterprise.CATEGORY_GROUPS` | `report.md` section 2 | EXECUTED |
| Paired 2 × 2 of routing and reranking | `enterprise.run_factorial`, `paired_study` | section 9 | EXECUTED |
| Identifier preservation, candidate recall, ranking, required-fact coverage, stale references, tokens, elapsed time | `paired_study` | `results.json` → `enterprise.paired_study` | EXECUTED |
| Current and historical requests separately | `paired_study` views | section 9 | EXECUTED |
| Change propagation, cold and warm caches, deletes, scope changes | `enterprise.propagation_suite` | section 9 | EXECUTED in one process with in-memory stores |
| Concurrent updates | `enterprise.concurrent_updates` | section 9 | EXECUTED for the ordering rule with one in-process worker; competing workers NOT EXECUTED |
| Result suppressed by the final validator still flagged | `raw_index_still_holds_removed_content` | section 9 | EXECUTED |
| Locust mixed load, saturation | `loadtest/locustfile_mixed.py`, `make loadtest-mixed` | — | NOT EXECUTED: needs a running API with PostgreSQL and Elasticsearch. Its request bodies are checked against the in-process API by `tests/corpus/test_loadtest_mixed_contract.py`, which measures no latency |

### 10 · Decision

| Design item | Code | Output | Status |
|---|---|---|---|
| Evidence-completeness check before ranking | `decision.completeness`, `missing_mandatory_evidence`, `guarded_selection`, `guarded_suite_selection` | `suite_selection_smoke.json`; "Assigned / evaluable / paired" in both memos | EXECUTED on the smoke suite of the SYNTHETIC cohort |
| Cluster-aware paired intervals | `decision.cluster_paired_bootstrap` | memos, section 9 | EXECUTED |
| Wins, ties, losses, concentration | `decision.win_tie_loss` | memos | EXECUTED |
| Untouched confirmation set | `casebook.CaseBook` | "Versioned cases" line of section 12 | NOT EXECUTED: none exists; the report says so |
| Minimum useful gain, slice tolerance, limits declared before the run | `configs/evaluation_design/protocol.yaml` | memos | EXECUTED; the values are proposed and unreviewed |
| Block / Hold / Advance table | `decision.decide` | memos | EXECUTED: Hold on both tracks |
| Sequencing advice for a new generator | `decision.sequencing_advice` | — | TOOLING ONLY: no generator candidate was compared |
| Existing final-test lock | `ExperimentRunner._guard_test_stage` (unchanged) | — | unchanged and still tested in `tests/integration/test_pipeline.py`. The protocol package does not use it: see "Limits" below |
| First review package | `review_package.build_review_package`, `report.write_package` | the whole output directory | EXECUTED; the memos are unsigned |

### 11 · Operating standard

| Design item | Code | Output | Status |
|---|---|---|---|
| Metric dictionary: owner, decision, numerator, denominator, unit, window, exclusions, version, uncertainty, action; no weighted total | `configs/evaluation_design/metric_dictionary.yaml`, `registry.validate_dictionary` | `metric_dictionary.md` | EXECUTED. Owners are roles; no person has accepted one |
| Inapplicable metrics marked | `applicable: false` entries | `metric_dictionary.md` | EXECUTED |
| Event contract, required fields, ambiguous joins, retries per logical operation | `trace.REQUIRED_FIELDS`, `telemetry_quality` | `report.md` section 10 | EXECUTED |
| Collection: validate, redact, record sampling decisions | `trace.collect` | section 10 | EXECUTED in-process. An OpenTelemetry Collector, Prometheus and Grafana are NOT EXECUTED |
| Frozen versions | `trace.RunManifest` (says whether the commit names the code that ran) | `run_manifest_*.json` | EXECUTED |
| Data controls: tokens, authorization and audit on each lookup, deletion propagation, retention by class, aggregate-only export | `RestrictedEvidenceStore`, `purge_evidence`, `tokenize_identifiers`, `data_controls` in `protocol.yaml` | section 10 | EXECUTED for tokenization and the export guard. Retention rules are declared and proposed; no store exists that could enforce them |
| Turn, conversation, session units | — | `not_executed.md` | not applicable: the product has no conversational surface. Request sequences exist only as scripted scenarios, and no abandonment is inferred |
| Operations measures | `trace.operations_summary` | section 10 | EXECUTED for single in-process requests; time to first token, queue depth, throughput, timeouts and cost are listed as not measured |
| Sufficiency decision: confusion matrix, prevalence, reliability bands | `judges.sufficiency_confusion`, `reliability_table` | `report.md` section 7 | EXECUTED |
| Order reversal, verbosity, version drift of a judge | `judges.perturbation_stability`, `monitoring.judge_drift` | section 6 | EXECUTED for the deterministic and lexical judges. Own-family preference and subgroup bias are NOT EXECUTED (no LLM judge) |
| Pairwise reviews | `judges.pairwise_review` | — | NOT EXECUTED: needs reviewers. TOOLING ONLY |
| Evaluation budget | `judges.evaluation_cost` | section 12, last line | EXECUTED: zero grader tokens, zero review minutes, measured replay seconds and storage; no cost per confirmed defect because no defect was independently confirmed |
| Versioned cases; benchmark, challenge set, protected confirmation set | `casebook.Case`, `CaseBook` | section 12 | EXECUTED for the 36 scenario cases (challenge set). No confirmation set exists |
| 36 scenarios crossed with five conditions | `configs/evaluation_design/scenarios.yaml`, `scenarios.run_scenarios` | `scenarios.md` | EXECUTED: 35 fixtures ran, 1 is not executed with its reason; untested cells of the matrix are counted |
| Sampling with inclusion probabilities and design weights | `monitoring.draw_sample`, `design_weighted_rate` | section 12 | EXECUTED on evaluation runs, not on traffic |
| Grading queue: expected, enqueued, completed, reviewed | `monitoring.GradingQueue` | section 12 | EXECUTED in-process; queue age and scoring delay are stated as not measured |
| Daily review | `monitoring.daily_review`, `wilson_interval` | section 12 | EXECUTED as a layout: the two stages of one run stand in for two days |
| Input, quality and system drift; within-slice deltas | `monitoring.drift_report`, `within_slice_deltas` | section 12 | EXECUTED between the two stages; seasonality, baseline variance and system drift are listed as not measured |
| Shadowing, randomized A/B study, canary | `monitoring.ExperimentPlan`, `allocation_balance`, `analyze_by_assigned_group` | section 12 | NOT EXECUTED: no deployment, no research users, no approval. The draft plan in `protocol.yaml` is refused as incomplete |
| Release checklist; a missing measure is insufficient evidence | `monitoring.release_checklist` | `release_checklist.md` | EXECUTED: verdict "insufficient evidence" |
| Decision memo fields | `decision.render_memo` | `decision_memo_*.md` | EXECUTED, unsigned |
| Rollback readiness, monitoring plan, owner signature | — | `release_checklist.md` | NOT EXECUTED: decisions of people; rows are "not measured" |
| Root-cause analysis, failure clusters | `monitoring.rca_template`, `cluster_failures`, `review_package.failure_clusters` | `rca_example.md`, section 12 | EXECUTED on one reconstructed fabricated failure. No failure was independently confirmed, so nothing entered a regression collection |

### 12 · Secondary roadmap

| Roadmap row | What exists | Status |
|---|---|---|
| OpenTelemetry and MLflow paths on synthetic cases; reconstruct one failed comparison; detect one deliberately missing event | `validation_gaps.otel_export_check`, `platform_otel_check`, `mlflow_reconstruction`, `missing_event_detection` | EXECUTED with the optional packages installed; missing-event detection always runs |
| Original queries versus constrained rewriting versus HyDE | `validation_gaps.rewriting_preservation`, cell `hybrid_rrf_rule_expansion`, `enterprise.rewriting_contrast` | rule-based expansion EXECUTED; LLM rewriting and HyDE NOT EXECUTED (no language model) |
| Cancellation, backpressure, redelivery, cache invalidation under concurrent updates | existing tests in `backend/tests/corpus/`; `enterprise.concurrent_updates`, scenario 32 | code paths EXECUTED in process; realistic mixed load NOT EXECUTED |
| Evidence position, answer length and truncation under equal budgets | `patient_study.position_and_distractors`, `context_policies` | EXECUTED for the extractive generator; prompt and decoding versions do not apply to it; an LLM is NOT EXECUTED |
| Session-scoped comparison state | — | not applicable: the product keeps no state between requests |
| Bounded agent workflow with an independent semantic reviewer | — | NOT EXECUTED: conditional in the design; there is no agent and no semantic reviewer |

## Limits of this implementation

* **The fabricated held-out stage is not a protected confirmation set.** It is regenerated from a
  seed on every run. It is used on every run as the second monitoring window and for the held-out
  task-success line. The only thing reserved for it is the abstention threshold, which is tested on it
  at most once per run and only when validation produced an admissible point. For real data the
  repository's existing lock (`TEST_EVALUATION_LOCK.json`, written by `run-experiment --final-test`)
  remains the mechanism; the protocol package neither uses nor bypasses it.
* **The "reviewer" in the replays is scripted.** Reviewer-selected cases and the reviewer-built bundle
  are derived from the generator's latent truth.
* **The 22 challenge statements were labelled by the author of the tooling.** "22 of 22 as proposed"
  means the audit behaves as its author specified, not that a reviewer agreed.
* **The reranker that ran is lexical overlap, not a cross-encoder.**
* **Latencies are single in-process requests on one machine.** They are not a load test.
* **Source age of delivered evidence is not implemented.** Timestamps of fabricated and synthetic
  records are invented.

## Findings about the existing system

The package lists them in `report.md` section 15, each with its evidence level. None was changed in
product code; they are for the owner to decide. In short:

* Document-level fusion keys on a per-index document id, so a passage found by both search branches
  is not merged (`document_fusion_identity` in `results.json`).
* The historical numeric-accuracy check scores an answer that swaps the values of two patients, or
  states a wrong unit, as fully correct.
* The historical selection policy treats a safety gate that was never measured like a passed gate.
  `make protocol-select` shows the difference and writes nothing.
* The extractive patient generator states hedged findings definitively and presents a historical
  mention as current (scenarios 08 and 09); a record dated after an explicit as-of time reaches the
  delivered bundle (scenario 06).
* Enterprise answers to historical questions do not state the status of that date (scenario 35).
* The historical corpus fact-coverage measure is a substring test.
