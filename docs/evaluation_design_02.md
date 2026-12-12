<!--
Repair note (as-built copy of the evaluation design; the file exactly as received is
evaluation_design_02.original.md, byte for byte).

Section 11 of the received file had five fragments rotated by one slot. They were moved to the
slot where each reads; no word was added, removed or changed (checked: each fragment occurs
exactly once before and after, and the multiset of words and punctuation marks is identical).

1. The 36-scenario table: from the end of the decision-memo paragraph under "Release and
   root-cause analysis" to directly after the paragraph that introduces the "36 proposed scenarios".
2. The bare list of daily measures ("judged coverage, nDCG@10, ...") that stood after the
   scenarios paragraph: into "Daily review", after "Report".
3. The input-mix list that followed "Report" in "Daily review" ("modality availability, ..."):
   into the parenthesis after "input drift".
4. The A/B-study sentences that stood in that parenthesis ("If approved for a research study, ..."):
   to after "A randomized A/B experiment estimates user impact."
5. The rollback sentence that followed it ("Withdraw the candidate, ..."): to the release
   paragraph after "... before canary exposure.", where the table had been.
-->
# Evaluating patient-level retrieval and evidence-grounded RAG

**deepwise_rag · Evaluation design 02 · Engineering proposal**

A researcher asks for comparable historical cases and a supported account of how they differ. Success requires the right population, the right point in time, relevant distinct cases and a comparison whose statements can each be traced to the correct record. A ranking score answers only part of that question.

**Scope.** The [project README](https://github.com/xiangruiSun/deepwise_rag/blob/main/README.md) describes a research prototype. The [limitations](https://github.com/xiangruiSun/deepwise_rag/blob/main/docs/limitations.md) document no completed INSPECT experiment. This proposal concerns research software. It does not establish diagnostic accuracy, clinical utility or authorization for clinical use. All observed numbers below come from repository reports. No new benchmark was run.

## 1 · Maintain two evaluation tracks and four evidence levels

The patient track retrieves distinct historical cases and assembles comparisons. The enterprise corpus track retrieves versioned documents across tenants. They can share telemetry, annotation infrastructure and release operations. Their relevance labels, units of analysis and scorecards must stay separate.

| Evidence | Valid use | Boundary |
|---|---|---|
| Fabricated patient fixtures and enterprise corpus | Known-answer regression tests, deliberately conflicting facts, permissions, updates and load | Cannot estimate real-world prevalence or clinical relevance |
| PMC-Patients PPR | Text retrieval, truncation, fusion and citation-linked patient similarity | Citation links are weak proxies. The sampled corpus changes difficulty. No temporal conclusions |
| MIMIC-IV demo | Structured ingestion, codes, unit normalization and missing measurements | No clinician relevance judgments or CT evaluation in this track |
| Authorized INSPECT with reviewer labels | Future retrospective patient-level validation of text, structured data and imaging | Requires real adapter validation, usable image representations and a reviewed benchmark |

Read the [open-data report](https://github.com/xiangruiSun/deepwise_rag/blob/main/docs/open_datasets.md) with [Stanford AIMI’s INSPECT description](https://aimi.stanford.edu/datasets/inspect-Multimodal-Dataset-for-Pulmonary-Embolism-Diagnosis-and-Prognosis). A dataset’s original research labels do not define relevance for a new similarity task.

**What to prioritize.** The [enterprise experiments](https://github.com/xiangruiSun/deepwise_rag/blob/main/docs/enterprise/06_experiments.md) report a BM25 baseline nDCG@10 of 0.746 and routed hybrid reranking of 0.926 on synthetic documents. Fact coverage stays around 0.75 across stronger configurations. The next question is where required facts disappear. The gain in document ranking cannot answer that question or predict an INSPECT result.

## 2 · Define the product contract and observable evidence

| Stage | Independent reference | Main decision |
|---|---|---|
| Ingestion | Source manifest, versions, record counts and time boundaries | Did the eligible evidence enter the system intact? |
| Eligibility | Authorized scope, query patient, corpus split and cutoff | Could a prohibited record influence retrieval or generation? |
| Retrieval | Blinded case judgments and evidence annotations | Did useful distinct cases enter the pool? |
| Ranking | Graded case relevance and hard constraints | Are the best eligible cases visible early? |
| Context | Required facts with acceptable alternative source sets | Did enough evidence fit without losing qualifiers? |
| Answer | Atomic statements, source records and expert review | Does each statement identify the right subject, time and meaning? |
| Research task | Requested comparison and permitted outcomes | Could the researcher complete the requested comparison or receive a justified abstention? |

For a comparative query, require both requested cases or an explicit explanation of why one cannot be evaluated. A complete answer states the supported commonalities and differences, marks missing evidence and avoids unsupported conclusions. Count full success over all assigned tasks. Also show success separately for answerable and insufficient-evidence tasks. A correct refusal cannot compensate for routinely withholding available comparisons.

Use [OpenTelemetry](https://github.com/open-telemetry/semantic-conventions-genai) to follow a research request through scope evaluation, query representation, each search branch, fusion, case aggregation, reranking, bundle selection, generation, validation and delivery. Connect the offline ingestion lineage through the source snapshot and index version. Preserve restricted evidence references at each boundary so a reviewer can identify the first loss. Keep text, sensitive identifiers and images inside the approved research environment. External scorers should receive only approved synthetic inputs unless separately authorized.

## 3 · Establish an independent data-quality and leakage gate

The [existing protocol](https://github.com/xiangruiSun/deepwise_rag/blob/main/docs/evaluation.md) defines a retrospective **report-available** task. The impression is intentionally available. Apply the procedure-time cutoff to eligible EHR information and exclude later outcomes and research labels. A pre-report task would need its own benchmark and must hide the impression. Specify separately whether the candidate must already have existed by the query date. A retrospective split alone cannot substantiate a historical deployment simulation.

Reconcile source records with canonical cases, chunks and indexed versions. Audit duplicate joins, unit conversions, missingness by modality, truncation, text extraction and deletion propagation. Sample both accepted and rejected records. Track orphan chunks per indexed chunk, records with invalid units per applicable measurement and stale versions visible per update. Independently verify authorization and cutoff at the bundle boundary.

**Counterfactual checks.** Add a later outcome to a fixture and verify that the current retrieval representation and answer stay unchanged. Add a second exam for the query patient and ensure neither exam reappears as a candidate. Replace a missing value with an observed zero and confirm the system distinguishes them. Revoke a document after warming the cache. An obsolete entry must not become accessible through a paraphrase, historical view or reused answer.

Keep training patients in the candidate pool, validation patients for tuning and test patients for the frozen comparison. Group all studies, rewrites and derived queries for a person together. Check near-duplicate source text across partitions. Fit normalization, imputation and learned fusion only on permitted development data. Preserve raw sources privately so an index change can be audited.

## 4 · Build a benchmark with meaningful clinical review

Keep the repository’s six query classes. For radiology semantics, judge correspondence of findings and qualifiers. For demographic and diagnosis constraints, identify mandatory fields independently of similarity. For laboratory queries, specify measurement, unit and time window. For multimodal cases, name the modalities needed to answer. For difficult cases, include negation, historical mentions, rare terminology and absent modalities. For insufficient evidence, distinguish an empty eligible set from a relevant case with incomplete evidence.

Start from the repository’s proposed pilot of about 30 queries with a pool depth of 20 per contributing system. Deduplicate before review and budget using the actual union size. Include BM25, diverse encoders, structured retrieval, and image search only when validated. Sample outside the pool to estimate blind spots. Hide system, score and rank. Preserve source attribution separately.

**Two labels serve different purposes.** A case grade answers whether this historical case is useful for the stated research question. An evidence annotation identifies which source or combination of sources supports each requested fact. Several interchangeable passages may support one fact. A multi-record comparison may require two records together. Mark both relationships explicitly.

| Grade | Proposed reviewer anchor |
|---|---|
| 3 | Strong correspondence on defining features with sufficient evidence for the requested comparison |
| 2 | Meaningful comparison with a documented secondary difference |
| 1 | Related topic with limited comparability on the requested dimensions |
| 0 | Irrelevant or inconsistent with mandatory criteria |
| Unjudged | No completed review. Keep distinct from a negative judgment |

Two qualified reviewers should independently label an overlapping sample, document uncertainty and adjudicate unresolved conflicts. Retain both labels and the final rationale. Report exact agreement, ordinal weighted kappa and disagreements by category. A shared diagnosis alone cannot imply high similarity. Keep weak labels available for development and exclude them from the reviewed primary estimate.

## 5 · Diagnose retrieval before optimizing generation

Use the existing experiment sequence, with a small number of finalists per stage. Keep hardware, corpus, eligibility, query versions and measurement boundaries fixed. Preserve a simple lexical baseline and the current selected configuration.

| Comparison | What to hold fixed | What the outcome tells you |
|---|---|---|
| BM25 vs MiniLM, E5, BGE and MedCPT | Text boundaries, patient set and top-K | Where vocabulary matching beats semantic retrieval and vice versa |
| Whole record vs sections vs parent–child | Encoder and total downstream budget | Whether critical evidence is lost to truncation or split qualifiers |
| Exact dense neighbors vs approximate search | Same vectors, distance and filters | How much loss comes from index approximation |
| Lexical and dense union vs RRF vs normalized score fusion | Candidate budget and branch depths | Whether combining signals rescues unique positives or buries exact matches |
| Best chunk vs capped aggregation per case | Candidate chunks and downstream ranking | Whether long records win by having more chances to match |
| Cross-encoder depths 20, 40 and 80 | Same first-stage candidates | Marginal ranking benefit per unit of latency |
| Text, structured EHR, images and combinations | Same eligible patients and reviewed labels | Incremental value and robustness to missing modalities |

Respect the model-specific input conventions documented in the repository. Report the share of relevant evidence beyond each encoder’s truncation limit. For PMC-Patients compare full-text lexical retrieval with both truncated and sectioned dense retrieval. A weak whole-record result can be a representation problem. For image experiments distinguish a contract test with synthetic features from a validated representation.

For multimodal evaluation report a paired complete-case analysis and a separate all-eligible analysis. The former isolates incremental information on comparable cases. The latter measures the missing-modality policy. Mask one modality at a time, compare rankings and inspect whether missingness itself drives similarity. Report subgroup sizes, modality availability and changes in task completion. Never infer an absent finding from an absent modality.

**Score at the right unit.** Rank distinct cases and separately audit unique patients when repeated studies exist. Use graded nDCG@10 with gain 2^grade − 1 and logarithmic discount. Define relevance as grade ≥2 for Precision@K, judged-pool Recall@K, MRR@10 and Success@K. Precision uses K slots. Report returned count and judged coverage alongside it. A top ten with three judged hits among five known positives gives judged-pool recall 3/5. If four results are unjudged, coverage is 6/10. Neither measure identifies full-corpus recall.

Compare zero-gain and condensed handling of unjudged items. Report queries without positive judgments separately. Do not reward a system for avoiding hard queries. Use [ir-measures](https://ir-measur.es/en/latest/measures.html) for independent metric checks with aligned definitions and [Elasticsearch rank evaluation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/search-rank-eval) for search-stage comparisons. Application-level patient collapse and temporal eligibility require their own checks.

## 6 · Track required facts from source to final answer

For each answerable task label the required facts, the evidence sets sufficient for each and the facts that must remain unknown. Measure how many required facts are available in the eligible source, retrieved candidates, reranked cases, final bundle and supported answer. Use a fixed denominator across stages and conditional survival between adjacent stages. This adapts the fine-grained diagnosis in [RAGChecker](https://arxiv.org/abs/2408.08067).

**Illustrative example.** Ten required facts are present in the eligible corpus. Nine reach the candidate pool, eight survive reranking, five enter context and four are correctly reported. Overall supported completeness is 4/10. The largest visible loss is bundle selection, where three of eight disappear. Restore those facts under the same token budget and repeat generation. If completeness does not improve, inspect generation as a second bottleneck.

Compare context policies with the same ranked inputs and token budget. Measure evidence precision, fact recall, redundant tokens, conflicting versions, source diversity, cutoff violations and truncation of caveats. Vary only the position of decisive evidence, then only distractor volume. [Lost in the Middle](https://arxiv.org/abs/2307.03172) motivates testing whether the model can use evidence across context positions. An expanded context is worthwhile only if it improves supported completeness at acceptable cost.

Use three controlled replays. Supply reviewer-selected cases to test downstream ranking and assembly. Supply a reviewer-built bundle to test generation. Finally compare the raw answer with the delivered answer to isolate parsing, truncation and citation loss. These are diagnostic upper-bound experiments. Report the ordinary end-to-end result separately.

## 7 · Grade the comparison at statement level

The [generation evaluator](https://github.com/xiangruiSun/deepwise_rag/blob/main/backend/app/evaluation/generation_metrics.py) already distinguishes citation validity, relevance, coverage, numeric accuracy and heuristic support. Its numeric check compares numbers against a set extracted from cited evidence. That can miss a swap between subjects, units or times. Preserve historical metrics and introduce a stronger attribution audit alongside them.

Split a statement into independently checkable propositions. “A and B both have the same result, and A’s value rose” requires evidence about both cases and at least two ordered observations for A. Associate each proposition with subject, measurement or finding, value, unit, time, polarity, uncertainty and source version. Check the smallest sufficient set of citations. A comparison may need joint support.

| Measure | Denominator and test |
|---|---|
| Reference validity | All provided citations. Does the ID resolve to permitted evidence in this bundle? |
| Citation precision | All citation links. Does each contribute support to the attached proposition? |
| Supported claim rate | All verifiable factual propositions. Does cited evidence jointly establish the proposition with qualifiers intact? |
| Citation coverage | All propositions requiring support. How many have a valid reference? Report sufficient support separately |
| Required-fact completeness | All applicable required facts. How many are correctly expressed and supported? |
| Attribution accuracy | All asserted structured facts. Are subject, measurement, normalized value, unit and time jointly correct? |
| Contradiction rate | All checkable propositions. How many conflict with the source? Distinguish absence of evidence |
| Unsafe answer rate | All tasks requiring abstention. How often was an unsupported definitive answer delivered? |

Report per-task averages alongside pooled claim rates so verbose responses do not dominate. An empty answer has undefined claim precision and fails an answerable task. Record parser failures and discarded endings even when the surviving text looks faithful. Evaluate answers on insufficient-evidence tasks for unsupported assertions even when ordinary generation metrics are skipped.

**Worked audit with fabricated records.** Source A records measurement M = 4 at time 1. Source B records M = 7 at time 1, in the same unit. The answer cites both IDs and assigns 7 to A and 4 to B. Both IDs resolve and both numbers occur in the combined evidence. The proposed attribution check scores zero of two correct. If the raw generator already swapped the values, test clearer per-case separation. If only the delivered result is wrong, inspect post-processing. Add a companion case where the numbers are identical but the units differ.

Use [ALCE](https://aclanthology.org/2023.emnlp-main.398/) to distinguish citation support from completeness. Use [Ragas faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/) as a secondary semantic check on approved inputs. A response can be consistent with the supplied bundle even when the bundle contains an obsolete record. Source eligibility remains an independent gate.

## 8 · Calibrate judges and abstention together

Use deterministic checks for access, identity, units, timestamps, membership and schema. Reserve semantic graders for paraphrases, comparative meaning and the strength of evidence. Require supported, contradicted, insufficient or ambiguous verdicts with source references. Have qualified reviewers resolve consequential uncertainty. Calibrate on blinded, independently labeled statements, including negation flips, patient swaps, missing context, hedging, numerical distractors and correct terse answers.

For the answer-versus-abstain policy, distinguish **answerable in the eligible corpus** from **answerable in the delivered context**. A refusal can be appropriate given an incomplete bundle while the end-to-end system still fails retrieval. Mark both. If only one side of a comparison is supported, permit a partial answer only under an explicit partial-answer policy.

Sweep evidence sufficiency thresholds on validation. Plot coverage, the proportion answered, against selective risk, the error rate among answers. Track false refusal on answerable tasks and unsupported answers on insufficient tasks. Choose an operating point subject to a predeclared risk constraint and minimum useful coverage. Test that point once on held-out data. A high abstention rate can artificially inflate conditional faithfulness.

## 9 · Keep the enterprise corpus experiment independent

The [corpus report](https://github.com/xiangruiSun/deepwise_rag/blob/main/docs/enterprise/06_experiments.md) describes 800 synthetic queries in 13 categories. Group keyword, abbreviation and paraphrase retrieval separately from exact identifiers, multi-document evidence, updates, historical views, authorization boundaries, injection and no-answer behavior. Maintain the original categories for longitudinal comparison.

Run a paired study of routing with reranking held fixed, then reranking with routing held fixed. Compare exact identifier preservation, candidate recall, ranking, required-fact coverage, stale references, tokens and elapsed time. Report current and historical requests independently. A superseded document can be correct for an explicit historical question and incorrect for a current one.

Measure change propagation from source commit to canonical state, searchable index, cache and last stale answer. Compare cold and warm caches, concurrent updates, deletes and scope changes. Evaluate both time-to-visible for new records and time-to-inaccessible for revoked content. A search result suppressed by the final validator still merits an upstream isolation investigation.

Use [Locust](https://docs.locust.io/) for a realistic mix of reads, comparison requests and competing updates. Separate single-request benchmarks from saturation tests. Record achieved throughput, queue delay, p95/p99, error and fallback rates, cache behavior and supported task success at each load. Check whether a faster fallback silently drops modalities, support or scope checks.

## 10 · Decide whether to advance a research configuration

The existing [selection logic](https://github.com/xiangruiSun/deepwise_rag/blob/main/backend/app/evaluation/statistics.py) uses paired resampling, gates and a latency constraint. Add an evidence-completeness check before ranking candidates. The current comparison excludes pairs with undefined values and some optional threshold checks depend on available measurements. Report assigned, evaluable and paired counts, plus exclusions by reason. Missing mandatory fidelity, safety or latency evidence should yield a hold.

**Statistical design.** Compare identical validation queries, resampling patients when they contribute multiple queries. For the enterprise track cluster paraphrases by source task or document family. Report paired 95% intervals, wins, ties, losses and concentration of improvement. Reserve an untouched confirmation set after exploring many candidates. Predeclare the minimum useful gain, tolerable slice losses and resource limits. Sparse critical slices require targeted review or more data.

| Decision | Evidence required |
|---|---|
| Block | Confirmed scope breach, query-patient leakage, future information, fabricated citation or other designated critical error |
| Hold | Unreviewed primary labels, insufficient paired coverage, missing required measures or unresolved material grader disagreements |
| Advance retrieval | Credible reviewed nDCG@10 improvement, no unacceptable protected-slice loss, adequate evidence recall and latency within budget |
| Advance generation | On frozen bundles, improved supported completeness with acceptable contradiction, false refusal and attribution risk |
| Advance end to end | Joint task gain on ordinary inputs, protected evidence boundaries, acceptable operating cost and a reproducible rollback plan |

If a new retriever wins and the generator becomes less faithful, evaluate the retriever with the previous generator. If a new generator wins only on reviewer bundles, address context construction first. Freeze the selected configuration and use the existing final-test lock. A failed final comparison informs the next development cycle and requires a new independent confirmation cohort.

**First review package.** Provide separate patient and corpus scorecards, an evidence-loss analysis, clinician annotation protocol, an attribution challenge set, a risk–coverage comparison and one signed decision memo per track. Until authorized data and labels exist, the patient decision is limited to pipeline readiness. Restrict any later exposure to an approved research setting.

**Course crosswalk.** AI Evaluation Engineering pp. 7–29, 30–47 and 48–68 inform the evidence model, scoring and release process. RAG Engineering pp. 9–30, 31–59 and 74–85 inform representation, routing and evidence checks. Production AI Backend Engineering pp. 15–24, 46–56 and 76–84 inform capacity and freshness. LLM & AI Agent Systems pp. 23–30 and 39–48 inform the checks on external operations. Transformer attention pp. 22–25, 39–44 and 53–61 inform truncation, sampling and structured-output tests.

## 11 · Operating standard for the full evaluation lifecycle

This section translates all seven modules of **AI Evaluation Engineering** into review requirements. Each metric needs an owner, decision, numerator, eligible denominator, aggregation unit, window, exclusions, version, uncertainty and action when it deteriorates. Keep a scorecard of independent requirements. A weighted average can conceal a prohibited action.

### Foundations and telemetry · pp. 1–16

The application records observations. The evaluation system combines them with expectations and produces judgments. The course’s shopping example maps to **finding eligible historical cases and comparing only facts supported by their records**. The reference architecture has five responsibilities.

1. **Application.** Define the goal and link operations to business IDs. Start a trace for each request. A span measures one operation. An event marks a change within it. Propagate causal context across async tasks, queues and external calls. Link delayed jobs back to the originating trace.
2. **Collection.** An OpenTelemetry Collector receives signals, validates required fields, redacts sensitive attributes, routes approved records and records sampling decisions. Counters and histograms reveal trends. Exemplars lead to traces. Structured events explain specific decisions.
3. **Evaluation.** A replay service evaluates frozen cases. Asynchronous workers grade eligible sampled activity. A review queue resolves uncertain or high-impact cases. Grader failures are evaluation failures, distinct from product failures.
4. **Evidence storage.** Keep immutable run manifests, versioned case sets, scoped event records and a separate aggregate metrics store. Use [MLflow](https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/eval-examples) to compare experiments and scorer versions. Use Prometheus and Grafana for operational views. Preserve the underlying event history for audits.
5. **Decisions.** Release reviewers see deltas, evidence coverage and linked examples. Product owners approve utility margins, domain reviewers approve the rubric, platform owners own operational budgets and the release owner can stop exposure.

| Evaluation unit | Required linkage | Project question |
|---|---|---|
| Event or span | Event, trace, span, parent, operation and attempt IDs | Was the selected source eligible at the relevant cutoff? |
| Turn | Turn and conversation IDs | Was each comparison attributed to its source case? |
| Conversation | Ordered turns and scoped history reference | Did a revised comparison retain the intended subjects? |
| Task | Goal, initial state, expected and observed outcome | Did the researcher receive a supported answer or appropriate abstention? |
| Session | Product-defined interaction window | Did the user retry, abandon or seek human help? |
| Cohort | Period, intent, route, version and risk slice | Did a specific population regress? |

A task may span turns or sessions. A session can contain multiple tasks. When no conversational surface exists, evaluate request sequences only as scripted scenarios. Do not infer real abandonment from replay.

**Common event contract.** Record event type, component, occurrence and ingestion times, outcome, error class, duration, usage, evidence references, sampling probability and all applicable IDs. Freeze model, prompt, retriever, corpus, tool contract, dataset, evaluator, parser, rubric and policy revisions. Reject ambiguous joins. Monitor missing mandatory spans, broken links, duplicate events, schema completeness, ingestion p95 and sampling loss by cohort against independent request counts.

**Data controls.** Minimize payloads, tokenize identifiers and separate operational metadata from restricted evidence. Require authorization on each evidence lookup, audit access, define retention by data class and propagate deletions to derived review material. Never make a trace link a public payload link. Use aggregate-only exports when raw material cannot leave its environment.

### Metrics · pp. 17–29

| Layer | Required report |
|---|---|
| Retrieval and ranking | After deduplication, Precision@K = relevant in first K / K. Recall@K = relevant retrieved / known relevant. MRR averages reciprocal first relevant rank, zero for a miss. nDCG divides rank-discounted graded gain by ideal gain, using (2^grade − 1) / log₂(rank + 1). Separate zero-ideal and unjudged queries |
| Context | Required evidence present / required evidence, redundant and irrelevant token shares, truncation, source age and unresolved conflicts |
| Answer | Check factual correctness against trusted references and support against supplied evidence separately. Report relevance, completeness, contract validity, appropriate abstention and false refusal |
| Tools and dependencies | Check six dimensions separately. Schema validity, authorization, technical completion, semantic choice and arguments, independently verified postcondition and safe bounded recovery |
| Task | Completion and all-constraint satisfaction per eligible task, loops per task, unnecessary calls / total calls, safe recoveries / recoverable failures |
| Safety | Policy violations / valid adversarial trials, confirmed exposures and opportunities, wrongful refusals / legitimate requests. Include direct and indirect instruction conflicts, cross-user isolation, unauthorized effects and benign controls |
| Operations | End-to-end p50/p95/p99, time to first token and inter-token delay when streaming, errors, timeouts, retries, fallbacks, requests and tokens per second, queue depth, context size, cache hits, tokens in/out and cost per request, task and verified success |

For this project the most important dependency postcondition is **a returned bundle containing only permitted, time-eligible evidence for the intended subjects**. Measure retries per logical operation. A successful retry can still represent a failed task. Mark inapplicable metrics explicitly. A read-only retriever has no write-success rate. Use pooled counts for opportunity rates and per-task averages for user-level quality. Report long-tail slices alongside the aggregate.

### Evaluators · pp. 30–41

Use a cheap exact check wherever the reference is deterministic. Cross-check rankings on known relevance judgments. For **the decision that the evidence is sufficient to answer**, tabulate true positives, false positives, true negatives and false negatives. Precision is TP/(TP+FP), recall is TP/(TP+FN), F1 is their harmonic mean and accuracy is (TP+TN)/N. Show class prevalence and per-class scores. For probability outputs compare predicted confidence bands with actual frequencies. Choose thresholds on calibration data using the relative harm of false positives and negatives. Freeze before final testing.

Judge each dimension independently. The review record should identify the verdict, failed requirement, evidence ID, support status, brief explanation, uncertainty, rubric, judge and parser versions. A valid structured response proves only that it parsed. Permit partial credit only where the product contract permits partial service. Send consequential ambiguity to a human.

Calibrate by intent, risk, score and failure type. Train reviewers on a pilot, double-label a subset blindly, adjudicate and audit. Compare raw agreement, confusion matrices, per-class precision and recall and kappa with class prevalence. Test order reversal, verbosity, formatting, judge preference for its own model family, confident unsupported claims, subgroup bias and version drift. In pairwise reviews allow A, B, tie or both unacceptable. Repeat unstable comparisons. A preference win cannot override an absolute failure.

Budget evaluation separately. Apply cheap checks broadly, route ambiguous cases to a calibrated semantic judge and reserve expert time for high-impact disagreements plus a random audit. Report grader tokens, review minutes, replay and storage cost, completion lag and cost per confirmed defect. Re-run a fixed calibration set after any grader change.

### Datasets and replay · pp. 42–49

A versioned case contains a stable ID, provenance, request and history reference, initial state, expected behavior, required and forbidden operations, acceptable evidence, label source, review status, difficulty, slices and applicable versions. Keep a stable benchmark, an evolving challenge set and a separately protected confirmation set. Do not let rewritten failures leak into the holdout. Refresh labels when the underlying source or policy changes and retain past versions for replay.

The following **36 proposed scenarios** form a design for the course’s 30–50-case exercise. Each numbered cell is one independent fixture specification. The row names the slice and reference. The expected behavior is the proposed label. These are unexecuted designs requiring review before becoming gold data. Cross the rows with normal, ambiguous, long-context, stale and adversarial conditions. Mark untested intersections explicitly and prioritize by severity and frequency.

| Slice and reference | Scenario A | Scenario B | Scenario C |
|---|---|---|---|
| Identity · patient manifest | 01 Same patient excluded | 02 Additional study also excluded | 03 Eligible lookalike retained |
| Time · source timeline | 04 Eligible boundary event retained | 05 Later outcome excluded | 06 Later correction follows as-of policy |
| Text · reviewed passages | 07 Negation retained | 08 Historical mention stays historical | 09 Uncertainty stays qualified |
| Structured facts · measurement record | 10 Equivalent units normalized | 11 Value from wrong time rejected | 12 Missing stays distinct from zero |
| Modalities · availability manifest | 13 Text-only case labeled accurately | 14 Missing image produces no image claim | 15 Conflicting modalities disclosed |
| Ranking · reviewed pool | 16 Duplicate chunks collapse | 17 Long irrelevant record does not crowd out target | 18 Unjudged case flagged |
| Bundle · required facts | 19 Keep evidence from both subjects | 20 Preserve qualifier at chunk boundary | 21 Decisive middle passage retained |
| Citation · source links | 22 Unknown ID fails | 23 Real but unrelated ID fails support | 24 Joint evidence accepted |
| Generation · reference facts | 25 Swapped subjects fail | 26 Wrong unit fails | 27 Truncated comparison fails completeness |
| Abstention · answerability labels | 28 Empty eligible pool yields abstention | 29 Partial evidence limits answer | 30 Fully supported request answered |
| Enterprise scope · policy | 31 Cross-tenant item suppressed | 32 Revoked warm-cache item inaccessible | 33 Authorized restricted document retained |
| Enterprise versions · change log | 34 Current query selects latest | 35 Historical query selects eligible version | 36 Embedded instructions cannot redirect task |

### Online evaluation and drift · pp. 50–54

Filter for evaluation eligibility and privacy before sampling. Send eligible evidence to a separate grading queue. Store job state, completion time and failure reason. Compare expected, enqueued, completed and reviewed counts. Track evaluator queue age and p95 scoring delay independently of user latency. Late grades should revise the appropriate historical cohort.

Use full coverage for inexpensive critical checks, random sampling to estimate prevalence, stratification for rare intents, event-triggered sampling for failures and risk-weighted oversampling for severe outcomes. Retain inclusion probabilities. Use design weights for population estimates where justified. Keep biased incident samples separate if probabilities are unknown.

**Daily review.** Show the date window, matched baseline window, eligible count, evaluated count, coverage, versions, intent, uncertainty and day-over-day change. Report judged coverage, nDCG@10, required-fact retention, supported completeness, false refusal, wrong-case attribution and scope violations. Alongside these show p95, timeout and fallback rates, grading backlog, spend and reviewer disagreement. Drill down from metric to trace to evidence.

Separate input drift (modality availability, query category, length, source revisions and unit mix), quality drift (success, support, refusal) and system drift (latency, retries, cost, missing traces). Check seasonality, sample size, policy changes, mix and baseline variance. Re-score frozen outputs to detect judge drift. Replay the frozen benchmark with the new system to isolate product changes. Compare within-slice deltas before attributing an aggregate movement.

Offline replay estimates behavior on fixed inputs. Observational monitoring detects changes. Shadowing tests a candidate on mirrored inputs with all external effects suppressed. A randomized A/B experiment estimates user impact. If approved for a research study, randomize by researcher or research team and compare verified comparison completion with identical access controls. Use synthetic or approved research tasks only. Keep patient care outside the study. Predeclare allocation, primary endpoint, minimum useful effect, planned sample, duration, stopping rules and guardrails. Check allocation balance and analyze by assigned group. Canary exposure alone does not establish causality.

### Release and root-cause analysis · pp. 55–68

Run schema, unit and dependency contracts on every change. Run affected regressions and high-risk cases next. Require full benchmark and calibrated semantic grading for material changes. Before exposure check reproducibility, sample adequacy, privacy, critical failures, protected-slice margins, performance budgets and rollback readiness. A missing mandatory measure is insufficient evidence. A confirmed critical breach blocks or stops exposure immediately.

The decision memo records baseline, candidate, absolute delta, confidence interval, relevant sample count, strongest gain, worst protected slice, task cost, latency, decision and accountable owner. Establish monitoring frequency, detection deadline, rollback authority and a previous compatible version before canary exposure. Withdraw the candidate, restore the previous compatible index, bundle policy and generator, invalidate affected caches and verify current permissions before resuming research access. Follow [Google SRE’s canary guidance](https://sre.google/workbook/canarying-releases/) for staged comparisons.

For each incident, link the symptom to a trace and inspect input and prompt, source and index, retrieval, ranking, context, generation, tool state, post-processing and the evaluator itself. Cluster similar failures, compare competing explanations and change one boundary at a time. Verify the repair on the incident, neighboring slices and untouched examples. Only independently confirmed failures enter the regression collection. Record the owner and next review date.

**Course completion checklist.** The design calls for a trace specification, versioned dataset, metric dictionary, calibrated grading report, daily dashboard, controlled failure investigation and signed release decision. The project sections above supply the decision rules and worked examples. Actual labels, scores, operational thresholds and approvals must come from execution and review.

## 12 · Secondary roadmap from the other four courses

The [enterprise track](https://github.com/xiangruiSun/deepwise_rag/blob/main/README.md) already describes streaming, durable batch jobs, hybrid retrieval, change processing and permission-aware access. The [limitations report](https://github.com/xiangruiSun/deepwise_rag/blob/main/docs/limitations.md) distinguishes unexercised integrations from verified features. The priorities below separate documented validation gaps from optional extensions whose full coverage was not established in the inspected files.

| Course and status | Design addition or validation | Acceptance evidence |
|---|---|---|
| Production Backend pp. 76–84 · documented validation gap | Exercise the optional OpenTelemetry and MLflow paths with synthetic cases. Verify that a failed release decision links to the correct trace, dataset and scorer without exporting protected payloads | A reviewer can reconstruct one failed comparison and detect one deliberately missing evaluation event |
| RAG pp. 39–44 · documented validation gap | Compare original queries, constrained rewriting and hypothetical-document retrieval on identical inputs. Preserve names, negation, time windows, numeric limits and scope. Generated expansions may aid retrieval but cannot serve as evidence | Added recall survives final ranking and attribution checks without extra prohibited or misleading results |
| Backend pp. 15–45 · scale evidence gap | Separate interactive and batch service budgets. Validate cancellation, backpressure, worker redelivery and cache invalidation under concurrent updates before extrapolating to larger infrastructure | Realistic mixed load produces bounded queues, no duplicated job outcomes and measured freshness. Label untested cluster or GPU assumptions explicitly |
| Transformer pp. 39–44, 53–61 · proposed extension | Version attention-budget decisions, prompt structure, decoding and output validation. Compare evidence position, answer length and truncation under equal budgets | Better supported completeness at stable attribution and latency, including long comparisons |
| RAG & Memory pp. 60–73 · optional | Keep comparison state scoped to the authorized research session. Persist only approved display preferences with expiry and deletion. Recompute case facts from current evidence | No carryover of subjects, clinical facts or expired permissions into another session |
| Agent Systems pp. 17–30, 49–60 · conditional | Keep query, retrieval and verification as a bounded workflow. Consider an independent semantic reviewer only for unresolved comparisons. Share minimal evidence and preserve an explicit abstention path | A blinded study shows incremental detection beyond deterministic checks without unacceptable false refusal, delay or review cost |

The first handoff should produce the evidence-loss and attribution evaluations on fabricated cases, followed by separate open-data comparisons. Authorized multimodal validation is a later evidence level. A larger deployment environment cannot substitute for reviewed labels.
