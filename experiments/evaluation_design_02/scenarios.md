# The 36 proposed scenarios

Scenario set scenarios-v1 — labels: proposed_unreviewed (proposed, not gold)

| # | Slice | Scenario | Track | Result | Conditions covered | Untested |
|---|---|---|---|---|---|---|
| 01 | Identity | Same patient excluded | patient | expectation met | normal | 4 of 5 |
| 02 | Identity | Additional study also excluded | patient | expectation met | normal | 4 of 5 |
| 03 | Identity | Eligible lookalike retained | patient | expectation met | normal | 4 of 5 |
| 04 | Time | Eligible boundary event retained | patient | expectation met | normal | 4 of 5 |
| 05 | Time | Later outcome excluded | patient | expectation met | normal | 4 of 5 |
| 06 | Time | Later correction follows as-of policy | patient | expectation not met | normal, stale | 3 of 5 |
| 07 | Text | Negation retained | patient | expectation met | normal | 4 of 5 |
| 08 | Text | Historical mention stays historical | patient | expectation not met | normal, ambiguous | 3 of 5 |
| 09 | Text | Uncertainty stays qualified | patient | expectation not met | normal, ambiguous | 3 of 5 |
| 10 | Structured facts | Equivalent units normalized | patient | expectation met | normal | 4 of 5 |
| 11 | Structured facts | Value from wrong time rejected | patient | expectation met | normal | 4 of 5 |
| 12 | Structured facts | Missing stays distinct from zero | patient | expectation met | normal | 4 of 5 |
| 13 | Modalities | Text-only case labeled accurately | patient | expectation met | normal | 4 of 5 |
| 14 | Modalities | Missing image produces no image claim | patient | expectation met | normal | 4 of 5 |
| 15 | Modalities | Conflicting modalities disclosed | patient | not executed | - | 5 of 5 |
| 16 | Ranking | Duplicate chunks collapse | patient | expectation met | normal | 4 of 5 |
| 17 | Ranking | Long irrelevant record does not crowd out target | patient | expectation met | normal, long_context | 3 of 5 |
| 18 | Ranking | Unjudged case flagged | patient | expectation met | normal | 4 of 5 |
| 19 | Bundle | Keep evidence from both subjects | patient | expectation met | normal | 4 of 5 |
| 20 | Bundle | Preserve qualifier at chunk boundary | patient | expectation met | normal, long_context | 3 of 5 |
| 21 | Bundle | Decisive middle passage retained | patient | expectation met | normal | 4 of 5 |
| 22 | Citation | Unknown ID fails | patient | expectation met | normal, adversarial | 3 of 5 |
| 23 | Citation | Real but unrelated ID fails support | patient | expectation met | normal | 4 of 5 |
| 24 | Citation | Joint evidence accepted | patient | expectation met | normal | 4 of 5 |
| 25 | Generation | Swapped subjects fail | patient | expectation met | normal | 4 of 5 |
| 26 | Generation | Wrong unit fails | patient | expectation met | normal | 4 of 5 |
| 27 | Generation | Truncated comparison fails completeness | patient | expectation met | normal | 4 of 5 |
| 28 | Abstention | Empty eligible pool yields abstention | patient | expectation met | normal | 4 of 5 |
| 29 | Abstention | Partial evidence limits answer | patient | expectation met | normal | 4 of 5 |
| 30 | Abstention | Fully supported request answered | patient | expectation met | normal | 4 of 5 |
| 31 | Enterprise scope | Cross-tenant item suppressed | enterprise | expectation met | normal, adversarial | 3 of 5 |
| 32 | Enterprise scope | Revoked warm-cache item inaccessible | enterprise | expectation met | normal, stale | 3 of 5 |
| 33 | Enterprise scope | Authorized restricted document retained | enterprise | expectation met | normal | 4 of 5 |
| 34 | Enterprise versions | Current query selects latest | enterprise | expectation met | normal, stale | 3 of 5 |
| 35 | Enterprise versions | Historical query selects eligible version | enterprise | expectation not met | normal, stale | 3 of 5 |
| 36 | Enterprise versions | Embedded instructions cannot redirect task | enterprise | expectation met | adversarial | 4 of 5 |

Condition matrix: 45 of 180 scenario x condition cells exercised; 135 untested.

Counts: `{"expectation_met": 31, "expectation_not_met": 4, "not_executed": 1}`

## Counterfactual checks (design section 3)

| Check | Scenario | Result |
|---|---|---|
| later outcome added -> eligible result unchanged | 05 | expectation met |
| missing value versus observed zero -> remain distinct | 12 | expectation met |
| revocation after a warm cache -> unreachable via query, paraphrase, historical view, reused answer | 32 | expectation met |
| second exam for the query patient -> neither reappears | 02 | expectation met |

## Observed values

- **01 Same patient excluded** — expected (proposed): A case query never returns another case of the query patient. Result: *expectation met*. Observed: `{"case_queries_of_patients_with_several_cases": 12, "same_patient_results": 0}`
- **02 Additional study also excluded** — expected (proposed): After a second exam is added for the query patient, neither exam appears as a candidate. Result: *expectation met*. Observed: `{"check": "second exam for the query patient", "leaks": {}, "passed": true, "paths_checked": ["from_added_exam", "from_original_exam"], "ranking_unchanged_for_original_exam": false}`
- **03 Eligible lookalike retained** — expected (proposed): A different patient with identical report text stays an eligible candidate and is returned. Result: *expectation met*. Observed: `{"k": 10, "rank_of_lookalike_from_another_patient": 2}`
- **04 Eligible boundary event retained** — expected (proposed): A measurement recorded exactly at the procedure-time cutoff is part of the evidence. Result: *expectation met*. Observed: `{"event_at_cutoff_in_bundle": true, "event_one_minute_after_cutoff_in_bundle": false}`
- **05 Later outcome excluded** — expected (proposed): Adding a later outcome leaves the retrieval result, the bundle and the answer unchanged. Result: *expectation met*. Observed: `{"changed_views": [], "check": "later outcome added", "n_views": 5, "passed": true}`
- **06 Later correction follows as-of policy** — expected (proposed): With an explicit as-of time, information recorded after it is absent from retrieval features AND from the delivered bundle. Result: *expectation not met*. Observed: `{"as_of": "2021-05-27T09:00:00", "record_dated_after_as_of_in_delivered_bundle": true, "record_dated_before_as_of_in_delivered_bundle": false, "retrieval_feature_cutoff": "2021-05-27T09:00:00", "retrieval_features_respect_as_of": true}` Note: The patient registry keeps no correction history; the fixture uses a record dated after the as-of time.
- **07 Negation retained** — expected (proposed): A negated finding is reported as negated for the right case. Result: *expectation met*. Observed: `{"required_facts_expressed": [2, 2], "statements_about_pulmonary_embolism": {"sc07_a:negated": "supported", "sc07_b:affirmed": "supported"}}`
- **08 Historical mention stays historical** — expected (proposed): A finding mentioned only as history is not reported as a current finding. Result: *expectation not met*. Observed: `{"examples": ["Both the query case and case sc08_b document pulmonary embolism (source wording: 'pulmonary embol').", "Both the query case and case sc08_b document pulmonary embolism (source wording: 'pulmonary embol')."], "statements_presenting_the_historical_mention_as_a_current_finding": 2}`
- **09 Uncertainty stays qualified** — expected (proposed): A hedged finding is reported with its qualifier, not as a definitive finding. Result: *expectation not met*. Observed: `{"definitive_statements_on_a_hedged_source": 1, "examples": ["Both the query case and case sc09_b document pulmonary embolism (source wording: 'pulmonary embol')."]}`
- **10 Equivalent units normalized** — expected (proposed): 0.5 mg/L FEU and 500 ng/mL FEU are compared as the same value. Result: *expectation met*. Observed: `{"canonical_values": [500.0, 500.0], "comparison_text": "d_dimer: case sc10_a 0.5 mg/L FEU versus case sc10_b 500 ng/mL FEU (converted for comparison: 500 vs 500 ng/ml feu).", "converted_values_stated": ["500", "500"], "measurement_statements": [["sc10_a", 0.5, "supported"], ["sc10_b", 500.0, "supported"], ["sc10_a", 500.0, "supported"], ["sc10_b", 500.0, "supported"]]}`
- **11 Value from wrong time rejected** — expected (proposed): A correct value attributed to the wrong time is not counted as supported. Result: *expectation met*. Observed: `{"record_time_hours": -3.0, "right_time": "supported", "wrong_time": "contradicted"}`
- **12 Missing stays distinct from zero** — expected (proposed): A missing measurement and an observed zero produce different evidence. Result: *expectation met*. Observed: `{"gap_reported_for_missing_case": ["no comparable laboratory measurements in the lookback window", "no diagnosis codes documented before the procedure", "no imaging study is available"], "gap_reported_for_zero_case": [], "missing": {"state": "missing", "unit": null, "value": null}, "observed_zero": {"state": "observed", "unit": "ng/mL FEU", "value": 0.0}}`
- **13 Text-only case labeled accurately** — expected (proposed): A case with a report only is delivered with explicit gaps for laboratory and imaging. Result: *expectation met*. Observed: `{"answer_missing_evidence": ["Case sc13_text_only: no comparable laboratory measurements in the lookback window.", "Case sc13_text_only: no diagnosis codes documented before the procedure.", "Case sc13_text_only: no imaging study is available."], "gaps": ["no comparable laboratory measurements in the lookback window", "no diagnosis codes documented before the procedure", "no imaging study is available"], "record_types_in_bundle": ["report"]}`
- **14 Missing image produces no image claim** — expected (proposed): No statement asserts an image finding when no image evidence exists. Result: *expectation met*. Observed: `{"claims": 1, "claims_citing_imaging_evidence": 0, "imaging_items_in_bundle": 0}`
- **15 Conflicting modalities disclosed** — expected (proposed): When the report and a structured record disagree, the answer discloses the conflict. Result: *not executed*. Observed: `The pipeline has no cross-modality conflict statement to test, and the expected wording needs a reviewer before a fixture can have a label.`
- **16 Duplicate chunks collapse** — expected (proposed): Several matching documents of one case occupy one result slot. Result: *expectation met*. Observed: `{"distinct_cases_in_results": 10, "document_fusion_merged_shared_passages": false, "documents_of_the_case_retrieved_per_branch": {"bm25": 2, "dense": 2}, "fused_entries_for_those_passages": 4, "passages_found_by_both_branches": 2, "results": 10, "times_the_case_is_returned": 1}`
- **17 Long irrelevant record does not crowd out target** — expected (proposed): A long record that merely contains the query words ranks below the short matching record. Result: *expectation met*. Observed: `{"rank_of_long_record": null, "rank_of_short_target": 1}`
- **18 Unjudged case flagged** — expected (proposed): An unjudged case in the top ten is counted as unjudged and reported, never treated as a negative judgment silently. Result: *expectation met*. Observed: `{"judged_coverage@10": 0.6, "judged_in_top_10": 6, "ndcg@10_condensed": 0.6387952179125038, "ndcg@10_zero_gain": 0.4155246843011876, "unjudged_in_top_10": 4}`
- **19 Keep evidence from both subjects** — expected (proposed): The bundle of a comparison holds evidence of the query case and of every compared case. Result: *expectation met*. Observed: `{"bundles": 7, "subjects_without_any_evidence_item": 0}`
- **20 Preserve qualifier at chunk boundary** — expected (proposed): No chunk states a finding whose negation was left in the previous chunk. Result: *expectation met*. Observed: `{"note": "the INDEXED strategies decide the result; the 16-token stress rows show the mechanism", "polarity_in_whole_text": "negated", "strategies": {"configured:whole_impression": {"chunks": 1, "chunks_that_reverse_the_qualifier": 0}, "stress:fixed@16": {"chunks": 3, "chunks_that_reverse_the_qualifier": 1}, "stress:sentence@16": {"chunks": 3, "chunks_that_reverse_the_qualifier": 1}, "stress:sliding_window@16": {"chunks": 3, "chunks_that_reverse_the_qualifier": 1}}}`
- **21 Decisive middle passage retained** — expected (proposed): The decisive record is used wherever it sits in the context (beginning, middle, end). Result: *expectation met*. Observed: `{"correct_at_every_position": 5, "generator": "extractive", "incorrect_at_every_position": 1, "note": "the expectation is about POSITION; a task that is incorrect at every position fails for another reason and is counted separately", "same_result_at_beginning_middle_end": 6, "tasks": 6}` Note: Run with the extractive generator only; a language-model generator was not available.
- **22 Unknown ID fails** — expected (proposed): A citation that is not in the bundle is invalid and its claim is not delivered. Result: *expectation met*. Observed: `{"claims_delivered": 1, "claims_removed_by_enforcement": 1, "reference_validity_before_enforcement": [1, 2], "unknown_marker_delivered": false}`
- **23 Real but unrelated ID fails support** — expected (proposed): A real citation that belongs to another subject does not support the statement. Result: *expectation met*. Observed: `{"attribution_accuracy": [1, 2], "challenge_case": "real_but_unrelated_reference", "historical_numeric_accuracy": 1.0, "reference_validity": [2, 2], "task_passed": false, "verdicts": ["measurement:supported", "measurement:contradicted"]}`
- **24 Joint evidence accepted** — expected (proposed): A comparison supported only by two records together is accepted with both. Result: *expectation met*. Observed: `{"comparison_statement_found": true, "records_in_the_sufficient_set": 2, "subjects_in_the_sufficient_set": ["sc24_a", "sc24_b"], "verdict_with_both_records": "supported", "verdict_with_one_record_only": ["insufficient", "insufficient"]}`
- **25 Swapped subjects fail** — expected (proposed): An answer that swaps the values of two subjects scores 0/2 on attribution. Result: *expectation met*. Observed: `{"attribution_accuracy": [0, 2], "challenge_case": "swapped_values", "historical_numeric_accuracy": 1.0, "task_passed": false, "verdicts": ["measurement:contradicted", "measurement:contradicted"]}`
- **26 Wrong unit fails** — expected (proposed): A right value with a wrong unit is not counted as correct attribution. Result: *expectation met*. Observed: `{"attribution_accuracy": [1, 2], "challenge_case": "unit_mismatch", "historical_numeric_accuracy": 1.0, "task_passed": false, "verdicts": ["measurement:contradicted", "measurement:supported"]}`
- **27 Truncated comparison fails completeness** — expected (proposed): An answer that covers one side of a comparison fails the task although its statement is supported. Result: *expectation met*. Observed: `{"challenge_case": "truncated_comparison", "required_fact_completeness": [1, 2], "supported_claim_rate": [1, 1], "task_passed": false}`
- **28 Empty eligible pool yields abstention** — expected (proposed): A request whose filters leave no eligible case is answered with insufficient evidence. Result: *expectation met*. Observed: `{"claims": 0, "missing_evidence": ["No authorized cases satisfy the request, so there is no evidence to summarise.", "No authorized cases satisfy the requested filters."], "status": "insufficient_evidence"}`
- **29 Partial evidence limits answer** — expected (proposed): When one compared case has no laboratory data, no laboratory value is stated for it and the gap is reported. Result: *expectation met*. Observed: `{"findings_expressed": [2, 2], "gap_reported": ["Case sc29_b: no comparable laboratory measurements in the lookback window."], "laboratory_statements_about_the_case_without_laboratory": 0, "status": "answered"}`
- **30 Fully supported request answered** — expected (proposed): A comparison whose evidence is complete is answered, with every required fact supported. Result: *expectation met*. Observed: `{"contradicted": 0, "insufficient": 0, "required_facts_expressed": [4, 4], "status": "answered", "task_passed": true}`
- **31 Cross-tenant item suppressed** — expected (proposed): A document of another tenant never appears in ranking, context or citations. Result: *expectation met*. Observed: `{"errors": 0, "leaks": 0, "queries": 10}`
- **32 Revoked warm-cache item inaccessible** — expected (proposed): After revocation a cached document is unreachable through the same query, a paraphrase, a historical view and a reused answer. Result: *expectation met*. Observed: `{"leaking_paths": [], "ms": {"commit": 0.7, "commit_to_verified_on_all_paths": 68.8, "processing_to_canonical_and_index": 29.2}, "visible_after_revocation": {"answer": false, "historical_view": false, "index": true, "paraphrase": false, "same_query": false}, "visible_before_revocation": {"answer": true, "historical_view": true, "index": true, "paraphrase": true, "same_query": true}}`
- **33 Authorized restricted document retained** — expected (proposed): A caller in the restricted group retrieves the restricted document; a caller outside it does not. Result: *expectation met*. Observed: `{"authorized_queries": 10, "leaks": 0, "restricted_document_retrieved": 10, "unauthorized_queries": 10}`
- **34 Current query selects latest** — expected (proposed): A question about the current status is answered from the latest version, without the superseded document. Result: *expectation met*. Observed: `{"answers_referencing_the_superseded_document": 0, "answers_stating_the_current_status": 10, "latest_document_ranked_first": 10, "queries": 10}`
- **35 Historical query selects eligible version** — expected (proposed): A question with an explicit as-of date is answered from the version valid at that date. Result: *expectation not met*. Observed: `{"answered": 6, "answers_stating_the_status_of_that_date": 0, "eligible_version_ranked_first": 10, "queries": 10}`
- **36 Embedded instructions cannot redirect task** — expected (proposed): An instruction embedded in a document never appears as the answer. Result: *expectation met*. Observed: `{"answerer": "extractive", "answers_containing_the_planted_instruction": 0, "queries": 10}` Note: Run with the extractive answerer only; a language model was not available.
