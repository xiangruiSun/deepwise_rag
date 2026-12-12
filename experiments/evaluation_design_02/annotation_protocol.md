# Annotation protocol (patient track)

**Status: protocol and tooling only. NO relevance or evidence label was produced by a reviewer.** The only labels in this repository are a rubric over fabricated attributes; they support pipeline checks, nothing else.

## 1. What a reviewer judges

| Grade | Anchor |
|---|---|
| 3 | Strong correspondence on defining features with sufficient evidence for the requested comparison |
| 2 | Meaningful comparison with a documented secondary difference |
| 1 | Related topic with limited comparability on the requested dimensions |
| 0 | Irrelevant or inconsistent with mandatory criteria |
| unjudged | No completed review. Keep distinct from a negative judgment |

Guidance by query class:

| Class | Guidance |
|---|---|
| A | Radiology semantics: judge correspondence of findings and qualifiers. |
| B | Demographic and diagnosis constraints: identify mandatory fields independently of similarity. |
| C | Laboratory queries: specify measurement, unit and time window. |
| D | Multimodal cases: name the modalities needed to answer. |
| E | Difficult cases: negation, historical mentions, rare terminology and absent modalities. |
| F | Insufficient evidence: distinguish an empty eligible set from a relevant case with incomplete evidence. |

## 2. What a reviewer sees

- The query and one candidate case, de-identified, with the evidence available before the procedure.
- No system name, rank or score (`build_review_pool` shuffles per query and strips attribution).
- Outcome and follow-up labels are never shown: they are not allowed to define similarity.

## 3. Pooling (computed in this run on fabricated data)

| Quantity | Value |
|---|---|
| Systems pooled | bm25, dense_hashing, hybrid_rrf, hybrid_rrf_agg_case_rrf, hybrid_rrf_agg_top_n_mean, hybrid_rrf_rerank_lexical_d20, hybrid_rrf_rerank_lexical_d40, hybrid_rrf_rerank_lexical_d80, hybrid_rrf_rule_expansion, hybrid_weighted_score, multimodal |
| Pool depth | 20 |
| Queries | 31 |
| Review tasks after pooling | 1025 |
| Tasks if every system list were judged separately | 6820 |
| Union size per query (min / mean / max) | 13 / 29.0 / 36 |
| Outside-pool sample per query | 5 |
| Outside-pool tasks drawn | 155 |
| Labels produced by a reviewer | 0 |

The blinded tasks and, separately, their provenance are written to restricted/review_pool_tasks.jsonl (blinded) and restricted/review_pool_provenance.jsonl (system attribution and inclusion probabilities), in the work directory only; they are not part of this package.

The outside-pool sample exists to estimate what pooling misses (`blind_spot_estimate`). **NOT EXECUTED:** it needs the reviewers' labels.

## 4. Evidence annotation

For every required fact the reviewer records the acceptable evidence as ALTERNATIVES (any one record suffices) and JOINT SETS (several records are needed together) — `EvidenceAnnotation`. A comparison of two cases is a joint set by definition. `EvidenceAnnotation.validate` rejects an empty or duplicated set.

## 5. Double review, agreement, adjudication

- Two independent reviewers per item; quadratic-weighted kappa on grades and agreement on the binary threshold (`agreement_report`).
- Disagreements go to an adjudicator; an unresolved item is excluded from the primary set and counted (`adjudicate_labels`).
- Only labels whose source is `clinician` or `adjudicated` enter the primary analysis (`primary_labels`); synthetic-rubric and machine labels are reported separately and can never be promoted by a script.
- Reviewer uncertainty is recorded per item, not resolved by majority.

**NOT EXECUTED:** agreement and adjudication need at least two trained clinician reviewers.

## 6. Splits

All studies, rewrites and derived queries of one patient stay in one partition (`split_leakage`); near-duplicate text across partitions is reported (`near_duplicates_across_splits`); statistics are fitted on the corpus split only (`fit_scope_check`). Measured values are in the main report, section "Data quality and leakage".
