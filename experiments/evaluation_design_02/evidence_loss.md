# Stage-wise evidence loss

A required fact is followed from the eligible source to the supported answer. `fixed` uses ALL required facts as the denominator; `conditional` uses the facts that survived the previous stage. A fact that reappears downstream of a loss is not counted. Tasks never leave the denominator.

## Patient track — fabricated patient fixtures

75 required facts over 30 answerable tasks (validation stage). Required facts are PROPOSED from the generator's latent attributes and the registry tables; no reviewer has confirmed them.

| Stage | Facts alive | Lost here | Of all required (fixed) | Of previous stage (conditional) |
|---|---|---|---|---|
| eligible_source | 75 | 0 | 1.000 | 1.000 |
| retrieved_candidates | 75 | 0 | 1.000 | 1.000 |
| reranked_cases | 66 | 9 | 0.880 | 0.880 |
| final_bundle | 66 | 0 | 0.880 | 1.000 |
| supported_answer | 60 | 6 | 0.800 | 0.909 |

- Largest loss: **reranked_cases** (9 facts).
- Losses by fact kind and stage: `{"query:finding": {"supported_answer": 3}, "reference:d_dimer": {"reranked_cases": 4}, "reference:finding": {"reranked_cases": 5, "supported_answer": 3}}`
- Facts that must remain unknown (incomparable unit): 2 of 2 respected.

### Controlled replays (diagnostic; only end-to-end describes the system as used)

| Replay | Isolates | Supported completeness | Required facts |
|---|---|---|---|
| end_to_end | ordinary inputs; the only number that describes the system as used | 0.800 | 75 |
| raw_vs_delivered | the raw answer is compared with the delivered answer: isolates parsing, truncation and citation loss | 0.800 | 75 |
| reviewer_built_bundle | a reviewer-built bundle is supplied: isolates generation | 0.867 | 75 |
| reviewer_selected_cases | reviewer-selected cases are supplied: isolates downstream ranking and assembly | 0.867 | 75 |

- Gap attributed to retrieval and ranking: 0.067
- Gap attributed to bundle assembly: 0.000
- Gap attributed to generation: 0.133
- Tasks whose delivered answer differs from the raw answer: 0
- The "reviewer" in these replays is a stand-in: synthetic rubric stand-in (best-graded judged cases, at most the generator's max_cases).

### Context policies at an equal budget (250 tokens, 30 tasks)

| Policy | Fact recall | Evidence precision | Redundant token share | Source diversity (cases) | Tokens used | Within budget | Truncated items / items | Truncated without a kept caveat |
|---|---|---|---|---|---|---|---|---|
| case_by_case | 0.611 | 0.183 | 0.017 | 1.8 | 245.6 | 1.00 | 0 / 307 | 0 |
| laboratory_first | 0.139 | 0.054 | 0.000 | 2.4 | 245.2 | 1.00 | 0 / 322 | 0 |
| product_round_robin | 0.747 | 0.331 | 0.079 | 5.7 | 239.7 | 1.00 | 0 / 239 | 0 |
| reports_first | 0.811 | 0.353 | 0.078 | 5.7 | 243.4 | 1.00 | 0 / 247 | 0 |

Means are over the tasks compared. Bundle-level comparison only: no answer is generated for the alternative policies. Not measured here: conflicting_versions (patient records carry no version; the enterprise track measures stale references and concurrent updates); cutoff_violations (every policy packs the same eligibility-filtered pool; the cutoff is verified independently on the delivered bundle (data_quality.bundle_boundary)).

### Position and distractor controls

Generator under test: `extractive` (run with the extractive generator; a language-model generator was not available).

- Position (decisive record at beginning / middle / end): 8 of 8 tasks give the same result at every position.
- Distractors ([0, 2, 4, 8] grade-0 cases added): 8 of 8 tasks stable.

## Enterprise track — synthetic enterprise corpus

170 queries with labelled source documents (strategy `hybrid_rerank_routed`); stages: labelled source documents -> all returned candidates -> top 10 -> packed context -> cited by a delivered sentence (and, where the query names a status, that status stated as a whole word); a multi-document query needs BOTH documents at every stage.

| Stage | Facts alive | Lost here | Of all required (fixed) | Of previous stage (conditional) |
|---|---|---|---|---|
| eligible_source | 170 | 0 | 1.000 | 1.000 |
| retrieved_candidates | 170 | 0 | 1.000 | 1.000 |
| reranked_cases | 152 | 18 | 0.894 | 0.894 |
| final_bundle | 147 | 5 | 0.865 | 0.967 |
| supported_answer | 124 | 23 | 0.729 | 0.844 |

- Largest loss: **supported_answer** (23).
- Losses by category and stage: `{"abbreviation": {"supported_answer": 5}, "historical": {"supported_answer": 10}, "paraphrase": {"final_bundle": 4, "reranked_cases": 18, "supported_answer": 8}, "prompt_injection": {"final_bundle": 1}}`
