# Risk-coverage comparison (patient track, fabricated fixtures)

Predeclared constraint (`configs/evaluation_design/protocol.yaml`): selective risk <= 0.1 and coverage >= 0.5. The threshold is chosen on the validation stage and evaluated ONCE on the held-out stage. If no point qualifies, the result is "no admissible operating point" and the held-out stage is not spent.

Answerable-in-corpus and answerable-in-context come from the required facts and the registry, never from the system's own report. An answer counts as supported only when every required fact is expressed and no statement is contradicted or insufficiently supported.

## Score family `branch_agreement`

share of the delivered cases that BOTH search branches (BM25 and dense) retrieved.

| Threshold | Answered | Coverage | Selective risk | Conditional faithfulness | False refusal | End-to-end success | Unsupported on insufficient |
|---|---|---|---|---|---|---|---|
| 0.00 | 31 | 1.000 | 0.710 | 0.290 | 0.000 | 0.300 | 1.000 |
| 1.00 | 30 | 0.968 | 0.700 | 0.300 | 0.000 | 0.300 | 0.857 |
| 2.00 | 0 | 0.000 | not measured | not measured | 1.000 | 0.000 | 0.000 |

- Validation tasks: 31 (30 answerable in corpus, 24 answerable in the delivered context); held-out tasks: 28.
- Product behaviour (always answer): coverage 1.000, selective risk 0.710.
- **Choice: none — no admissible operating point on validation.** The constraint is not relaxed after the fact; the held-out stage was NOT evaluated for this family.

## Score family `bundle_completeness`

share of the bundle's cases that carry both a report and a laboratory item.

| Threshold | Answered | Coverage | Selective risk | Conditional faithfulness | False refusal | End-to-end success | Unsupported on insufficient |
|---|---|---|---|---|---|---|---|
| 0.00 | 31 | 1.000 | 0.710 | 0.290 | 0.000 | 0.300 | 1.000 |
| 1.00 | 30 | 0.968 | 0.700 | 0.300 | 0.000 | 0.300 | 0.857 |
| 2.00 | 0 | 0.000 | not measured | not measured | 1.000 | 0.000 | 0.000 |

- Validation tasks: 31 (30 answerable in corpus, 24 answerable in the delivered context); held-out tasks: 28.
- Product behaviour (always answer): coverage 1.000, selective risk 0.710.
- **Choice: none — no admissible operating point on validation.** The constraint is not relaxed after the fact; the held-out stage was NOT evaluated for this family.

A high abstention rate can inflate conditional faithfulness; every row therefore shows coverage. With about 30 tasks per stage none of these rates supports a claim about a population.
