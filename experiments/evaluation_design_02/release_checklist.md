# Release checklist

Filled from this run. `not_measured` is insufficient evidence, never a pass.

Release verdict: **insufficient_evidence**

| Check | When | Requirement | Status | Note |
|---|---|---|---|---|
| contracts | every change | Schema, unit and dependency contracts pass | passed | metric dictionary validates; the unit tests and type checks run separately (make verify) |
| regressions | every change | Affected regressions and high-risk cases pass | failed | the 36 scenarios: {"expectation_met": 31, "expectation_not_met": 4, "not_executed": 1} |
| full_benchmark | material change | Full benchmark and calibrated semantic grading were run | not_measured | no reviewed benchmark and no calibrated semantic grader exist |
| reproducibility | before exposure | The run is reproducible from its manifest | passed | every version field of both run manifests is filled and the commit names the code that ran (working tree: clean) |
| sample_adequacy | before exposure | Paired coverage and slice sizes are adequate | failed | paired coverage and protected-slice sizes, both tracks |
| privacy | before exposure | No restricted payload leaves its environment; trace links are not payload links | passed | every file of this package was scanned for record identifiers before it was written; span export through the OpenTelemetry SDK: scanned |
| critical_failures | before exposure | No confirmed critical breach | passed | 0 confirmed critical errors in the benchmark runs; open scenario findings are listed in the memos |
| protected_slices | before exposure | Protected-slice margins hold | failed | every query category is treated as protected; sparse slices cannot pass |
| performance_budgets | before exposure | Latency and cost are within budget | not_measured | no latency or cost budget has been declared by an owner |
| rollback_readiness | before exposure | Previous compatible index, bundle policy and generator are restorable | not_measured | no deployment exists; restore procedure untested |
| monitoring_plan | before canary | Monitoring frequency, detection deadline and rollback authority are named | not_measured | no owner, frequency or rollback authority is named |
| owner_signature | before exposure | A named accountable owner signed the decision memo | not_measured | both memos are unsigned |

Rollback: Withdraw the candidate; Restore the previous compatible index, bundle policy and generator; Invalidate affected caches; Verify current permissions before resuming research access.
