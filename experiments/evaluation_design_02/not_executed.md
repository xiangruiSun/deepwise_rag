# Not executed

| Item | Track | Why |
|---|---|---|
| Level 5: results on authorized INSPECT data | patient | INSPECT is credentialed data; it is not available in this environment and must never be committed |
| Clinician relevance labels, adjudication and inter-reviewer agreement | patient | needs at least two trained clinician reviewers and an adjudicator; the tooling and protocol exist, no label was produced |
| Blind-spot estimate from the outside-pool sample | patient | the sample is drawn and written to the pool, but estimating it needs the reviewers' labels |
| Level 3 (PMC-Patients) and level 4 (MIMIC-IV demo) runs of this protocol | patient | the datasets are not present in this environment; the historical reports under experiments/open_data are unchanged and were not re-run |
| Neural dense retrieval, whole-record versus chunked neural encoders, MedCPT cross-encoder reranking | patient | torch and the model weights are not installed, and model hubs are not reachable from here |
| Approximate (HNSW) versus exact nearest-neighbour overlap | both | the in-process backend is exact; the comparison needs Elasticsearch |
| Image-representation comparison | patient | the fabricated cohort has toy intensity histograms; a usable comparison needs INSPECT imaging |
| LLM generator: position and distractor sensitivity, raw-versus-parsed gap, prompt-injection obedience | both | no language-model endpoint is available; all generation results are for the extractive generators |
| LLM query rewriting and HyDE | both | no language-model endpoint is available |
| Semantic (LLM) judge and its calibration against reviewer labels | both | no language-model endpoint and no reviewer labels; the interface, the calibration harness and the challenge statements exist, and a naive lexical judge is calibrated as a negative control |
| Conflicting modalities disclosed (scenario 15) | patient | the pipeline has no conflict statement to test and the expected wording needs a reviewer |
| Pre-report task (impression hidden) | patient | it needs its own benchmark; this protocol evaluates the retrospective report-available task only, and no pre-report query set or label exists |
| Elasticsearch rank-evaluation API for search-stage comparisons | both | needs a running Elasticsearch; the search stage ran on the in-process exact backend and is cross-checked against a reference implementation and ir-measures instead |
| Ragas faithfulness as a secondary semantic check | both | needs a language model and approved inputs; the statement-level audit here is deterministic |
| Source age of delivered evidence | both | not implemented: timestamps of fabricated and synthetic records are invented, so an age distribution would describe the generator; stale versions and cutoff violations are measured instead |
| Mixed-workload load test (Locust) and write-path latency | enterprise | needs a running API with Elasticsearch, PostgreSQL and Redis; `loadtest/locustfile_mixed.py` (`make loadtest-mixed`) is provided and NOT run - only its request bodies are checked against the in-process API by a contract test, which measures no latency or throughput |
| Multi-replica, queue and network propagation delays | enterprise | change propagation was timed in one process with in-memory stores; it bounds the code path only |
| Randomized A/B experiment, canary exposure, production drift windows | both | there is no deployment and no user traffic; the sampling, drift and checklist tooling ran on evaluation runs |
| Pairwise reviews (A, B, tie, both unacceptable), reviewer pilot and audit, reviewer minutes | both | need reviewers; the pairwise tooling (order-swap stability, absolute failures override a preference) is tested on constructed inputs only and produced no result |
| OpenTelemetry Collector, Prometheus and Grafana views of the protocol's spans | both | no collector or metrics store runs here; the collection rules (validate, redact, record the sampling decision) ran in-process on the recorded spans, and the spans were replayed through the OpenTelemetry SDK |
| Shadowing a candidate on mirrored inputs | both | there is no live input stream to mirror |
| Named owners, thresholds reviewed by a domain owner, signed decision memos | both | these are decisions of people; owners in the metric dictionary are roles and both memos are unsigned |
| Multi-turn conversations, tool-using agents, cross-lingual queries, cost per successful task in currency | both | outside what the system does today; listed in the roadmap |
