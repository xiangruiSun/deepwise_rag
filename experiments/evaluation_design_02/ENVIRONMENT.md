# How this package was produced

**FABRICATED patient fixtures and the SYNTHETIC enterprise corpus only.** No language model, no neural model, no reviewer, no INSPECT, PMC-Patients or MIMIC data. Labels, required facts, scenario expectations and thresholds are proposed and unreviewed.

| Item | Value |
|---|---|
| Code version | commit `afff4c121aeab26b01d06d478728fcc768898c1f`; code and configuration at run time: clean |
| Protocol constants | `configs/evaluation_design/protocol.yaml`, version `protocol-v1` (proposed_unreviewed) |
| Patient cohort | fabricated, 170 patients, seed 20240607; dataset fingerprint `519f8e9069a09160aa92f93107209118c1ee3aed1c0e3d28e8e5e6d6f2bc23bc` |
| Enterprise corpus | synthetic, 900 records, 4 tenants, seed 13; dataset version `corpus-synth-1-s13-g100` |
| Search backend | in-process (BM25, exact kNN) — not Elasticsearch |
| Database | SQLite, in a temporary work directory |
| Embedding / generation | hashing embedding (a lexical stand-in) / extractive generators — no model weights |
| Hardware | Linux-6.18.44-fc-v1607-x86_64-with-glibc2.39, 4 CPU cores, no GPU |
| Python | 3.11.18 |
| Optional packages installed for this run | opentelemetry-sdk 1.46.1, opentelemetry-semantic-conventions 0.67b1, mlflow-skinny 3.18.1, ir-measures 0.4.3. They are optional extras of `backend/pyproject.toml` and are NOT in the CI lock files; without them the three cross-checks that use them report NOT EXECUTED |
| Wall clock of `protocol report` | 71 s, one process |
| Manifest hashes | patient `d5f5f814377f2a27`, enterprise `4725294c2b5432d1` |

## Commands

```bash
make protocol-check        # exit 0
make protocol-scenarios    # exit 0
make protocol-report       # writes this directory
# evidence-completeness check on the smoke suite of the synthetic cohort
# (INSPECT_RAG_ARTIFACT_DIR and INSPECT_RAG_DATABASE_URL pointed at a scratch directory)
make seed-synthetic index-baseline run-baseline
make protocol-select SUITE=smoke     # the JSON it prints is stored as suite_selection_smoke.json
```

`traces/` holds the span files of the run (opaque tokens, no record identifier). They are git-ignored. The token-to-record mappings, the blinded review pool and the tracking store were written to a temporary work directory and are not kept.

Latencies in the package are single in-process requests on this machine. They are not a load test and are not comparable with runs on other hardware.

## What a second run changed

`protocol report` was run a second time at the same commit into a scratch directory and `results.json` was compared field by field with the one stored here. 217 leaf values differed, all of these kinds:

- timings and everything computed from them: latency percentiles, wall-clock seconds, the `elapsed_ms` contrasts of the paired study in `results.json` (their paired-bootstrap `significant` flag changed between the two runs for 3 of 8 contrasts, so no latency contrast of this package is a finding; none is quoted in `report.md`);
- timestamps, trace identifiers and opaque tokens (salted per run), and the run-configuration hashes recorded in the local MLflow reconstruction check;
- the name of the enterprise index, which carries a random suffix (`corpus_chunks_v0001_<6 hex>`), and therefore the enterprise manifest hash (`4725294c2b5432d1` here, `fe4a03dad14e1600` in the second run). The patient manifest hash was identical. An enterprise manifest hash identifies one run, not one configuration;
- `evaluation_cost.storage_bytes` (4434150 and 4434142) and the last digit of one drift statistic (floating-point summation order).

Every count, numerator, denominator, rate, decision and scenario status was identical in the two runs. Both data sets are regenerated from their seeds on every run.
