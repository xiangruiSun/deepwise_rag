"""Evaluation design 02 — patient-level retrieval and evidence-grounded RAG.

Implements ``docs/evaluation_design_02.md``.  The modules are additive: nothing here replaces
the historical metrics in ``app.evaluation`` or ``app.corpus.evaluation``; stronger checks are
introduced *alongside* them so earlier reports stay comparable.

Two tracks are kept apart everywhere (``Track.PATIENT`` and ``Track.ENTERPRISE``) and every
number carries the evidence level it was measured on (``EvidenceLevel``).  A function in this
package never produces a number that was not computed from its inputs; work that needs
authorized INSPECT data, clinician reviewers or a language model is represented by
``not_executed(...)`` records that say why.

| Design section | Module |
|---|---|
| 1-2 evidence levels, scorecards, task contract, traces | ``evidence``, ``trace`` |
| 3 data-quality and leakage gate | ``data_quality`` |
| 4 benchmark and annotation | ``annotation`` |
| 5 retrieval diagnosis | ``retrieval_diagnosis`` |
| 6 required facts from source to answer | ``fact_tracking`` |
| 7 statement-level attribution | ``attribution``, ``challenge`` |
| 8 judges and abstention | ``judges``, ``abstention`` |
| 9 enterprise corpus experiment | ``enterprise`` |
| 10 decision | ``decision`` |
| 11 operating standard | ``registry``, ``scenarios``, ``monitoring``, ``casebook`` |
| 12 first review package | ``review_package``, ``report``, ``cli`` |

``patient_study`` runs sections 3-8 on the fabricated cohort through the product's own
retrieval and RAG services, ``instrument`` records the spans of a request, and
``validation_gaps`` holds the cross-checks against independent implementations (ir-measures,
OpenTelemetry, MLflow), each of which reports NOT EXECUTED when its optional package is absent.
The as-built mapping (section -> command -> output file -> status) is
``docs/evaluation_design_02_as_built.md``.
"""
