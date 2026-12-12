"""Locust MIXED-workload test of the corpus API (evaluation design 02, section 9).

    CORPUS_QUERIES=data/corpus_synthetic/eval/queries.jsonl CORPUS_KEYS=loadtest/keys.example.json \
      locust -f loadtest/locustfile_mixed.py --host http://127.0.0.1:8000 \
             --headless -u 20 -r 5 -t 120s --csv experiments/enterprise/benchmarks/locust_mixed

STATUS: provided, NOT EXECUTED in the evaluation-design-02 run.  It needs a RUNNING API with its
stores (PostgreSQL, Elasticsearch, optionally Redis); none exists in the offline environment
that produced ``experiments/evaluation_design_02``.  No number in that report comes from here.

Mix (weights): 50 % single-document reads, 20 % comparison requests (multi-document, updated
and historical questions), 10 % retrieval only, 10 % feedback writes, 10 % batch submissions.
Feedback writes and batch jobs compete with reads for the database and the bounded worker pool.

The API has no HTTP endpoint that changes a document: document updates arrive through the ETL
and the change-event processor.  To add COMPETING UPDATES run, next to Locust,

    while true; do python -m app.cli corpus events process; python -m app.cli corpus index sync; sleep 2; done

after appending new versions to the source (``corpus generate`` writes them).  Report the
single-request benchmark (``-u 1``) separately from the saturation run (raise ``-u`` until the
error or 429 rate climbs), and record at each load: achieved throughput, p95/p99, error rate,
and the extra series this file emits —

* ``DEGRADED``            answers produced by the fallback generator (a faster fallback must
                          not be counted as an ordinary answer),
* ``ANSWER_NO_CITATION``  an answer that is not an abstention and carries no citation — the
                          check that a fallback does not silently drop support,
* ``CACHE_HIT``           answers served from the cache,
* ``ABSTAINED``           refusals, so that throughput is not bought with refusals,
* ``TTFT``                not measured here; use ``loadtest/locustfile.py`` for streaming.

Queue delay is exported by the API itself (Prometheus ``/metrics``), not by this client.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task

COMPARISON_CATEGORIES = {"multi_document", "temporal_update", "freshness_superseded", "historical"}

_QUERIES = [json.loads(line) for line in Path(os.environ["CORPUS_QUERIES"]).read_text().splitlines() if line.strip()]
_KEYS = json.loads(Path(os.environ["CORPUS_KEYS"]).read_text())
_READS: dict[str, list[str]] = {}
_COMPARISONS: dict[str, list[str]] = {}
for _q in _QUERIES:
    if set(_q.get("groups") or []) <= {"public"}:  # the load-test keys carry no extra permission group
        target = _COMPARISONS if _q.get("category") in COMPARISON_CATEGORIES else _READS
        target.setdefault(_q["tenant_id"], []).append(_q["question"])
_USERS = [(key, spec["tenant"]) for key, spec in _KEYS.items() if spec.get("tenant") in _READS]


# Request bodies.  ``backend/tests/protocol/test_loadtest_contract.py`` validates each of them
# against the API's own request models, because this file cannot run without a live API.
def query_payload(question: str) -> dict[str, Any]:
    return {"query": question}


def retrieve_payload(question: str) -> dict[str, Any]:
    return {"query": question, "top_k": 10}


def feedback_payload(question: str, answer: dict[str, Any], rating: str) -> dict[str, Any]:
    """Feedback on one answer: its trace id, a hash of the question (never the question) and the
    cited chunk ids."""
    return {"trace_id": answer["trace_id"], "rating": rating, "categories": [],
            "query_hash": hashlib.sha256(question.encode()).hexdigest()[:32],
            "chunk_ids": [c["chunk_id"] for c in answer.get("citations") or [] if c.get("chunk_id")][:5],
            "index_version": answer.get("index_version")}


def batch_payload(questions: list[str]) -> dict[str, Any]:
    return {"items": [{"query": q} for q in questions]}


def _signal(name: str) -> None:
    """Count one occurrence as its own Locust series (response time 0: it is a counter)."""
    events.request.fire(request_type="QUALITY", name=name, response_time=0, response_length=0, exception=None,
                        context={})


class MixedCorpusUser(HttpUser):
    wait_time = between(0.05, 0.3)

    def on_start(self) -> None:
        self.key, self.tenant = random.choice(_USERS)
        self.reads = _READS[self.tenant]
        self.comparisons = _COMPARISONS.get(self.tenant) or self.reads
        self.headers = {"X-API-Key": self.key}
        self.last: dict[str, Any] | None = None

    def _ask(self, question: str, name: str) -> None:
        with self.client.post("/v1/query", json=query_payload(question), headers=self.headers, name=name,
                              catch_response=True) as response:
            if response.status_code == 429:
                response.success()  # back-pressure is an expected, controlled answer under overload
                _signal("BACK_PRESSURE_429")
                return
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
                return
            body = response.json()
            self.last = {"question": question, "body": body}
            if body.get("degraded"):
                _signal("DEGRADED")
            if body.get("cache_hit"):
                _signal("CACHE_HIT")
            if body.get("abstained"):
                _signal("ABSTAINED")
            elif not body.get("citations"):
                _signal("ANSWER_NO_CITATION")

    @task(5)
    def read(self) -> None:
        self._ask(random.choice(self.reads), "/v1/query [read]")

    @task(2)
    def comparison(self) -> None:
        self._ask(random.choice(self.comparisons), "/v1/query [comparison]")

    @task(1)
    def retrieve(self) -> None:
        self.client.post("/v1/retrieve", json=retrieve_payload(random.choice(self.reads)),
                         headers=self.headers, name="/v1/retrieve")

    @task(1)
    def feedback(self) -> None:
        """A write that competes with reads: privacy-safe feedback on the last answer."""
        if self.last is None:
            return
        payload = feedback_payload(self.last["question"], self.last["body"], random.choice(["up", "down"]))
        self.client.post("/v1/feedback", json=payload, headers=self.headers, name="/v1/feedback [write]")

    @task(1)
    def batch(self) -> None:
        """A queued job that competes for the bounded worker pool (not run inline)."""
        payload = batch_payload(random.sample(self.reads, k=min(3, len(self.reads))))
        with self.client.post("/v1/batch-jobs", json=payload, headers=self.headers,
                              name="/v1/batch-jobs [write]", catch_response=True) as response:
            if response.status_code in (202, 429):
                response.success()
            else:
                response.failure(f"status {response.status_code}")
