"""Contract test of ``loadtest/locustfile_mixed.py`` (evaluation design 02, section 9).

The mixed-workload load test needs a RUNNING API with its stores and was NOT executed.  What can
be checked offline is that the file sends bodies the API accepts and reads fields the API
returns: every task of the Locust user is driven ONCE through the in-process API here.  This
measures no latency and no throughput."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.v1 import BatchJobRequest, FeedbackRequest
from app.core.container import AppContext
from app.corpus.service import QueryRequest
from app.main import create_app
from tests.corpus.conftest import Corpus

LOCUSTFILE = Path(__file__).resolve().parents[3] / "loadtest" / "locustfile_mixed.py"
KEYS = {"t0-key": {"user": "alice", "role": "researcher", "scopes": [], "tenant": "tenant-000"}}


class _Recorded:
    """What Locust's ``catch_response`` context gives a task."""

    def __init__(self, response: Any, name: str, log: list[dict[str, Any]]) -> None:
        self._response, self.status_code = response, response.status_code
        self._row = {"name": name, "status": response.status_code, "failure": None}
        log.append(self._row)

    def json(self) -> Any:
        return self._response.json()

    def success(self) -> None:
        self._row["failure"] = None

    def failure(self, reason: str) -> None:
        self._row["failure"] = reason

    def __enter__(self) -> _Recorded:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _Client:
    def __init__(self, client: TestClient, log: list[dict[str, Any]]) -> None:
        self._client, self._log = client, log

    def post(self, url: str, json: dict[str, Any], headers: dict[str, str], name: str = "",
             catch_response: bool = False) -> _Recorded:
        return _Recorded(self._client.post(url, json=json, headers=headers), name or url, self._log)


@pytest.fixture()
def locustfile(corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, list[dict[str, Any]]]]:
    """Import the load test with a stand-in for the ``locust`` package (not installed here)."""
    signals: list[dict[str, Any]] = []
    fake = types.ModuleType("locust")
    fake.HttpUser = type("HttpUser", (), {})                                  # type: ignore[attr-defined]
    fake.between = lambda low, high: (low, high)                              # type: ignore[attr-defined]
    fake.task = lambda weight: (lambda fn: fn)                                # type: ignore[attr-defined]
    fake.events = types.SimpleNamespace(                                      # type: ignore[attr-defined]
        request=types.SimpleNamespace(fire=lambda **kw: signals.append(kw)))
    monkeypatch.setitem(sys.modules, "locust", fake)
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps(KEYS), encoding="utf-8")
    monkeypatch.setenv("CORPUS_QUERIES", str(corpus.data_dir / "eval" / "queries.jsonl"))
    monkeypatch.setenv("CORPUS_KEYS", str(keys))
    spec = importlib.util.spec_from_file_location("locustfile_mixed_under_test", LOCUSTFILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module, signals


def test_the_request_bodies_validate_against_the_api_models(locustfile: tuple[Any, list[dict[str, Any]]]) -> None:
    module, _signals = locustfile
    answer = {"trace_id": "a" * 32, "index_version": "corpus_chunks_v0001",
              "citations": [{"chunk_id": "doc_x-00000"}, {"chunk_id": None}]}
    QueryRequest.model_validate(module.query_payload("what changed?"))
    QueryRequest.model_validate(module.retrieve_payload("what changed?"))
    feedback = FeedbackRequest.model_validate(module.feedback_payload("what changed?", answer, "down"))
    assert feedback.chunk_ids == ["doc_x-00000"] and "what changed?" not in json.dumps(feedback.model_dump())
    # the body this file sent before it was checked (numeric rating, no trace id) is refused
    good = module.feedback_payload("what changed?", answer, "down")
    with pytest.raises(ValidationError):
        FeedbackRequest.model_validate({**good, "rating": 1})
    with pytest.raises(ValidationError):
        FeedbackRequest.model_validate({k: v for k, v in good.items() if k != "trace_id"})
    batch = BatchJobRequest.model_validate(module.batch_payload(["q1", "q2"]))
    assert batch.items is not None and len(batch.items) == 2 and batch.run_now is False


def test_every_task_of_the_mixed_user_is_accepted_by_the_in_process_api(
        ctx: AppContext, corpus: Corpus, locustfile: tuple[Any, list[dict[str, Any]]]) -> None:
    module, signals = locustfile
    settings = ctx.settings.model_copy(update={"api_keys_json": json.dumps(KEYS)})
    log: list[dict[str, Any]] = []
    with TestClient(create_app(dataclasses.replace(ctx, settings=settings))) as api:
        api.app.state.corpus = corpus.runtime  # type: ignore[attr-defined]
        user = module.MixedCorpusUser()
        user.client = _Client(api, log)
        user.on_start()
        assert (user.key, user.tenant) == ("t0-key", "tenant-000") and user.reads and user.comparisons
        user.feedback()                                   # nothing answered yet: no request is sent
        assert log == []
        user.read()
        user.comparison()
        user.retrieve()
        user.feedback()
        user.batch()
    assert [row["name"] for row in log] == ["/v1/query [read]", "/v1/query [comparison]", "/v1/retrieve",
                                            "/v1/feedback [write]", "/v1/batch-jobs [write]"]
    assert [row["status"] for row in log] == [200, 200, 200, 201, 202], log
    assert all(row["failure"] is None for row in log)
    assert {s["name"] for s in signals} <= {"DEGRADED", "CACHE_HIT", "ABSTAINED", "ANSWER_NO_CITATION",
                                             "BACK_PRESSURE_429"}
    assert all(s["request_type"] == "QUALITY" for s in signals)
