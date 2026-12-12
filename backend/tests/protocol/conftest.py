"""Fixtures of the protocol tests.

``package`` builds the quick review package ONCE per session (fabricated patient cohort,
small synthetic corpus, 36 scenarios) in a temporary directory; nothing is written into the
repository."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="session")
def package(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from app.evaluation.protocol.review_package import build_review_package

    root = tmp_path_factory.mktemp("review_package")
    out, work = root / "out", root / "work"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("INSPECT_RAG_ARTIFACT_DIR", str(root / "artifacts"))
        returned = build_review_package(out, work, quick=True)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    return {"out": out, "work": work, "results": results, "returned": returned}


@pytest.fixture(scope="module")
def small_cohort(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A small fabricated cohort that a test may damage (module scope: one per test file)."""
    from app.evaluation.protocol import patient_study as ps

    work = tmp_path_factory.mktemp("small_cohort")
    ctx, root = ps.fabricated_context(work, n_patients=40, seed=5)
    return {"ctx": ctx, "root": Path(root), "registry": ps.load_registry(ctx, root), "policy": ps.research_policy()}
