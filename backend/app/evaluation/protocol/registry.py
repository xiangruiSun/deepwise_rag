"""Metric dictionary (design section 11).

Each metric needs an owner, decision, numerator, eligible denominator, aggregation unit,
window, exclusions, version, uncertainty and action when it deteriorates.  The dictionary is
a versioned file; this module validates it and renders it.  A metric that does not apply is
marked ``applicable: false`` with a reason — it is not silently absent.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml

REQUIRED_FIELDS = ("owner", "decision", "numerator", "denominator", "unit", "window", "exclusions", "version",
                   "uncertainty", "action")
LAYERS = ("retrieval", "context", "answer", "tools_and_dependencies", "task", "safety", "operations",
          "data_quality", "telemetry", "evaluators")
DESIGN_DIR = Path(__file__).resolve().parents[4] / "configs" / "evaluation_design"


def load_dictionary(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or DESIGN_DIR / "metric_dictionary.yaml").read_text(encoding="utf-8"))


def validate_dictionary(dictionary: dict[str, Any], check_imports: bool = True) -> list[str]:
    """Return the list of problems (empty = valid)."""
    problems: list[str] = []
    seen: set[str] = set()
    if not dictionary.get("version"):
        problems.append("the dictionary has no version")
    for metric in dictionary.get("metrics", []):
        name = metric.get("name", "<unnamed>")
        if name in seen:
            problems.append(f"{name}: defined twice")
        seen.add(name)
        for key in REQUIRED_FIELDS:
            if not str(metric.get(key, "")).strip():
                problems.append(f"{name}: missing '{key}'")
        if metric.get("layer") not in LAYERS:
            problems.append(f"{name}: unknown layer '{metric.get('layer')}'")
        if not metric.get("tracks") or set(metric["tracks"]) - {"patient", "enterprise"}:
            problems.append(f"{name}: tracks must be a non-empty subset of patient/enterprise")
        if metric.get("applicable", True) is False:
            if not metric.get("inapplicable_reason"):
                problems.append(f"{name}: an inapplicable metric needs a reason")
            continue
        target = metric.get("implemented_by")
        if not target:
            problems.append(f"{name}: no implementation is named")
        elif check_imports and not _resolves(target):
            problems.append(f"{name}: {target} cannot be resolved to a module or an attribute of one")
    return problems


def _resolves(target: str) -> bool:
    """``target`` names an importable module, or an attribute of one.  The module form is tried
    first so that the answer does not depend on which submodules happen to be imported."""
    try:
        importlib.import_module(target)
        return True
    except ImportError:
        pass
    module_name, _, attribute = target.rpartition(".")
    if not module_name:
        return False
    try:
        return hasattr(importlib.import_module(module_name), attribute)
    except ImportError:
        return False


def render_dictionary(dictionary: dict[str, Any]) -> str:
    lines = [f"Metric dictionary `{dictionary['version']}` — owners are roles ({dictionary.get('owner_status')}).", "",
             "| Metric | Layer | Tracks | Owner | Decision | Numerator | Denominator | Unit | Window | Exclusions | "
             "Version | Uncertainty | Action |", "|" + "---|" * 13]
    for m in dictionary["metrics"]:
        if m.get("applicable", True) is False:
            lines.append(f"| {m['name']} | {m['layer']} | {', '.join(m['tracks'])} | {m['owner']} | "
                         f"NOT APPLICABLE: {m['inapplicable_reason']} | | | | | | | | |")
            continue
        cells = [m["name"], m["layer"], ", ".join(m["tracks"]), *(str(m[k]) for k in REQUIRED_FIELDS)]
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    return "\n".join(lines) + "\n"
