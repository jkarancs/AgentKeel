"""Deterministic scorers — no model, no network, fully golden-testable.

Each scorer maps one contestant output for one task to a :class:`ScoreResult`: a
0–1 ``score`` (the matrix quality axis for that cell), an optional ``passed``
boolean, and a ``detail`` dict persisted verbatim as the cell's ``scores_json``.
Suite-level metrics (dedupe precision/recall/F1, structured schema-valid rate)
are derived from these per-cell details at report time — the scorer stays local
to one cell so the runner can score, persist, and resume cell by cell.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScoreResult:
    """One scored cell. ``score`` is the 0–1 quality used by the matrix/frontier."""

    score: float
    passed: bool | None = None
    detail: dict[str, Any] = field(default_factory=dict)


# -- dedupe: relation-classification accuracy (P/R/F1 aggregated in report) -------------------


def score_dedupe(predicted: str, golden: str) -> ScoreResult:
    """Exact-relation match for one candidate pair.

    The per-cell score is 1.0 iff the predicted relation equals the golden label; the
    duplicate-class precision/recall/F1 the report shows is computed from the stored
    (predicted, golden) pairs across the suite (``duplicate`` is the positive class,
    ``overlapping``/``distinct`` are negatives — matching the P3 curator's convention).
    """
    correct = predicted == golden
    return ScoreResult(
        score=1.0 if correct else 0.0,
        passed=correct,
        detail={"predicted": predicted, "golden": golden},
    )


# -- structured: schema-valid-JSON rate + field accuracy -------------------------------------

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def score_structured(
    output: str, schema: dict[str, str], golden: dict[str, Any]
) -> ScoreResult:
    """Parse ``output`` as JSON and score it against a field→type schema and golden values.

    Two orthogonal signals, both surfaced in ``detail``:

    * ``schema_valid`` — the output parsed to an object with every schema field present and
      of the declared JSON type (extra fields are tolerated but listed). This is the
      per-model tool-readiness canary.
    * ``field_accuracy`` — fraction of golden fields whose value matches (case/space-insensitive
      for strings, numeric-tolerant for numbers). The cell ``score`` is this fraction; an
      unparseable reply scores 0.
    """
    parsed = _loads_lenient(output)
    if not isinstance(parsed, dict):
        return ScoreResult(
            score=0.0,
            passed=False,
            detail={
                "schema_valid": False,
                "field_accuracy": 0.0,
                "reason": "output did not parse as a JSON object",
            },
        )

    missing = [field_name for field_name in schema if field_name not in parsed]
    wrong_type = [
        field_name
        for field_name, declared in schema.items()
        if field_name in parsed and not _type_matches(declared, parsed[field_name])
    ]
    schema_valid = not missing and not wrong_type

    matched = [
        key for key, want in golden.items() if key in parsed and _values_match(parsed[key], want)
    ]
    field_accuracy = len(matched) / len(golden) if golden else 1.0

    return ScoreResult(
        score=field_accuracy,
        passed=schema_valid and field_accuracy == 1.0,
        detail={
            "schema_valid": schema_valid,
            "field_accuracy": field_accuracy,
            "matched_fields": sorted(matched),
            "missing_fields": sorted(missing),
            "wrong_type_fields": sorted(wrong_type),
            "extra_fields": sorted(set(parsed) - set(schema)),
        },
    )


def _loads_lenient(text: str) -> Any:
    """Parse JSON, tolerating ``` fences and surrounding prose the way models emit them."""
    stripped = _strip_fences(text)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    start, end = stripped.find("{"), stripped.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rstrip()
        if text.endswith("```"):
            text = text[: -len("```")]
    return text.strip()


def _type_matches(declared: str, value: Any) -> bool:
    expected = _JSON_TYPES.get(declared)
    if expected is None:
        return True  # unknown declared type — don't penalize
    if declared == "number" and isinstance(value, bool):
        return False  # bool is an int subclass; a boolean is not a number here
    if declared == "integer" and isinstance(value, bool):
        return False
    return isinstance(value, expected)


def _values_match(got: Any, want: Any) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return got == want
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return math.isclose(float(got), float(want), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(want, list) and isinstance(got, list):
        return _norm_list(got) == _norm_list(want)
    if isinstance(want, str) and isinstance(got, str):
        return got.strip().casefold() == want.strip().casefold()
    return got == want


def _norm_list(values: list[Any]) -> list[str]:
    return sorted(str(value).strip().casefold() for value in values)
