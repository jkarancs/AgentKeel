"""Deterministic scorers, golden-tested (no model, no network)."""

from __future__ import annotations

from agentkeel.evals.scorers import score_dedupe, score_structured

SCHEMA = {"vendor": "string", "total": "number", "paid": "boolean", "items": "array"}
GOLDEN = {"vendor": "Acme Corp", "total": 1240.5, "paid": True, "items": ["a", "b"]}
VALID = '{"vendor": "Acme Corp", "total": 1240.5, "paid": true, "items": ["a", "b"]}'


class TestDedupe:
    def test_correct_relation_scores_one(self) -> None:
        result = score_dedupe("duplicate", "duplicate")
        assert result.score == 1.0 and result.passed is True
        assert result.detail == {"predicted": "duplicate", "golden": "duplicate"}

    def test_wrong_relation_scores_zero(self) -> None:
        result = score_dedupe("duplicate", "distinct")
        assert result.score == 0.0 and result.passed is False


class TestStructured:
    def test_exact_match_is_valid_and_perfect(self) -> None:
        output = '{"vendor": "Acme Corp", "total": 1240.5, "paid": true, "items": ["a", "b"]}'
        result = score_structured(output, SCHEMA, GOLDEN)
        assert result.score == 1.0
        assert result.detail["schema_valid"] is True
        assert result.passed is True

    def test_case_and_space_insensitive_strings(self) -> None:
        output = '{"vendor": "  acme corp ", "total": 1240.5, "paid": true, "items": ["b", "a"]}'
        result = score_structured(output, SCHEMA, GOLDEN)
        assert result.score == 1.0  # casefold + array order-insensitive

    def test_numeric_tolerance(self) -> None:
        output = '{"vendor": "Acme Corp", "total": 1240.50, "paid": true, "items": ["a", "b"]}'
        assert score_structured(output, SCHEMA, GOLDEN).score == 1.0

    def test_missing_field_is_schema_invalid(self) -> None:
        output = '{"vendor": "Acme Corp", "total": 1240.5, "paid": true}'  # no items
        result = score_structured(output, SCHEMA, GOLDEN)
        assert result.detail["schema_valid"] is False
        assert "items" in result.detail["missing_fields"]
        assert result.score == 0.75  # 3 of 4 golden fields matched

    def test_wrong_type_is_schema_invalid(self) -> None:
        output = '{"vendor": "Acme Corp", "total": "1240.5", "paid": true, "items": ["a", "b"]}'
        result = score_structured(output, SCHEMA, GOLDEN)
        assert result.detail["schema_valid"] is False
        assert "total" in result.detail["wrong_type_fields"]

    def test_boolean_is_not_a_number(self) -> None:
        result = score_structured('{"n": true}', {"n": "number"}, {"n": True})
        assert result.detail["schema_valid"] is False  # bool must not satisfy number

    def test_non_json_scores_zero(self) -> None:
        result = score_structured("sorry, I can't do that", SCHEMA, GOLDEN)
        assert result.score == 0.0
        assert result.detail["schema_valid"] is False

    def test_code_fenced_json_tolerated(self) -> None:
        assert score_structured(f"```json\n{VALID}\n```", SCHEMA, GOLDEN).score == 1.0

    def test_prose_wrapped_json_extracted(self) -> None:
        assert score_structured(f"Here you go: {VALID} done", SCHEMA, GOLDEN).score == 1.0

    def test_extra_fields_tolerated_but_listed(self) -> None:
        output = VALID[:-1] + ', "x": 1}'  # inject an extra field before the closing brace
        result = score_structured(output, SCHEMA, GOLDEN)
        assert result.detail["schema_valid"] is True
        assert result.detail["extra_fields"] == ["x"]
