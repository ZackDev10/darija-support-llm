"""Integrity tests guarding the evaluation pipeline.

These are cheap, offline tests: they never call an LLM. They verify that the
golden set is well-formed and uncorrupted, and that the rubric's Pydantic
models behave correctly for downstream report generation.
"""
import json
from pathlib import Path

import pytest

from eval.rubric import EvaluationCriteria, EvaluationResult

BASE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_SET_PATH = BASE_DIR / "eval" / "golden_set.json"

REQUIRED_KEYS = {
    "id",
    "category",
    "intent",
    "user_query",
    "reference_response",
    "key_resolution_points",
    "negative_indicators",
}

TEXT_FIELDS = ("user_query", "reference_response")
LIST_FIELDS = ("key_resolution_points", "negative_indicators")


@pytest.fixture(scope="module")
def golden_set():
    with open(GOLDEN_SET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_golden_set_exists_and_is_populated(golden_set):
    assert GOLDEN_SET_PATH.exists(), "Golden set file is missing"
    assert isinstance(golden_set, list)
    assert len(golden_set) == 20, f"Expected 20 cases, found {len(golden_set)}"


def test_all_cases_have_required_keys(golden_set):
    for case in golden_set:
        missing = REQUIRED_KEYS - case.keys()
        assert not missing, f"Case {case.get('id', '<no id>')} missing keys: {sorted(missing)}"


def test_case_field_types_are_valid(golden_set):
    for case in golden_set:
        for field in ("id", "category", "intent", *TEXT_FIELDS):
            value = case[field]
            assert isinstance(value, str) and value.strip(), (
                f"Case {case['id']} field '{field}' must be a non-empty string, got {value!r}"
            )
        for field in LIST_FIELDS:
            value = case[field]
            assert isinstance(value, list) and value, (
                f"Case {case['id']} field '{field}' must be a non-empty list"
            )
            assert all(isinstance(item, str) and item.strip() for item in value), (
                f"Case {case['id']} field '{field}' must contain non-empty strings"
            )


def test_case_ids_are_unique(golden_set):
    ids = [case["id"] for case in golden_set]
    assert len(set(ids)) == len(ids), f"Duplicate case ids detected: {ids}"


def test_darija_text_fields_are_ascii(golden_set):
    """Guards against mojibake: the corpus is intentionally Arabizi (Latin script
    with digits), so any non-ASCII character signals a corrupted file."""
    for case in golden_set:
        for field in TEXT_FIELDS:
            value = case[field]
            assert value.isascii(), (
                f"Case {case['id']} field '{field}' contains non-ASCII characters "
                f"(possible encoding corruption): {value!r}"
            )


def test_composite_score_calculation():
    criteria = EvaluationCriteria(
        accuracy_score=5,
        dialect_authenticity_score=4,
        tone_score=3,
        justification="Solid technical answer with slightly stiff tone.",
    )
    # 5*0.45 + 4*0.35 + 3*0.20 = 2.25 + 1.40 + 0.60 = 4.25
    assert criteria.composite_score == pytest.approx(4.25)


def test_evaluation_result_round_trip_serialization():
    result = EvaluationResult(
        test_case_id="TC-001",
        category="authentication",
        model_identifier="test-model",
        user_query="Salam, nsit l mot de passe dyali.",
        model_output="Makayn ta mochkil! Click 3la 'Mot de passe oublie'.",
        metrics=EvaluationCriteria(
            accuracy_score=5,
            dialect_authenticity_score=5,
            tone_score=4,
            justification="Accurate, native Darija, warm tone.",
        ),
    )
    serialized = result.model_dump()
    # 5*0.45 + 5*0.35 + 4*0.20 = 2.25 + 1.75 + 0.80 = 4.80
    assert serialized["metrics"]["composite_score"] == pytest.approx(4.80)

    json_payload = result.model_dump_json()
    restored = EvaluationResult.model_validate_json(json_payload)

    assert restored.test_case_id == result.test_case_id
    assert restored.metrics.composite_score == pytest.approx(result.metrics.composite_score)
    assert restored == result

    # The composite must also survive a JSON string round-trip, since reports are
    # written to disk and re-read by the reporting tooling.
    reparsed = json.loads(json_payload)
    assert reparsed["metrics"]["composite_score"] == pytest.approx(4.80)


def test_evaluation_criteria_rejects_out_of_range_scores():
    with pytest.raises(ValueError):
        EvaluationCriteria(
            accuracy_score=6,
            dialect_authenticity_score=3,
            tone_score=3,
            justification="Score outside the allowed 1-5 range.",
        )
