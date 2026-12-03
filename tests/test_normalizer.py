"""Adversarial unit tests for PrismEval's deterministic normalizer (50+ test cases)."""

from __future__ import annotations

import json
import pytest

from factory.eval_schemas import AnswerType
from factory.normalizer import parse_and_normalize


NUMERIC_ADVERSARIAL_CASES = [
    # Basic & whitespace
    ('{"answer": 42, "unit": null, "confidence": 0.9}', None, 42.0),
    ('{"answer": "42.5", "unit": "", "confidence": 0.8}', None, 42.5),
    ('  { "answer" : "  -17.25  " , "unit": null }  ', None, -17.25),
    # Markdown fences & prose wrapping & trailing commas
    ('```json\n{"answer": 108.4, "unit": "USD", "confidence": 0.95}\n```', "USD", 108.4),
    ('```\n{"answer": "99", "unit": null,}\n```', None, 99.0),
    ('Here is the result:\n{"answer": "3.1415", "unit": null, "confidence": 0.7}\nDone.', None, 3.1415),
    ('Reasoning: {x} -> final JSON: {"answer": 55, "unit": null}', None, 55.0),
    # Thousands separators
    ('{"answer": "1,234", "unit": null}', None, 1234.0),
    ('{"answer": "1,234,567.89", "unit": null}', None, 1234567.89),
    ('{"answer": "-12,345.6", "unit": null}', None, -12345.6),
    ('{"answer": "+2,500", "unit": null}', None, 2500.0),
    # Unicode minus signs (U+2212, U+2013, U+2014, U+2012, U+FE63, U+FF0D)
    ('{"answer": "\u221242", "unit": null}', None, -42.0),
    ('{"answer": "\u20131,200.5", "unit": null}', None, -1200.5),
    ('{"answer": "\u20143.5k", "unit": null}', None, -3500.0),
    ('{"answer": "\u20120.75", "unit": null}', None, -0.75),
    ('{"answer": "\ufe6388", "unit": null}', None, -88.0),
    ('{"answer": "\uff0d12.5", "unit": null}', None, -12.5),
    # k, M, B suffixes
    ('{"answer": "12.5k", "unit": null}', None, 12500.0),
    ('{"answer": "12.5 K", "unit": null}', None, 12500.0),
    ('{"answer": "2.3M", "unit": null}', None, 2300000.0),
    ('{"answer": "-4.2M", "unit": null}', None, -4200000.0),
    ('{"answer": "1,200k", "unit": null}', None, 1200000.0),
    ('{"answer": "1.5B", "unit": null}', None, 1500000000.0),
    ('{"answer": 42, "unit": "k"}', None, 42000.0),
    ('{"answer": 3.5, "unit": "million"}', None, 3500000.0),
    # Lowercase m / physical units must NOT be multiplied as million
    ('{"answer": "12 ms", "unit": null}', "ms", 12.0),
    ('{"answer": "12m", "unit": null}', "m", 12.0),
    ('{"answer": "100 Mbps", "unit": null}', "Mbps", 100.0),
    ('{"answer": "250 MHz", "unit": null}', "MHz", 250.0),
    # Currency & approximation markers & trailing units
    ('{"answer": "$1,250.50", "unit": null}', "USD", 1250.5),
    ('{"answer": "\u20ac40.2", "unit": null}', "EUR", 40.2),
    ('{"answer": "\u00a399", "unit": null}', "GBP", 99.0),
    ('{"answer": "~42.5", "unit": null}', None, 42.5),
    ('{"answer": "\u2248 100 units", "unit": null}', "units", 100.0),
    ('{"answer": "about 75.5 ms", "unit": null}', "ms", 75.5),
    # Percent vs fraction alignment
    ('{"answer": "42%", "unit": null}', "%", 42.0),
    ('{"answer": "42.5", "unit": "%"}', "%", 42.5),
    ('{"answer": 0.42, "unit": "fraction"}', "%", 42.0),
    ('{"answer": 0.375, "unit": "ratio"}', "%", 37.5),
    ('{"answer": "42%", "unit": null}', "ratio", 0.42),
    ('{"answer": "15%", "unit": "percent"}', None, 0.15),
    ('{"answer": "1.2e3", "unit": null}', None, 1200.0),
]


@pytest.mark.parametrize("raw_reply,expected_unit,expected_val", NUMERIC_ADVERSARIAL_CASES)
def test_numeric_adversarial_cases(raw_reply, expected_unit, expected_val):
    pred = parse_and_normalize(
        raw_reply=raw_reply,
        answer_type=AnswerType.NUMERIC,
        expected_unit=expected_unit,
    )
    assert pred.parse_ok is True, f"Failed to parse: {raw_reply} ({pred.parse_error})"
    assert pred.is_refusal is False
    assert pred.normalized_answer == pytest.approx(expected_val, rel=1e-9, abs=1e-9)


DISCRETE_ADVERSARIAL_CASES = [
    # Option letters vs option values
    ('{"answer": "A", "unit": null, "confidence": 0.9}', ["Growth", "Deficit", "Margin"], "growth"),
    ('{"answer": "b", "unit": null}', ["Growth", "Deficit", "Margin"], "deficit"),
    ('{"answer": "(C)", "unit": null}', ["Growth", "Deficit", "Margin"], "margin"),
    ('{"answer": "Option B", "unit": null}', ["Growth", "Deficit", "Margin"], "deficit"),
    ('{"answer": "A) Growth", "unit": null}', ["Growth", "Deficit", "Margin"], "growth"),
    ('{"answer": "B: Deficit", "unit": null}', ["Growth", "Deficit", "Margin"], "deficit"),
    ('{"answer": "B", "unit": null}', {"A": "Node_1", "B": "Node_2"}, "node_2"),
    # Whitespace & case canonicalization
    ('{"answer": "  Series   Alpha ", "unit": null}', None, "series alpha"),
    ('{"answer": "node\u22123", "unit": null}', None, "node-3"),
]


@pytest.mark.parametrize("raw_reply,choices,expected", DISCRETE_ADVERSARIAL_CASES)
def test_discrete_adversarial_cases(raw_reply, choices, expected):
    pred = parse_and_normalize(
        raw_reply=raw_reply,
        answer_type=AnswerType.DISCRETE,
        choices=choices,
    )
    assert pred.parse_ok is True
    assert pred.is_refusal is False
    assert pred.normalized_answer == expected


REFUSAL_CASES = [
    '{"answer": "cannot determine", "unit": null, "confidence": 0.9}',
    '{"answer": "Unable to read the values from this blank image", "unit": null}',
    '{"answer": "Not enough information provided.", "unit": null}',
    '{"answer": "N/A", "unit": null}',
    '{"answer": "Image is blank", "unit": null}',
    '{"answer": "unknown", "unit": null}',
    '{"answer": "Impossible to determine from the chart", "unit": null}',
]


@pytest.mark.parametrize("raw_reply", REFUSAL_CASES)
def test_refusal_cases(raw_reply):
    pred = parse_and_normalize(raw_reply=raw_reply, answer_type=AnswerType.NUMERIC)
    assert pred.parse_ok is True
    assert pred.is_refusal is True


INVALID_PARSE_CASES = [
    "",
    "   \n  ",
    "The answer is 42.",
    '{"unit": "USD", "confidence": 0.5}',  # missing answer key
    '{"answer": null, "unit": null}',
    '{"answer": "", "unit": null}',
    '{"answer": true, "unit": null}',
    '{"answer": [1, 2, 3], "unit": null}',
    '{"answer": "not_a_number", "unit": null}',
    '{"answer": "12 34", "unit": null}',
]


@pytest.mark.parametrize("raw_reply", INVALID_PARSE_CASES)
def test_unparseable_numeric_cases(raw_reply):
    pred = parse_and_normalize(raw_reply=raw_reply, answer_type=AnswerType.NUMERIC)
    assert pred.parse_ok is False
    assert pred.normalized_answer is None


def test_total_adversarial_strings_exceeds_50():
    total = (
        len(NUMERIC_ADVERSARIAL_CASES)
        + len(DISCRETE_ADVERSARIAL_CASES)
        + len(REFUSAL_CASES)
        + len(INVALID_PARSE_CASES)
    )
    assert total >= 50
