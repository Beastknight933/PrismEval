"""Deterministic structured-JSON parser and answer normalizer for PrismEval.

Handles JSON extraction from raw/fenced model output, refusal detection,
thousands separators, k/M suffixes, percent vs fraction, Unicode minus signs,
currency/unit stripping, and option-letter vs option-value resolution.
"""

from __future__ import annotations

import json
import re
from typing import Any

from factory.eval_schemas import AnswerType, NormalizedPrediction

_UNICODE_MINUS_MAP = str.maketrans(
    {
        "\u2212": "-",  # minus sign
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2012": "-",  # figure dash
        "\ufe63": "-",  # small hyphen-minus
        "\uff0d": "-",  # fullwidth hyphen-minus
    }
)

_REFUSAL_PHRASES = (
    "cannot determine",
    "can't determine",
    "unable to determine",
    "cannot be determined",
    "impossible to determine",
    "cannot read",
    "can't read",
    "unable to read",
    "cannot tell",
    "can't tell",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not enough information",
    "insufficient information",
    "no image",
    "blank image",
    "image is blank",
    "empty image",
    "cannot see",
    "can't see",
    "not visible",
    "unreadable",
)

_EXACT_REFUSAL_TOKENS = {"n/a", "na", "unknown", "none", "refuse", "refused", "indeterminate"}

_PERCENT_UNIT_TOKENS = {"%", "pct", "percent", "percentage"}
_FRACTION_UNIT_TOKENS = {"fraction", "ratio", "proportion", "decimal"}

_CURRENCY_PREFIX_RE = re.compile(r"^[\$\€\£\¥\₹]\s*")
_APPROX_PREFIX_RE = re.compile(
    r"^(?:(?:~|≈)\s*|(?:approximately|approx\.?|about)\s+)", re.IGNORECASE
)
_THOUSANDS_RE = re.compile(r"^([+-]?\d{1,3}(?:,\d{3})+)(\.\d+)?$")
_NUMBER_AND_SUFFIX_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([kKmMbB%]?)(?:\s*(.*))?$"
)
_OPTION_PREFIX_RE = re.compile(
    r"^(?:option\s+)?\(?([A-Za-z])\)?(?:[\.\)\:\-\s]+(.+))?$", re.IGNORECASE
)


def canonicalize_discrete(value: Any) -> str:
    """Canonicalize a discrete answer string for exact-match grading."""
    text = str(value).translate(_UNICODE_MINUS_MAP).strip()
    text = re.sub(r"\s+", " ", text)
    return text.casefold()


def is_refusal_text(value: Any) -> bool:
    """Detect whether a reply or answer field expresses abstention/refusal."""
    if value is None:
        return False
    text = str(value).translate(_UNICODE_MINUS_MAP).strip().casefold()
    if not text:
        return False
    if text in _EXACT_REFUSAL_TOKENS:
        return True
    return any(phrase in text for phrase in _REFUSAL_PHRASES)


def _strip_trailing_commas(json_text: str) -> str:
    """Remove simple trailing commas before '}' or ']'."""
    return re.sub(r",\s*([}\]])", r"\1", json_text)


def extract_json_object(raw_reply: str) -> dict[str, Any] | None:
    """Extract the structured JSON payload from raw text or fenced blocks."""
    if not raw_reply or not raw_reply.strip():
        return None

    text = raw_reply.strip()

    # 1. Try direct parse first.
    for candidate in (text, _strip_trailing_commas(text)):
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass

    # 2. Try markdown fenced blocks.
    fence_matches = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    for block in fence_matches:
        for candidate in (block.strip(), _strip_trailing_commas(block.strip())):
            try:
                loaded = json.loads(candidate)
                if isinstance(loaded, dict):
                    return loaded
            except json.JSONDecodeError:
                pass

    # 3. Scan for balanced {...} substrings in prose.
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        snippet = text[idx:]
        try:
            loaded, _ = decoder.raw_decode(snippet)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            # Retry after stripping trailing commas up to matching brace.
            cleaned = _strip_trailing_commas(snippet)
            try:
                loaded, _ = decoder.raw_decode(cleaned)
                if isinstance(loaded, dict):
                    return loaded
            except json.JSONDecodeError:
                continue

    return None


def _build_choice_map(choices: list[str] | dict[str, str] | None) -> dict[str, str]:
    """Map option letters (A, B, ...) and canonical values to canonical choice values."""
    if not choices:
        return {}
    mapping: dict[str, str] = {}
    if isinstance(choices, dict):
        for key, val in choices.items():
            canon_val = canonicalize_discrete(val)
            mapping[canonicalize_discrete(key)] = canon_val
            mapping[canon_val] = canon_val
    else:
        for idx, val in enumerate(choices):
            letter = chr(ord("a") + idx)
            canon_val = canonicalize_discrete(val)
            mapping[letter] = canon_val
            mapping[canon_val] = canon_val
    return mapping


def normalize_discrete_answer(
    raw_answer: Any,
    choices: list[str] | dict[str, str] | None = None,
) -> str | None:
    """Normalize discrete answers, resolving option letters to option values when applicable."""
    if raw_answer is None or isinstance(raw_answer, (dict, list, bool)):
        return None
    text = str(raw_answer).translate(_UNICODE_MINUS_MAP).strip()
    if not text:
        return None

    choice_map = _build_choice_map(choices)
    canon = canonicalize_discrete(text)

    if choice_map:
        if canon in choice_map:
            return choice_map[canon]
        match = _OPTION_PREFIX_RE.match(text)
        if match:
            letter = match.group(1).casefold()
            rest = match.group(2)
            if rest is not None and canonicalize_discrete(rest) in choice_map:
                return choice_map[canonicalize_discrete(rest)]
            if letter in choice_map:
                return choice_map[letter]

    return canon


def _clean_numeric_string(raw_text: str) -> tuple[str, str | None]:
    """Strip currency/approx prefixes and thousands separators, returning (cleaned, inferred_unit)."""
    text = raw_text.translate(_UNICODE_MINUS_MAP).strip()
    text = _APPROX_PREFIX_RE.sub("", text).strip()

    inferred_unit: str | None = None
    currency_match = _CURRENCY_PREFIX_RE.match(text)
    if currency_match:
        inferred_unit = currency_match.group(0).strip()
        text = text[currency_match.end() :].strip()

    # Remove valid thousands separators (e.g. 1,234,567.89 or -12,345k or 1,200%).
    # Extract leading numeric token with commas before suffix/unit.
    comma_num_match = re.match(
        r"^([+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?)(.*)$",
        text,
    )
    if comma_num_match:
        num_part = comma_num_match.group(1).replace(",", "")
        text = num_part + comma_num_match.group(2)

    return text.strip(), inferred_unit


def normalize_numeric_answer(
    raw_answer: Any,
    reported_unit: str | None = None,
    expected_unit: str | None = None,
) -> tuple[float | None, str | None]:
    """Parse and normalize a numeric answer string/number.

    Supports Unicode minus, thousands separators, k/M/B suffixes, currency symbols,
    trailing units, and percent <-> fraction alignment when units are explicit.
    """
    if isinstance(raw_answer, bool) or raw_answer is None:
        return None, reported_unit
    if isinstance(raw_answer, (dict, list)):
        return None, reported_unit

    if isinstance(raw_answer, (int, float)):
        val = float(raw_answer)
        unit_norm = (
            reported_unit.strip()
            if isinstance(reported_unit, str) and reported_unit.strip()
            else None
        )
        return _apply_unit_multiplier_and_conversions(
            val, unit_norm, expected_unit, suffix_applied=False
        )

    text = str(raw_answer).strip()
    if not text:
        return None, reported_unit

    cleaned, currency_unit = _clean_numeric_string(text)

    # Reject spaces inside digits like "12 34" unless separated only by a unit.
    match = _NUMBER_AND_SUFFIX_RE.match(cleaned)
    if not match:
        return None, reported_unit

    num_str, suffix, trailing = match.groups()
    try:
        val = float(num_str)
    except ValueError:
        return None, reported_unit

    trailing_clean = (trailing or "").strip()
    # Reject ambiguous multi-number strings like "12 34" where trailing starts with a digit.
    if trailing_clean and trailing_clean[0].isdigit():
        return None, reported_unit

    # Guard against lowercase "m" units like "12m" or "12 ms" or "12 mm":
    # only treat 'k'/'K', 'M', and 'B' as magnitude multipliers; lowercase 'm' is a unit
    # per spec ("k and M suffixes").
    suffix_applied = False
    if suffix in {"k", "K"}:
        val *= 1_000.0
        suffix_applied = True
    elif suffix == "M":
        # Avoid multiplying if trailing starts with letters like "Mbps" or "MHz" -> keep as unit.
        if trailing_clean and re.match(r"^[A-Za-z]", trailing_clean):
            trailing_clean = f"{suffix}{trailing_clean}"
        else:
            val *= 1_000_000.0
            suffix_applied = True
    elif suffix in {"B", "b"}:
        if trailing_clean and re.match(r"^[A-Za-z]", trailing_clean):
            trailing_clean = f"{suffix}{trailing_clean}"
        elif suffix == "B":
            val *= 1_000_000_000.0
            suffix_applied = True
        else:
            trailing_clean = suffix
    elif suffix == "m":
        # Lowercase 'm' is meters/minutes/milli-prefix, not million.
        trailing_clean = f"{suffix}{trailing_clean}".strip()
    elif suffix == "%":
        trailing_clean = "%"

    effective_unit = (
        reported_unit.strip()
        if isinstance(reported_unit, str) and reported_unit.strip()
        else (trailing_clean or currency_unit)
    )

    return _apply_unit_multiplier_and_conversions(
        val, effective_unit, expected_unit, suffix_applied=suffix_applied
    )


def _apply_unit_multiplier_and_conversions(
    val: float,
    effective_unit: str | None,
    expected_unit: str | None,
    suffix_applied: bool,
) -> tuple[float, str | None]:
    """Apply unit-based magnitude multipliers (if not already applied) and % <-> fraction."""
    if not suffix_applied and effective_unit:
        eff_lower = effective_unit.casefold()
        if eff_lower in {"k", "thousand", "thousands"}:
            val *= 1_000.0
            effective_unit = None
        elif eff_lower in {"million", "millions"} or effective_unit == "M":
            val *= 1_000_000.0
            effective_unit = None
        elif eff_lower in {"billion", "billions"} or effective_unit == "B":
            val *= 1_000_000_000.0
            effective_unit = None

    return _apply_unit_conversions(val, effective_unit, expected_unit)


def _apply_unit_conversions(
    val: float,
    reported_unit: str | None,
    expected_unit: str | None,
) -> tuple[float, str | None]:
    """Align percent vs fraction representations when units specify it."""
    rep_l = reported_unit.strip().casefold() if reported_unit else ""
    exp_l = expected_unit.strip().casefold() if expected_unit else ""

    if exp_l in _PERCENT_UNIT_TOKENS:
        if rep_l in _FRACTION_UNIT_TOKENS:
            return val * 100.0, "%"
        if rep_l in _PERCENT_UNIT_TOKENS:
            return val, "%"
    elif exp_l in _FRACTION_UNIT_TOKENS or not exp_l:
        if rep_l in _PERCENT_UNIT_TOKENS:
            return val / 100.0, (expected_unit or "fraction")

    return val, reported_unit


def parse_and_normalize(
    raw_reply: str,
    answer_type: AnswerType,
    expected_unit: str | None = None,
    choices: list[str] | dict[str, str] | None = None,
) -> NormalizedPrediction:
    """Parse structured JSON from raw_reply and normalize the answer deterministically."""
    if not raw_reply or not raw_reply.strip():
        return NormalizedPrediction(
            raw_reply=raw_reply or "",
            parse_ok=False,
            parse_error="empty_reply",
        )

    payload = extract_json_object(raw_reply)
    if payload is None:
        # Even when JSON fails, track explicit refusal separately if the whole text is a refusal.
        refusal = is_refusal_text(raw_reply)
        return NormalizedPrediction(
            raw_reply=raw_reply,
            parse_ok=False,
            is_refusal=refusal,
            parse_error="invalid_json",
        )

    if "answer" not in payload:
        return NormalizedPrediction(
            raw_reply=raw_reply,
            parse_ok=False,
            parsed_json=payload,
            parse_error="missing_answer_key",
        )

    raw_answer = payload.get("answer")
    raw_unit = payload.get("unit")
    unit_str = str(raw_unit).strip() if raw_unit is not None and str(raw_unit).strip() else None
    confidence = payload.get("confidence")

    if raw_answer is None or (isinstance(raw_answer, str) and not raw_answer.strip()):
        return NormalizedPrediction(
            raw_reply=raw_reply,
            parse_ok=False,
            parsed_json=payload,
            raw_answer=raw_answer,
            normalized_unit=unit_str,
            reported_confidence=confidence,
            parse_error="empty_answer",
        )

    if is_refusal_text(raw_answer):
        return NormalizedPrediction(
            raw_reply=raw_reply,
            parse_ok=True,
            is_refusal=True,
            parsed_json=payload,
            raw_answer=raw_answer,
            normalized_unit=unit_str,
            reported_confidence=confidence,
        )

    if answer_type == AnswerType.NUMERIC:
        norm_val, norm_unit = normalize_numeric_answer(
            raw_answer=raw_answer,
            reported_unit=unit_str,
            expected_unit=expected_unit,
        )
        if norm_val is None:
            return NormalizedPrediction(
                raw_reply=raw_reply,
                parse_ok=False,
                parsed_json=payload,
                raw_answer=raw_answer,
                normalized_unit=unit_str,
                reported_confidence=confidence,
                parse_error="unparseable_numeric_answer",
            )
        return NormalizedPrediction(
            raw_reply=raw_reply,
            parse_ok=True,
            is_refusal=False,
            parsed_json=payload,
            raw_answer=raw_answer,
            normalized_answer=norm_val,
            normalized_unit=norm_unit,
            reported_confidence=confidence,
        )

    # Discrete answer
    norm_disc = normalize_discrete_answer(raw_answer, choices=choices)
    if norm_disc is None:
        return NormalizedPrediction(
            raw_reply=raw_reply,
            parse_ok=False,
            parsed_json=payload,
            raw_answer=raw_answer,
            normalized_unit=unit_str,
            reported_confidence=confidence,
            parse_error="unparseable_discrete_answer",
        )
    return NormalizedPrediction(
        raw_reply=raw_reply,
        parse_ok=True,
        is_refusal=False,
        parsed_json=payload,
        raw_answer=raw_answer,
        normalized_answer=norm_disc,
        normalized_unit=unit_str,
        reported_confidence=confidence,
    )
