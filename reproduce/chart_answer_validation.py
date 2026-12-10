"""Shared deterministic checks for generated answers and citation scoring."""

import re
import unicodedata
from decimal import Decimal

PLACEHOLDERS = {
    "partial", "partially supported", "partially answered", "supported", "insufficient",
    "insufficient evidence", "unknown", "none", "null", "n/a", "na", "no answer",
    "unable to answer", "cannot determine", "not enough information", "not available",
    "部分", "部分回答", "无法回答", "无法确定", "不清楚", "未知", "证据不足", "资料不足", "无",
}
SUBSTANTIVE = {"supported", "partial"}
NUMBER = r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
RATIO = re.compile(rf"(?<![\d.,])({NUMBER})\s*(percentage points?|percent\b|%)", re.I)
BARE = re.compile(rf"\s*({NUMBER})\s*\.?\s*")


def has_content(answer):
    if not isinstance(answer, str):
        return False
    normalized = unicodedata.normalize("NFKC", answer).casefold()
    normalized = " ".join(normalized.strip(" \t\r\n.!?。！？`*_-\"'").split())
    return bool(normalized) and normalized not in PLACEHOLDERS


def is_substantive(part):
    return part["status"] in SUBSTANTIVE and has_content(part.get("answer"))


def numeric_claims(text):
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    claims = []
    for value, unit in RATIO.findall(text):
        unit = "pp" if unit.casefold().startswith("percentage point") else "%"
        claims.append((Decimal(value.replace(",", "")), unit))
    return claims


def numeric_consistency(answer, cited_values):
    """Check literal percentages, points and standalone numbers when citing assertions."""
    if not cited_values or not has_content(answer):
        return True
    allowed = {claim for value in cited_values for claim in numeric_claims(str(value))}
    claims = numeric_claims(answer)
    if claims:
        return set(claims) <= allowed
    if match := BARE.fullmatch(unicodedata.normalize("NFKC", answer).replace("−", "-")):
        numbers = {number for number, _ in allowed}
        for value in cited_values:
            if literal := BARE.fullmatch(str(value)):
                numbers.add(Decimal(literal[1].replace(",", "")))
        return Decimal(match[1].replace(",", "")) in numbers
    return True


def evidence_value(item):
    value = item.get("value")
    if isinstance(value, dict):
        return f"{value.get('number', '')} {value.get('unit') or ''}"
    return value
