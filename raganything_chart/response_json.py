"""Narrow repairs for visual-model JSON. Never guess data or close a truncated array."""

import json
import re


_TOKEN = re.compile(
    r'"(?:[^"\\\r\n]|\\[^\r\n])*"|//[^\r\n]*|/\*.*?\*/|,(?=\s*[\]}])',
    re.S,
)
# Observed malformed periods end with a single quote instead of the JSON quote.
_PERIOD = re.compile(
    r'''(?m)^([ \t]*"time"[ \t]*:[ \t]*"[A-Za-z]{3,9}[ \t]+['’]\d{2})['’]([ \t]*,?[ \t]*\r?)$'''
)


def decode(text):
    """Prefer strict JSON. Repair only known syntax deviations outside strings."""
    text = text.strip().lstrip("\ufeff")
    try:
        return json.loads(text), []
    except json.JSONDecodeError:
        pass

    repairs = set()
    text, count = _PERIOD.subn(r'\1"\2', text)
    if count:
        repairs.add("period_quote")

    def replace(match):
        token = match.group()
        if token.startswith('"'):
            return token
        if token == ",":
            repairs.add("trailing_comma")
            return " "
        repairs.add("comment")
        return re.sub(r"[^\r\n]", " ", token)

    # Comments can separate a trailing comma from the closing bracket.
    text = _TOKEN.sub(replace, text)
    if "comment" in repairs:
        text = _TOKEN.sub(replace, text)
    return json.loads(text), sorted(repairs)
