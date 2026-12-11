"""Offline rules for the fixed Chart-MRAG 49-question baseline.

Ported from chart@2561456. Keep these rules and reference targets in sync
when comparing results against a different chart experiment revision.
"""

import json
import re
import unicodedata
from collections import Counter
from decimal import Decimal


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as fp:
        for line_no, line in enumerate(fp, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc


def by_id(path):
    rows = list(read_jsonl(path))
    result = {r["id"]: r for r in rows}
    if not result or len(result) != len(rows) or None in result:
        raise ValueError(f"expected nonempty unique IDs in {path}")
    return result


BOUNDARY = re.compile(
    r"[?？;；]+|,?\s+(?=(?:and\s+(?:what|how|which|does|did|were|was)|"
    r"compared\s+(?:to|with)\s+))|(?=相比之下|另外，)", re.I,
)


def split_question(question):
    return [part.strip(" ,") for part in BOUNDARY.split(question) if part.strip(" ,")]


SINGLE = {
    "00185": "45", "00178": "37", "00097": "9", "00084": "53", "00040": "32",
    "00017": "4", "00063": "44", "00010": "29", "00069": "60", "00015": "24",
    "00043": "69", "00100": "39",
}


INTRA = {
    "00050": ("69", "77,63"), "00028": ("56", "77"), "00007": ("54", "53"),
    "00014": ("50", "61"), "00004": ("10", "40"), "00043": ("29", "56,94"),
    "00034": ("39", "51"), "00009": ("24", "23"), "00002": ("29", "28,26"),
    "00022": (None, "4,23"), "00005": ("36", "57"), "00001": ("32", r"lot of political conflict|widespread political conflict"),
    "00003": ("23", "28,26"), "00025": ("60", "51"), "00017": ("24", "52"),
}


INTER = {
    "00010": ("13", r"\bdozens\b"), "00006": ("46", "42"), "00019": ("3", r"leveled off|plateaued|stabili[sz]ed"),
    "00002": ("9", "21"), "00020": ("54", "65"),
    "00004": ("29", "42"), "00027": ("56", r"little difference|differ little|no direct link|no clear link|similar views"),
}


def text_plan(row, scope):
    parts = row["subquestions"]
    if scope == "charts_only":
        key = row["id"].rsplit("_", 1)[1]
        if len(parts) != 1 or key not in SINGLE:
            raise ValueError(f"unannotated single chart question: {row['id']}")
        return [(parts[0]["id"], parts[0]["text"], "chart", SINGLE[key])]
    key = row["id"].rsplit("_", 1)[1]
    spec = INTER if row["id"].startswith("inter_document") else INTRA
    chart, text = spec[key]
    plan = [] if chart is None else [(parts[0]["id"], parts[0]["text"], "chart", chart)]
    remaining = parts[len(plan):]
    if not remaining:
        raise ValueError(f"missing text subquestion: {row['id']}")
    plan.append((remaining[0]["id"], " ".join(p["text"] for p in remaining), "text", text))
    return plan


_TOKEN = re.compile(
    r'"(?:[^"\\\r\n]|\\[^\r\n])*"|//[^\r\n]*|/\*.*?\*/|,(?=\s*[\]}])',
    re.S,
)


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


def json_value(raw):
    raw = re.sub(r"^\s*<think>.*?</think>", "", raw, flags=re.S).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.S | re.I)
    if fenced:
        raw = fenced[1]
    try:
        result, _ = decode(raw)
    except json.JSONDecodeError:
        # Permit a short preamble before one complete JSON object.
        start = raw.find("{")
        if start <= 0:
            raise
        result, end = json.JSONDecoder().raw_decode(raw, start)
        if raw[end:].strip():
            raise ValueError("unexpected text after JSON")
    return result


def json_object(raw):
    result = json_value(raw)
    if not isinstance(result, dict):
        raise ValueError("expected an answer object")
    return result


PLACEHOLDERS = {
    "partial", "partially supported", "partially answered", "supported", "insufficient",
    "insufficient evidence", "unknown", "none", "null", "n/a", "na", "no answer",
    "unable to answer", "cannot determine", "not enough information", "not available",
    "部分", "部分回答", "无法回答", "无法确定", "不清楚", "未知", "证据不足", "资料不足", "无",
}


SUBSTANTIVE = {"supported", "partial"}


def has_content(answer):
    if not isinstance(answer, str):
        return False
    normalized = unicodedata.normalize("NFKC", answer).casefold()
    normalized = " ".join(normalized.strip(" \t\r\n.!?。！？`*_-\"'").split())
    return bool(normalized) and normalized not in PLACEHOLDERS


def is_substantive(part):
    return part["status"] in SUBSTANTIVE and has_content(part.get("answer"))


def numbers(text):
    # Accept bare percentages in this percentage-only benchmark. Reject extra units.
    text = str(text).strip().replace("％", "%")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?\s*%?(?:\s*,\s*[+-]?\d+(?:\.\d+)?\s*%?)*", text):
        return ()
    return tuple(Decimal(x.strip().rstrip("%")) for x in text.split(","))


def old_top(row, part):
    scores = [(r["subquestion_scores"].get(str(part["id"]), 0), r["source"]["obs_id"])
              for c in row["ranked"] for r in c["evidence"]
              if r["source"]["obs_id"] in part["provided_observation_ids"]]
    return max(scores, key=lambda pair: pair[0])[1] if scores else None


def evaluate(row, prediction, gold, charts, baseline):
    if not (row["question"] == prediction["question"] == gold["question"]):
        raise ValueError("question mismatch")
    allowed = {c["chart_id"] for c in row["ranked"]}
    results = []
    for sub, p, target in zip(row["subquestions"], prediction["parts"], gold["parts"], strict=True):
        if not (p["id"] == target["id"] == sub["id"] and
                sub["text"] == p["question"] == target["question"]):
            raise ValueError("part mismatch")
        attempted = is_substantive(p)
        refs = p["citations"]
        for ref in refs:
            chart = ref["chart_id"]
            oid = ref.get("obs_id")
            if chart not in allowed or chart not in p["provided_charts"] or (
                oid is not None and (oid not in charts[chart] or oid not in p["provided_observation_ids"])
            ):
                raise ValueError(f"invalid citation: {ref}")
        expected = target["expected"]
        actual = numbers(p["answer"])
        comparison = expected == "equal"
        correct = attempted and (str(p["answer"]).lower().strip() in {"equal", "no change", "unchanged"}
                                 if comparison else actual == numbers(expected))
        if comparison:
            # The comparison must cite both operands, even when values are identical.
            operands = [gold["parts"][0], gold["parts"][-1]]
            matches = [{i for i, t in enumerate(operands) if matches_ref(ref, t)} for ref in refs]
            support = correct and all(matches) and set().union(*matches) == {0, 1}
        else:
            values = []
            support = attempted and bool(refs) and bool(actual)
            for ref in refs:
                if not matches_ref(ref, target):
                    support = False
                    break
                if "obs_id" in ref:
                    values.extend(numbers(charts[ref["chart_id"]][ref["obs_id"]]["reading"]))
                else:
                    values.extend(numbers(expected))
            support = support and Counter(actual) == Counter(values)
        single = len(numbers(expected)) == 1
        top = old_top(row, p) if baseline and "candidates" not in p else next(
            (group[0]["obs_id"] for group in p["candidates"] if group), None)
        if top and not any(top in charts[c] for c in allowed):
            raise ValueError("candidate outside frozen charts")
        covered = attempted and (correct if comparison else len(actual) == len(numbers(expected)))
        results.append(dict(id=p["id"], answer=p["answer"], expected=expected, attempted=attempted,
                            covered=covered,
                            correct=correct, supported=support, top=top, citations=refs,
                            localized=top in target["observations"] if single else None))
    return dict(id=row["id"], correct=all(x["correct"] for x in results),
                parts=results, note=gold["note"])


def matches_ref(ref, target):
    if "obs_id" in ref:
        return ref["obs_id"] in target["observations"]
    return ref["chart_id"] in target["images"]


def normalized(s):
    return " ".join(s.split())


def parse_text(raw, paragraphs):
    obj = json_object(raw)
    value, refs = obj.get("answer"), obj.get("citations")
    if value is None and refs == []:
        return None
    if not isinstance(refs, list) or not refs:
        raise ValueError("invalid text answer or missing citations")
    for ref in refs:
        if not isinstance(ref, dict):
            raise ValueError("invalid text citation")
        pid, quote = ref.get("paragraph_id", ref.get("id")), ref.get("quote")
        if isinstance(pid, str) and pid not in paragraphs and re.fullmatch(r"\d+_\d+_\d+", pid):
            pid = "paragraph_" + pid
        if (not isinstance(pid, str) or pid not in paragraphs or not isinstance(quote, str)
                or not quote.strip() or normalized(quote) not in normalized(paragraphs[pid])):
            raise ValueError("quote is not present in the cited retrieved paragraph")
        ref["paragraph_id"] = pid
    fields = None
    if isinstance(value, dict) and value:
        fields = value
        entries = list(fields.items())
        if any(not k.strip() or type(v) not in (str, int, float) or len(numbers(v)) != 1
               for k, v in entries):
            raise ValueError("expected named numeric readings in answer object")
        quotes = " ".join(ref["quote"].casefold() for ref in refs)
        readings = []
        for i, (key, reading) in enumerate(entries):
            if key.casefold() not in quotes:
                raise ValueError("answer group absent from cited excerpt")
            # A single published figure may cover two explicitly joined groups.
            if i and numbers(reading) == numbers(entries[i-1][1]) and (
                    f"{entries[i-1][0]} and {key}".casefold() in quotes):
                continue
            readings.append(str(reading))
        value = ", ".join(readings)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid text answer")
    if numbers(value):
        quoted = {numbers(x)[0] for ref in refs for x in re.findall(r"\d+(?:\.\d+)?\s*%", ref["quote"])}
        if not set(numbers(value)) <= quoted:
            raise ValueError("answer percentage is absent from the cited excerpt")
    return dict(answer=value, status="supported", citations=refs, answer_fields=fields)


def grade_part(row, part, expected, modality, gold, charts):
    value = part.get("answer")
    attempted = is_substantive(part)
    numeric = numbers(expected)
    actual = numbers(value)
    if numeric:
        # The religious-group comparison names no display order.
        unordered = row["id"] == "intra_document_text_chart_00043" and modality == "text"
        correct = attempted and (Counter(actual) == Counter(numeric) if unordered else actual == numeric)
    else:
        correct = attempted and bool(re.search(expected, value, re.I))
    allowed = {c["chart_id"] for c in row["ranked"]}
    refs = part["citations"]
    if modality == "text":
        supported = correct and bool(refs) and any(
            ref["paragraph_id"] in gold["text_evidence_ids"] for ref in refs)
    else:
        supported = correct and bool(refs) and all(
            ref["chart_id"] in allowed and ref["chart_id"] in gold["gold_chart_files"]
            and ("obs_id" not in ref or (
                ref["obs_id"] in part["provided_observation_ids"]
                and ref["obs_id"] in charts[ref["chart_id"]]
                and numbers(charts[ref["chart_id"]][ref["obs_id"]]["reading"]) == actual
            )) for ref in refs)
    return dict(id=part["id"], question=part["question"], expected=expected, answer=value,
                modality=modality, attempted=attempted, correct=correct, supported=supported, citations=refs,
                errors=part.get("validation_errors", []), answer_fields=part.get("answer_fields"))


def groups(rows):
    for scope in ("charts_only", "charts_and_text", "all"):
        yield scope, [r for r in rows if scope == "all" or r["scope"] == scope]


def metric(hits, total):
    return dict(hits=hits, total=total, rate=hits / total if total else None)
