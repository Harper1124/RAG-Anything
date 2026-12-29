"""Conservative role extraction for flat chart observations."""

import json
import re

PANELS = {
    "age": "age", "race and ethnicity": "race_ethnicity", "race": "race_ethnicity",
    "party": "party", "political party": "party", "education": "education",
    "gender": "gender", "sex": "gender", "residence": "residence", "income": "income",
}
PARTIES = {
    "dem/lean dem": "Democrats and Democratic leaners",
    "rep/lean rep": "Republicans and Republican leaners",
}
GROUP_PATTERNS = {
    "residence": r"(urban|suburban|rural)(?: residents?)?",
    "race_ethnicity": r"white|black|hispanic|asian\*?",
    "education": r"postgrad|college grad|some college|hs or less",
    "parent_group": r"fathers|mothers",
    "gender": r"men|women",
}
AGE = r"(?:ages?\s+)?(?P<range>\d+-\d+|\d+\+)"
AGGREGATES = {"total", "overall", "all"}
AGE_SUFFIX = re.compile(r"(.+?)\s+among\s+(" + AGE + r")", re.I)
ROLE_FIELDS = {"metric", "respondent_group", "evaluation_target", "answer_option"}
ROLE_BATCH_SIZE = 12
ROLE_SYSTEM = """Normalize chart roles using only the supplied data. Return strict
JSON with two keys, population (string or null) and roles (object).
Choose the exact chart_entities name for the population surveyed, preferring
source_note_population when supplied. Copy every key of the input points object
exactly into the output roles object. Each key identifies one point.
A point mapping is null if uncertain, otherwise an object with all four keys:
metric, respondent_group, evaluation_target, answer_option. Use null for absent roles.
Every non-null point label must be an exact contiguous quote from that point's
subject, metric, qualifiers or visual, excluding its printed value. Use the
measured topic for metric. Keep the group answering separate from whom or what
they evaluate and which option they select. A group after 'among' is usually
the respondent group. Total is not a subgroup. For a comparison row, keep the
compared parties as evaluation_target. If only an answer label names the
measurement, metric may be null. Do not return readings, dates, sources, new
points or corrections. Never infer a population from a subgroup alone.
"""


def role_batches(record):
    rows = record["observations"]
    for start in range(0, len(rows), ROLE_BATCH_SIZE):
        yield {f"p{i}": row for i, row in enumerate(rows[start:start + ROLE_BATCH_SIZE], start + 1)}


def role_request(record, context, batch):
    return json.dumps(dict(
        chart_entities=record["chart_context"]["entities"],
        source_note_population=record.get("source_note_population"),
        entity_evidence=record.get("entity_evidence"), chart_text=context,
        points={key: {name: row["slots"][name] for name in ("subject", "metric", "qualifiers", "visual")}
                for key, row in batch.items()},
    ), ensure_ascii=False, separators=(",", ":"))


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate role mapping key")
        result[key] = value
    return result


def apply_role_response(record, raw, batch=None):
    """Validate exact point-local evidence before exposing any normalized roles."""
    from .alignment import label_key

    points = {row["obs_id"]: row for row in record["observations"]} if batch is None else batch
    errors = []
    grounded_population = record.get("source_note_population")
    population, mappings = grounded_population, {}
    try:
        if not isinstance(raw, str):
            raise ValueError("missing text role response")
        raw = re.sub(r"^<think>.*?</think>", "", raw.strip(), flags=re.S).strip()
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.S | re.I)
        payload = json.loads(fence[1] if fence else raw, object_pairs_hook=_unique_object)
        if (not isinstance(payload, dict) or set(payload) != {"population", "roles"}
                or not isinstance(payload["roles"], dict) or payload["roles"].keys() - points.keys()):
            raise ValueError("invalid role mapping envelope or unknown obs_id")
        proposed = payload["population"]
        if proposed is not None and proposed not in record["chart_context"]["entities"]:
            errors.append({"reason": "population lacks chart-wide evidence"})
        elif not grounded_population:
            population = proposed
        mappings = payload["roles"]
    except ValueError as exc:
        errors.append({"reason": str(exc)})

    record.pop("model_study_population", None)
    if population:
        record["model_study_population"] = population
    unbound = {error["obs_id"] for error in record["errors"] if error["reason"] == "reading used as metric"}
    for key, row in points.items():
        obs_id = row["obs_id"]
        roles = mappings.get(key)
        slots = row["slots"]
        evidence = [label_key(slots[key]) for key in ("subject", "metric", "qualifiers", "visual")
                    if slots[key]]
        age_suffix = AGE_SUFFIX.fullmatch(label_key(slots["metric"]))
        group_hint = respondent(age_suffix[2] if age_suffix else slots["subject"], label_key)
        reason = None
        if obs_id in unbound:
            reason = "point needs visual recheck"
        elif roles is None:
            reason = "uncertain roles" if key in mappings else "missing role mapping"
        elif (not isinstance(roles, dict) or set(roles) != ROLE_FIELDS
              or any(value is not None and (
                  not isinstance(value, str) or not value.strip()
                  or not any(re.search(r"(?<!\w)" + re.escape(label_key(value)) + r"(?!\w|[+%])", text)
                             for text in evidence)
              ) for value in roles.values())):
            reason = "invalid role fields or unsupported point label"
        elif not (roles["metric"] or roles["answer_option"]):
            reason = "missing measured topic or answer option"
        elif roles["respondent_group"] and (not population or
                label_key(roles["respondent_group"]) in AGGREGATES | {label_key(population)}):
            reason = "respondent group lacks a grounded population or is an aggregate"
        elif group_hint and group_hint[0] == "age" and (
                not roles["respondent_group"] or respondent(roles["respondent_group"], label_key) != group_hint):
            reason = "mapping omits or changes the explicitly labelled age group"
        elif not (population or roles["evaluation_target"]):
            reason = "missing grounded population or evaluation target"
        row.pop("roles", None)
        row["role_status"] = "needs_review" if reason else "resolved"
        if reason:
            errors.append(dict(obs_id=obs_id, reason=reason))
        else:
            row["roles"] = roles
    return [dict(error, stage="roles") for error in errors]
UNBOUND_DIRECTIONS = re.compile(
    r"(?:(?:total |very |somewhat )?(?:un)?favorable\s*)+|"
    r"(?:(?:very )?strong)(?: conflicts?)?|rate|value|share|percentage|percent|count"
)


def respondent(label, normalize):
    key = normalize(label)
    if key in PARTIES:
        return ("party", PARTIES[key])
    if match := re.fullmatch(AGE, key):
        return ("age", match["range"])
    for dimension, pattern in GROUP_PATTERNS.items():
        if match := re.fullmatch(pattern, key):
            return (dimension, match[1] if dimension == "residence" else key)
    return None


def extract_simple_roles(subject, metric, qualifiers, context, normalize):
    """Read explicit labels and optional chart metadata. Report unresolved roles."""
    groups = []
    errors = []
    population = context.get("population")
    subject_key = normalize(subject)
    metric_key = normalize(metric)
    known_answers = {normalize(label): answer
                     for label, answer in context.get("answers", {}).items()}
    answer = known_answers.get(metric_key)
    if answer is None and " / " in metric_key:
        # The table reader joins the measured topic with its explicitly labelled column.
        answer = known_answers.get(metric_key.rsplit(" / ", 1)[1])
    group = respondent(subject, normalize)

    if subject_key in PANELS:
        panel = PANELS[subject_key]
        # Flat output sometimes attaches the line label to the start of its metric.
        prefix, separator, remainder = metric_key.partition(" preference for ")
        group = respondent(prefix, normalize)
        subject = population
        if group and group[0] == panel:
            groups.append(group)
            metric_key = "preference for " + remainder if separator else ""
        elif prefix in AGGREGATES and panel == "party":
            metric_key = "preference for " + remainder if separator else ""
        else:
            errors.append("panel_title_without_respondent_group")
    elif context.get("subject_role") == "answer":
        answer = known_answers.get(subject_key)
        subject = population
        if not answer:
            errors.append("unknown_answer_category")
    elif group:
        if population:
            groups.append(group)
            subject = population
    elif subject_key in AGGREGATES:
        subject = population
    elif context.get("subject_role") == "group" and population:
        groups.append(("subgroup", subject))
        subject = population

    if age := re.fullmatch(r"(.+?)\s+among\s+(" + AGE + ")", metric_key):
        groups.append(("age", age["range"]))
        metric_key = age[1]
        answer = known_answers.get(metric_key)

    if group := respondent(metric_key, normalize):
        groups.append(group)
        metric_key = ""
    elif metric_key in AGGREGATES:
        metric_key = ""
    elif UNBOUND_DIRECTIONS.fullmatch(metric_key):
        metric_key = ""

    if isinstance(qualifiers, str) and len(re.findall(r"(?:19|20)\d{2}|['’]\d{2}\b", qualifiers)) > 1:
        # Dates delimited by commas in the line-series output are individual time points.
        if re.search(r"\b(?:and|or)\b|,", qualifiers) and context.get("point_dates"):
            errors.append("multiple_periods_for_value")

    base_metric = context.get("metric")
    if not base_metric:
        base_metric = metric if metric_key == normalize(metric) else metric_key or None
    if not answer:
        answer = context.get("default_answer")
    if known_answers and not answer and "unknown_answer_category" not in errors:
        errors.append("unknown_answer_category")
    if not subject:
        errors.append("missing_respondent_population")
    if not base_metric:
        errors.append("missing_base_metric")
    if context.get("review_reason"):
        errors.append(context["review_reason"])
    return subject, base_metric, answer, list(dict.fromkeys(groups)), errors
