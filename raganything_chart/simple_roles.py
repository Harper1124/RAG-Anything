"""Conservative role extraction for flat chart observations."""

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
