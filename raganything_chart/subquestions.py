"""Resolve time and entity constraints independently for each part of a question."""

import re

from .retrieval import parse_query, retrieve

YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
BOUNDARY = re.compile(
    r"[?？;；]+|,?\s+(?=(?:and\s+(?:what|how|which|does|did|were|was)|"
    r"compared\s+(?:to|with)\s+))|(?=相比之下|另外，)", re.I,
)
SAME_TIME = re.compile(r"\b(?:that|the same) (?:year|period|time|survey|month)\b|同年|同期|同一时期", re.I)
SAME_ANSWER = re.compile(r"\b(?:this|that|the same) (?:\w+ )?preference\b|这一偏好|同一偏好", re.I)
OVERALL = re.compile(r"\b(?:overall|nationwide|as a whole)\b|总体|全国", re.I)
SAME_GROUP = re.compile(r"\b(?:the same|this|that) group\b|同一人群|该群体", re.I)
NEGATED_WORK = re.compile(r"\b(?:not\s+working|non[- ]working)\b", re.I)

ROLE_ALIASES = {
    "suburban": ["suburbanites"],
    "u.s. adults": ["Americans", "Americans nationwide", "survey population overall"],
    "larger, farther-apart houses with distant amenities": [
        "larger and farther apart", "large spread-out houses", "larger more spread-out homes",
    ],
    "smaller, closer-together houses with walkable amenities": [
        "small densely packed houses", "small homes closer together",
    ],
    "educational attainment of fathers": ["education level of fathers", "college education"],
    "hs or less": ["high school degree or less", "high school diploma or less"],
    "share of parents not employed for pay": ["not employed for work", "not receiving pay", "employed without pay"],
    "taking care of home/family": ["taking care of the family", "caring for a family"],
    "unable to find work": ["could not find a job", "couldn't find work"],
    "ill or disabled": ["physically unable to work"],
    "retired": ["retirement"],
}


def split_question(question):
    return [part.strip(" ,") for part in BOUNDARY.split(question) if part.strip(" ,")]


def observation_years(qualifiers):
    text = qualifiers or ""
    years = set(YEAR.findall(text))
    for start, end in re.findall(r"((?:19|20)\d{2})\s*[-–—]\s*((?:19|20)\d{2})(?!\d)", text):
        if 0 <= int(end) - int(start) <= 100:
            years.update(str(y) for y in range(int(start), int(end) + 1))
    return years


def clause_matches(index, question, aliases=None):
    aliases = {key: list(values) for key, values in (aliases or {}).items()}
    for key, values in ROLE_ALIASES.items():
        aliases.setdefault(key, []).extend(values)
    clauses = []
    matches = {}
    previous_years = []
    previous_preference = {}
    previous_groups = []
    for number, text in enumerate(split_question(question), 1):
        slots = parse_query(text, index["nodes"], aliases)
        if not slots["time"] and SAME_TIME.search(text):
            slots["time"] = previous_years.copy()
        if slots["time"]:
            previous_years = slots["time"]
        if SAME_ANSWER.search(text):
            for key, value in previous_preference.items():
                slots.setdefault(key, value)
        groups = slots.get("respondent_group", [])
        if NEGATED_WORK.search(text):
            groups = [group for group in groups if group["label"].casefold() != "working"]
        if not groups and SAME_GROUP.search(text):
            groups = previous_groups
        if groups:
            previous_groups = groups
        slots["respondent_group"] = groups
        answer_metrics = {
            index["nodes"][answer["entity_id"]].get("scope")
            for answer in slots.get("answer_category", [])
        }
        if len(answer_metrics) == 1:
            metric = answer_metrics.pop()
            if metric in index["nodes"] and index["nodes"][metric]["kind"] == "metric":
                slots["metric"] = [dict(entity_id=metric, label=index["nodes"][metric]["canonical_label"],
                                        inferred_from="answer_category")]
        if slots.get("answer_category") and slots.get("metric"):
            previous_preference = {key: slots[key] for key in ("metric", "answer_category")}
        clauses.append(dict(id=number, text=text, slots=slots))
        hits = retrieve(index, YEAR.sub(" ", text), aliases=aliases,
                        top_k=len(index["nodes"]), evidence_k=len(index["records"]))
        for chart in hits["seeds"]:
            for evidence in chart["evidence"]:
                obs = evidence["observation_entity_id"]
                score = support_score(index["records"][obs], evidence["lexical_score"], slots,
                                      overall=bool(OVERALL.search(text)))
                if score:
                    matches.setdefault(obs, {})[number] = round(score, 6)
    return clauses, matches


def support_score(record, lexical, slots, *, overall):
    row = record["row"]
    years = observation_years(row["qualifiers"])
    requested_years = set(slots["time"])
    if years and requested_years and not years & requested_years:
        return 0
    roles = set(record["ids"])
    score = lexical
    for kind, field in (("metric", "metric_id"), ("answer_category", "answer_category_id")):
        requested = {value["entity_id"] for value in slots.get(kind, [])}
        if requested and row.get(field) not in requested:
            return 0
        score += 2 * bool(requested & roles)
    requested_groups = {}
    for group in slots.get("respondent_group", []):
        requested_groups.setdefault(group["label"].casefold(), set()).add(group["entity_id"])
    group_ids = {g["entity_id"] for g in row["respondent_groups"]}
    matched_groups = sum(bool(ids & group_ids) for ids in requested_groups.values())
    score += 2 * matched_groups - (len(requested_groups) - matched_groups)
    score += 2 * any(hit["entity_id"] in roles for hit in slots.get("subject", []))
    score += 0.5 * any(hit["entity_id"] in roles for hit in slots.get("topic", []))
    if score <= 0:
        return 0
    if overall:
        requested_ids = {key for ids in requested_groups.values() for key in ids}
        score += 1.5 if not group_ids - requested_ids else -1.5
    if requested_years:
        score += 2 if years & requested_years else -0.5
    return max(0, score)
