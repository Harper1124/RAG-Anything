"""Derive source-backed entity and relation records from chart observations."""

import re
import unicodedata
from collections import defaultdict

from . import MODES, digest
from .simple_roles import AGE_SUFFIX, extract_simple_roles, respondent

KINDS = ("subject", "metric", "answer_category", "respondent_group", "evaluation_target")
GENERIC_SUBJECT = re.compile(
    r"(?:total\b.*|all|overall|others?|unknown|group\s*\d*|"
    r"(?:urban|suburban|rural)(?: residents?)?|"
    r"white|black|hispanic|asian\*?|men|women|mothers|fathers|working|"
    r"all parents|stay.at.home.*|(?:ages?\s*)?\d+\s*(?:-\s*\d+|\+)?|"
    r"rep/lean rep|dem/lean dem|liberal|conserv\.?|mod/lib|cons/mod|"
    r"postgrad|college grad|some college|hs or less)"
)
GENERIC_METRIC = re.compile(
    r"(?:total\b.*|overall|rate|value|share|percentage|percent|count|"
    r"education[_ ]level|poverty status|"
    r"(?:(?:somewhat |very )?(?:un)?favorable\s*)+|"
    r"strong|very strong|rep/lean rep|dem/lean dem)"
)
DASHES = str.maketrans("‐‑‒–—−’", "------'")


def label_key(label):
    return " ".join(unicodedata.normalize("NFKC", label).translate(DASHES).casefold().split())


def required_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value.strip()


def alias_index(entries):
    """Each explicit alias refers to a label in a chart, or to a corpus-wide label."""
    index = {}
    for row in entries:
        kind = row.get("kind")
        if kind not in KINDS:
            raise ValueError(f"alias kind must be one of {', '.join(KINDS)}")
        chart = row.get("chart_id")
        if chart is not None:
            chart = required_text(chart, "alias chart_id")
        label = label_key(required_text(row.get("label"), "alias label"))
        canonical = required_text(row.get("canonical"), "alias canonical")
        key = kind, chart, label
        if key in index and label_key(index[key]) != label_key(canonical):
            raise ValueError(f"conflicting aliases for {key}")
        if chart is None and (GENERIC_SUBJECT if kind == "subject" else GENERIC_METRIC).fullmatch(label):
            raise ValueError(f"ambiguous alias {label!r} requires chart_id")
        index[key] = canonical
    return index


def extract_entities(slots, mode):
    """Keep qualifiers and values on observations, including unstructured text."""
    if mode == "simple":
        subject = required_text(slots["subject"], "subject")
        metric = required_text(slots["metric"], "metric")
        return subject, metric, metric, None
    subject = required_text(slots["subject"]["name"], "subject.name")
    metric = slots["metric"]
    target = required_text(metric["target"], "metric.target")
    full_metric = " / ".join(filter(None, (target, metric.get("statistic"), metric.get("direction"))))
    geography = slots["qualifiers"].get("geography")
    return subject, full_metric, target, geography


def align_observations(observations, *, namespace, aliases=(), charts=None, contexts=None):
    """Return entity clusters, one measurement edge per observation, and review groups."""
    alias_map = alias_index(aliases)
    matched_aliases = set()
    entities = {}
    relations = {}
    unresolved = {}
    mode = None
    contexts = contexts or {}
    if charts is None:
        charts = {}

    for row in observations:
        row_mode = row["slot_mode"]
        if row_mode not in MODES or mode not in (None, row_mode):
            raise ValueError("use one slot mode per alignment run")
        mode = row_mode
        slots = row["slots"]
        source = slots["source"]
        chart_id = required_text(row["chart_id"], "chart_id")
        if source.get("chart_id") not in (None, chart_id):
            raise ValueError(f"inconsistent source chart_id: {chart_id}")
        obs_id = required_text(row["obs_id"], "obs_id")
        image = required_text(row["image"], "image")
        chart = charts.get(chart_id, {})
        if chart and chart["slot_mode"] != mode:
            raise ValueError(f"inconsistent chart slot mode: {chart_id}")
        if chart and chart["image"] != image:
            raise ValueError(f"inconsistent source image: {chart_id}")
        doc_id = source.get("doc_id")
        if doc_id is None:
            doc_id = chart.get("doc_id")
        chart_key = digest([namespace, doc_id, chart_id])
        subject, metric, target, geography = extract_entities(slots, mode)
        provenance = dict(
            chart_id=chart_id, chart_key=chart_key, doc_id=doc_id,
            page_idx=source.get("page_idx"), mark=source.get("mark"),
            visual=slots.get("visual"), image=image,
            resolved_image=chart.get("resolved_image"), image_sha256=chart.get("sha256"),
            chart_status=chart.get("status"), slot_mode=mode, obs_id=obs_id,
            assertion=required_text(row["assertion"], "assertion"),
        )
        relation_id = digest([chart_key, mode, obs_id])
        answer, groups, evaluation_target = None, [], None
        context = contexts.get(chart_id, {}) if mode == "simple" else {}
        reviewed = row.get("reviewed_roles")
        if mode == "simple":
            roles = row.get("roles")
            if reviewed is None and roles:
                population = chart.get("model_study_population")
                evaluation_target = roles["evaluation_target"]
                subject = population or evaluation_target
                metric = context.get("metric") or roles["metric"] or roles["answer_option"]
                answer = roles["answer_option"]
                if answer and context.get("answers"):
                    answers = {label_key(key): value for key, value in context["answers"].items()}
                    answer = answers.get(label_key(answer), answer)
                if group := roles["respondent_group"]:
                    groups = [respondent(group, label_key) or ("subgroup", group)]
                provenance["extraction_origin"] = "text_role_mapping"
                errors = [context["review_reason"]] if context.get("review_reason") else []
            elif reviewed is None and row.get("role_status") == "needs_review":
                errors = ["text_roles_need_review"]
            elif reviewed is None:
                subject, metric, answer, groups, errors = extract_simple_roles(
                    subject, metric, slots["qualifiers"], context, label_key,
                )
                if "assertion_status" in row:
                    provenance["assertion_status"] = row["assertion_status"]
                    comparison = (slots["qualifiers"] or "").partition("Comparison row: ")[2]
                    if comparison:
                        evaluation_target = comparison
                    elif AGE_SUFFIX.fullmatch(slots["metric"]) and context.get("population"):
                        evaluation_target = slots["subject"]
                        subject = context["population"]
            else:
                subject, metric, answer, groups = reviewed
                provenance["extraction_origin"] = "reviewed_image_transcription"
                errors = []
            if errors:
                item = dict(
                    relation_id=relation_id, reasons=errors, slots=slots, source=provenance,
                    proposed_roles=dict(
                        subject=subject, base_metric=metric, answer_category=answer,
                        respondent_groups=[dict(dimension=dim, label=label) for dim, label in groups],
                    ),
                )
                if relation_id in relations or unresolved.get(relation_id, item) != item:
                    raise ValueError(f"conflicting observations for {chart_id}, {obs_id}")
                unresolved[relation_id] = item
                continue
            target = metric
        flags = []
        if chart.get("status") == "partial" and reviewed is None:
            flags.append("partial_chart")
        if context.get("visual_review") and reviewed is None:
            flags.append("visual_review_required")
        if GENERIC_METRIC.fullmatch(label_key(target)):
            flags.append("underspecified_metric")
        value = slots["value"]
        if (isinstance(value, dict) and not value.get("unit")) or (
            isinstance(value, str) and re.fullmatch(r"[+-]?[\d.,]+(?:[eE][+-]?\d+)?", value)
        ):
            flags.append("unspecified_unit")

        endpoints = []
        specs = [("subject", subject, None), ("metric", metric, None)]
        if answer:
            specs.append(("answer_category", answer, None))
        if evaluation_target and evaluation_target != subject:
            specs.append(("evaluation_target", evaluation_target, None))
        specs.extend(("respondent_group", label, dimension) for dimension, label in groups)
        group_refs = []
        answer_id = None
        evaluation_target_id = None
        for kind, label, dimension in specs:
            normalized = label_key(label)
            rule = kind, chart_id, normalized
            if rule not in alias_map:
                rule = kind, None, normalized
            if rule in alias_map:
                matched_aliases.add(rule)
                canonical = alias_map[rule]
                method, scope = "reviewed_alias", None
            else:
                canonical = normalized
                ambiguous = (
                    (kind == "subject" and GENERIC_SUBJECT.fullmatch(normalized))
                    or (kind == "metric" and GENERIC_METRIC.fullmatch(label_key(target)))
                )
                if ambiguous:
                    method, scope = "chart_local", chart_key
                else:
                    method = "exact_normalized"
                    scope = label_key(geography) if kind == "subject" and geography else None
            if kind == "answer_category":
                scope = endpoints[1]
            elif kind == "respondent_group":
                group_scope = (context.get("group_scope") or chart.get("model_study_population") or context.get("population")
                               or (subject if reviewed is not None else None))
                scope = [dimension, label_key(group_scope) if group_scope else (
                    None if method == "reviewed_alias" else chart_key
                )]
                if not group_scope and method != "reviewed_alias":
                    method = "chart_local"
            if chart.get("assertion_mode") == "layered":
                # A point label (e.g. Total) cannot join charts in the layered index.
                method, scope = "chart_local", [chart_key, scope]
            entity_id = digest([namespace, kind, label_key(canonical), scope])
            entity = entities.setdefault(entity_id, dict(
                entity_id=entity_id, kind=kind, canonical_label=canonical,
                scope=scope, mentions=set(), methods=set(), charts={},
            ))
            entity["canonical_label"] = min(entity["canonical_label"], canonical)
            entity["mentions"].add(label)
            entity["methods"].add(method)
            entity["charts"][chart_key] = dict(chart_id=chart_id, doc_id=doc_id, image=image)
            endpoints.append(entity_id)
            if kind == "answer_category":
                answer_id = entity_id
            elif kind == "respondent_group":
                group_refs.append(dict(entity_id=entity_id, dimension=dimension, label=label))
            elif kind == "evaluation_target":
                evaluation_target_id = entity_id

        relation = dict(
            relation_id=relation_id, predicate="measured_as",
            subject_id=endpoints[0], metric_id=endpoints[1],
            subject_label=subject, metric_label=metric, qualifiers=slots["qualifiers"],
            metric_slots=slots["metric"], value=value, review_flags=flags, source=provenance,
        )
        if mode == "simple":
            relation.update(answer_category=answer, answer_category_id=answer_id,
                            respondent_groups=group_refs, subject_slot=slots["subject"],
                            context_applied=bool(context))
            if evaluation_target_id:
                relation["evaluation_target_id"] = evaluation_target_id
        if relation_id in unresolved or relations.get(relation_id, relation) != relation:
            raise ValueError(f"conflicting observations for {chart_id}, {obs_id}")
        relations[relation_id] = relation

    candidates = defaultdict(list)
    entity_rows = []
    for entity in sorted(entities.values(), key=lambda item: item["entity_id"]):
        entity["mentions"] = sorted(entity["mentions"])
        entity["methods"] = sorted(entity["methods"])
        entity["charts"] = [chart for _, chart in sorted(entity["charts"].items())]
        if entity["methods"] == ["chart_local"]:
            candidates[entity["kind"], entity["canonical_label"]].append(entity)
        entity_rows.append(entity)
    candidate_rows = [
        dict(kind=kind, label=label, entity_ids=[e["entity_id"] for e in group],
             charts=[chart for e in group for chart in e["charts"]],
             reason="ambiguous_label_needs_review")
        for (kind, label), group in sorted(candidates.items()) if len(group) > 1
    ]
    return dict(
        slot_mode=mode, entities=entity_rows, relations=[relations[k] for k in sorted(relations)],
        unresolved=[unresolved[k] for k in sorted(unresolved)],
        candidates=candidate_rows,
        unused_aliases=[dict(kind=k, chart_id=c, label=l) for k, c, l in alias_map if
                        (k, c, l) not in matched_aliases],
    )
