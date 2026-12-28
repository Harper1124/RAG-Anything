"""Represent chart and observation provenance as graph nodes and edges."""

from . import digest
from .alignment import label_key

ENTITY_TYPES = {
    "subject": "Subject",
    "metric": "Metric",
    "answer_category": "AnswerCategory",
    "respondent_group": "Population",
    "evaluation_target": "ComparisonTarget",
}


def build_simple_graph(result, *, namespace, charts, contexts):
    """Keep unresolved observations traceable without attaching measurement edges."""
    nodes = {
        e["entity_id"]: dict(e, entity_type=ENTITY_TYPES[e["kind"]])
        for e in result["entities"]
    }
    edges = {}
    subject_types = {}

    def connect(source_id, predicate, target_id):
        edge_id = digest([source_id, predicate, target_id])
        edges[edge_id] = dict(
            edge_id=edge_id, source_id=source_id, predicate=predicate, target_id=target_id,
        )

    def add_chart(source):
        chart_id = source["chart_id"]
        chart_key = source["chart_key"]
        chart_ref = {k: source.get(k) for k in (
            "chart_id", "doc_id", "image", "resolved_image", "image_sha256", "chart_status",
        )}
        chart = nodes.setdefault(chart_key, dict(
            entity_id=chart_key, kind="chart", entity_type="Chart", canonical_label=chart_id,
            source=chart_ref, charts=[chart_ref],
        ))
        page = source.get("page_idx")
        if page is not None:
            pages = chart.setdefault("page_indices", [])
            if page not in pages:
                pages.append(page)
        context = contexts.get(chart_id, {})
        record = charts.get(chart_id, {})
        population = (context.get("study_population") or record.get("study_population")
                      or context.get("population"))
        if population:
            population_id = digest([namespace, "subject", label_key(population), None])
            node = nodes.setdefault(population_id, dict(
                entity_id=population_id, kind="subject", entity_type="Population",
                canonical_label=population, scope=None, charts=[],
            ))
            if not any(ref["chart_id"] == chart_id and ref["doc_id"] == source.get("doc_id")
                       for ref in node["charts"]):
                node["charts"].append(chart_ref)
            subject_types.setdefault(population_id, set()).add("Population")
            connect(chart_key, "survey_population", population_id)
        for name in record.get("chart_context", {}).get("entities", []):
            key = label_key(name)
            if not key or (population and key == label_key(population)):
                continue
            # Names alone are candidate mentions. Keep their identity document-scoped.
            scope = source.get("doc_id") or chart_key
            entity_id = digest([namespace, "chart_entity", key, scope])
            node = nodes.setdefault(entity_id, dict(
                entity_id=entity_id, kind="chart_entity", entity_type="Entity",
                canonical_label=name, scope=scope, charts=[],
            ))
            if chart_ref not in node["charts"]:
                node["charts"].append(chart_ref)
            connect(chart_key, "mentions_chart_entity", entity_id)
        if topic := context.get("topic"):
            topic_key = label_key(topic)
            topic_id = digest([namespace, "topic", topic_key])
            node = nodes.setdefault(topic_id, dict(
                entity_id=topic_id, kind="topic", entity_type="Topic",
                canonical_label=topic, charts=[],
            ))
            if chart_ref not in node["charts"]:
                node["charts"].append(chart_ref)
            connect(chart_key, "about_topic", topic_id)

    observed_charts = set()
    for relation in result["relations"] + result["unresolved"]:
        source = relation["source"]
        chart_id = source["chart_id"]
        observed_charts.add(chart_id)
        add_chart(source)
        observation_id = digest(["observation", relation["relation_id"]])
        relation.update(chart_entity_id=source["chart_key"], observation_entity_id=observation_id)
        held = "reasons" in relation
        observation = dict(
            entity_id=observation_id, kind="observation", entity_type="Observation",
            canonical_label=source["assertion"],
            charts=[nodes[source["chart_key"]]["source"]], source=source,
            status="unresolved" if held else "roles_extracted",
            relation_id=relation["relation_id"],
        )
        if held:
            observation.update(reasons=relation["reasons"], slots=relation["slots"])
        else:
            observation.update(value=relation["value"], qualifiers=relation["qualifiers"],
                               review_flags=relation["review_flags"])
        nodes[observation_id] = observation
        connect(source["chart_key"], "has_observation", observation_id)
        if held:
            continue

        subject_id = relation["subject_id"]
        context = contexts.get(chart_id, {})
        subject_type = context.get("subject_type")
        if context.get("population"):
            if label_key(context["population"]) == label_key(relation["subject_label"]):
                subject_type = "Population"
        if subject_type:
            subject_types.setdefault(subject_id, set()).add(subject_type)
        connect(observation_id, "about_subject", subject_id)
        connect(observation_id, "measures", relation["metric_id"])
        if answer_id := relation.get("answer_category_id"):
            connect(observation_id, "has_answer_category", answer_id)
        if target_id := relation.get("evaluation_target_id"):
            connect(observation_id, "evaluates", target_id)
        for group in relation.get("respondent_groups", []):
            connect(observation_id, "applies_to_group", group["entity_id"])

    for subject_id, types in subject_types.items():
        if len(types) == 1:
            nodes[subject_id]["entity_type"] = next(iter(types))
        else:
            nodes[subject_id]["subject_type_candidates"] = sorted(types)

    for chart_id, chart in charts.items():
        if chart_id in observed_charts or chart.get("slot_mode") != "simple":
            continue
        add_chart(dict(
            chart_id=chart_id, doc_id=chart.get("doc_id"),
            chart_key=digest([namespace, chart.get("doc_id"), chart_id]),
            image=chart["image"], resolved_image=chart.get("resolved_image"),
            image_sha256=chart.get("sha256"), chart_status=chart.get("status"),
        ))
    return [nodes[k] for k in sorted(nodes)], [edges[k] for k in sorted(edges)]
