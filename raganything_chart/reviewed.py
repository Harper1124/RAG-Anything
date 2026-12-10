"""Import explicitly reviewed chart observations bound to source image bytes."""

from . import assertion, normalize_simple, observation_id
from .alignment import required_text


def reviewed_rows(entries, charts):
    for chart_id, entry in entries.items():
        chart = charts.get(chart_id)
        if (not chart or chart["slot_mode"] != "simple" or not entry.get("image_sha256")
                or chart.get("sha256") != entry["image_sha256"]):
            raise ValueError(f"reviewed chart does not match source SHA-256: {chart_id}")
        seen = set()
        for point in entry["points"]:
            subject = required_text(point["subject"], "subject")
            metric = required_text(point["metric"], "metric")
            answer = point.get("answer_category")
            if answer is not None:
                answer = required_text(answer, "answer_category")
            groups = [tuple(required_text(v, "group field") for v in group)
                      for group in point.get("groups", [])]
            for dimension, label in groups:
                if not dimension or not label:
                    raise ValueError("invalid reviewed group")
            slots = normalize_simple(dict(
                subject=point.get("subject_label", subject),
                metric=" / ".join(filter(None, (metric, answer))),
                visual=required_text(point["mark"], "mark"), qualifiers=point.get("qualifiers"),
                value=point["value"],
            ), dict(chart_id=chart_id, doc_id=chart.get("doc_id"), page_idx=None))
            obs_id = observation_id(chart_id, slots)
            if obs_id in seen:
                raise ValueError(f"duplicate reviewed observation: {chart_id} {obs_id}")
            seen.add(obs_id)
            yield dict(
                chart_id=chart_id, image=chart["image"], slot_mode="simple",
                slots=slots, obs_id=obs_id, assertion=assertion(slots),
                reviewed_roles=(subject, metric, answer, groups),
            )
