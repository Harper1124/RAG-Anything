# MMLongBench-Doc evaluation (LeanRAG-compatible)

`multimodal.score_mmlongbench_doc` is the canonical scorer for comparing
RAG-Anything with the current LeanRAG baseline. It performs optional answer
extraction with the original MMLongBench-Doc prompt and rule-based scoring; it
does not use an LLM judge, an extraction guard, `best(raw, extracted)`, or a raw
fallback after an extraction error.

The prediction JSONL must contain `doc_id`, `question_id`, and `prediction`.
`question` is recommended because it enables the `doc_id + question` fallback.
Precomputed extraction fields are accepted as `extracted_answer`,
`extracted_answer_format`, `answer_extraction_raw`, and
`answer_extraction_error` and are reused without another model call.

Install the evaluator-only dependencies without changing RAG-Anything's runtime
dependency set:

```bash
python -m pip install -r reproduce/requirements_mmlongbench_eval.txt
```

Run the main evaluation with:

```bash
python -m multimodal.score_mmlongbench_doc \
  --dataset_dir /path/to/datasets/mmlongbench_doc \
  --predictions_file /path/to/raganything_predictions.jsonl \
  --output_file /path/to/raganything_scores.json \
  --config reproduce/mmlongbench_config.example.yaml \
  --extract_answers
```

CLI model options override values under `evaluation_model` in the YAML file.
Use the same model, API endpoint, `temperature: 0.0`, and `max_tokens` as the
LeanRAG run. The main comparison metric is `overall.answer_score`; List answers
use `list_partial_f1`, while `official_raw_answer_score` and
`official_extracted_answer_score` are diagnostics.
