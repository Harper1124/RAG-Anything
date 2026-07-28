# MMLongBench-Doc evaluation aligned with LeanRAG

Only the final answer extraction and scoring protocol is shared with LeanRAG.
RAG-Anything keeps its own MinerU output, storage layout, query procedure, logs,
and native answer JSONL format.

## Existing experiment artifacts

The historical RAG-Anything prediction file is:

```text
exp/mmlongbench_doc/answers/qa_results_mix_mm.jsonl
```

It contains 1,072 records. The free-form model response is stored in `answer`,
not `prediction`. The scorer accepts both formats:

- LeanRAG-style input: `doc_id`, `question_id`, `prediction`
- Native RAG-Anything input: `doc_id`, `question_id`, `answer`

Both are converted internally to `raw_prediction` and then follow the exact
same extraction and rule-based scoring path. The old files under
`exp/mmlongbench_doc/evaluation_results/` are diagnostic historical results;
do not use them as the input to the aligned scorer.

The missing run log, MinerU `output/`, and index `storage/` are not needed to
rescore the existing 1,072 answers. They are needed only to reproduce parsing,
indexing, or answer generation from scratch.

## Rescore the existing RAG-Anything answers

Run from the repository root. First install evaluator-only dependencies:

```bash
python -m pip install -r reproduce/requirements_mmlongbench_eval.txt
```

Check `.env` so that the evaluation model settings match the LeanRAG run
exactly. In particular, use the same model, endpoint, `temperature: 0.0`, and
`max_tokens: 256`. These settings are independent of the LLM/VLM endpoint used
by RAG-Anything to generate the original answers:

```bash
EVALUATION_MODEL=qwen2.5:7b
EVALUATION_API_KEY=ollama
EVALUATION_BASE_URL=http://127.0.0.1:11444/v1
EVALUATION_TEMPERATURE=0.0
EVALUATION_MAX_TOKENS=256
```

Then run:

```bash
python -m multimodal.score_mmlongbench_doc \
  --dataset_dir /path/to/datasets/mmlongbench_doc \
  --predictions_file exp/mmlongbench_doc/answers/qa_results_mix_mm.jsonl \
  --output_file exp/mmlongbench_doc/evaluation_results/leanrag_aligned_scores.json \
  --extract_answers
```

`--config reproduce/mmlongbench_config.example.yaml` remains supported as an
explicit override, but it is not required when `.env` contains the
`EVALUATION_*` settings above.

No prediction conversion command is required. For these historical records,
the scorer reads `answer` as the raw prediction. It still obtains gold answers
and metadata from `/path/to/datasets/mmlongbench_doc/qa.jsonl`; embedded
`correct_answer` and `expected_answer` fields are ignored for scoring.

The historical prediction file contains 1,072 predictions, while its old score
reports 1,082 gold samples. Therefore, the aligned output will report this
coverage difference unless the missing ten predictions are generated. Do not
compare it with a LeanRAG run over a different sample set without reporting the
coverage.

## Regenerate answers only when necessary

If the original MinerU output and storage indexes are unavailable, they must be
rebuilt before querying. This is a RAG-Anything reproduction step, not part of
the LeanRAG-aligned scoring protocol.

The optional full reproduction layout is:

```text
exp/mmlongbench_doc/
  answers/
  evaluation_results/
  log/       # full-run logs
  output/    # per-document MinerU results
  storage/   # per-document RAG indexes
```

For example, configure the existing scripts to write logs there:

```bash
mkdir -p exp/mmlongbench_doc/{log,output,storage}
export LOG_DIR="$PWD/exp/mmlongbench_doc/log"
```

For each source PDF, build its index with the existing RAG-Anything command:

```bash
python reproduce/index.py /path/to/document.pdf \
  --working_dir exp/mmlongbench_doc/storage/document_key \
  --output exp/mmlongbench_doc/output/document_key
```

After all per-document indexes exist under one working root, generate answers:

```bash
python reproduce/query_mmlongbench_doc.py \
  --data-dir /path/to/datasets/mmlongbench_doc \
  --working-root exp/mmlongbench_doc/storage \
  --output exp/mmlongbench_doc/answers/qa_results_mix_mm.jsonl \
  --mode mix \
  --save-retrieval-evidence
```

Add `--vlm-enhanced` only if the intended RAG-Anything query baseline uses
online VLM enhancement. It is unrelated to the final evaluation model.

When `--save-retrieval-evidence` is set, each JSONL row also contains a
`retrieval_evidence` object. Its `prompt` field is the LightRAG
`only_need_prompt` output for the same question and query mode, i.e. the
retrieved chunk/entity/relation context assembled before answer generation.
Use `--retrieval-evidence-max-chars N` to truncate this field if the JSONL file
becomes too large; the default `0` keeps the full prompt.

The same flag also writes `llm_prompt_trace`, a list of model calls made during
the actual answer-generation request. This is useful when you need to audit the
exact prompt/messages routed through the local OpenAI-compatible adapter. Inline
image payloads are replaced with `<image data omitted>` to keep the JSONL
inspectable.

## Metrics to compare

Use:

- `overall.answer_score` as the main score
- `by_answer_format.*.answer_score`
- `by_doc_type.*.answer_score`
- `official_raw_answer_score` and `official_extracted_answer_score` as diagnostics

For List answers, the main `answer_score` is `list_partial_f1`. Extraction
failure does not fall back to the raw answer. No LLM judge, extraction guard,
`best(raw, extracted)`, or legacy score is used.
