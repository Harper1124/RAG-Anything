"""Run inside the pinned main checkout with its original RAG index and query code."""
import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from reproduce import chart_mrag, query_mmlongbench_doc


async def query(args):
    plans = json.loads((args.work / "questions.json").read_text(encoding="utf-8"))
    instructions = {}
    for row in plans.values():
        instructions[row["query"]] = (
            'Return one valid JSON object with a parts array. Use each listed integer id once. '
            'Each citations array contains JSON objects, never bare strings. '
            'Example chart part: {"id":1,"answer":"12%","citations":[{"chart_id":"chart_00001_01"}]}. '
            'Example text part: {"id":2,"answer":"34%","citations":[{"paragraph_id":"paragraph_00001_01_01",'
            '"quote":"exact excerpt from the retrieved paragraph"}]}. '
            'These examples illustrate syntax only. Do not reuse their values or IDs. '
            'Answer each listed part. For numeric readings use only the values in requested order, '
            'comma separated. For a qualitative answer or a question asking whether values '
            'changed, give a short phrase. Cite charts by their retrieved source ID. '
            'If evidence is insufficient, use null for answer and [] for citations. '
            'Do not add prose before or after the JSON. Parts: '
            + json.dumps(row["parts"], ensure_ascii=False)
        )
    qa = chart_mrag.questions(args.data)
    if {k: v["query"] for k,v in qa.items()} != {k: v["query"] for k,v in plans.items()}:
        raise ValueError("Arrow and evaluation question sets differ")
    build = query_mmlongbench_doc.build_rag

    async def build_with_format(*params):
        rag = await build(*params)
        original = rag.aquery
        build_messages = rag._build_vlm_messages_with_images

        def formatted_messages(enhanced_prompt, user_query, system_prompt):
            instruction = instructions[user_query]
            prompt = f"{system_prompt}\n\n{instruction}" if system_prompt else instruction
            return build_messages(enhanced_prompt, user_query, prompt)

        async def formatted(question, **options):
            result = await original(question, user_prompt=instructions[question], **options)
            return result if isinstance(result, str) and result.strip() else '{"parts":[]}'

        rag._build_vlm_messages_with_images = formatted_messages
        rag.aquery = formatted
        return rag

    with patch.object(query_mmlongbench_doc, "build_rag", build_with_format):
        await chart_mrag.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.set_defaults(stage="query", mode="mix", seed=42, limit=None)
    asyncio.run(query(parser.parse_args()))
