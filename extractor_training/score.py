"""Score an OpenAI-compatible extractor on validation or held-out messages."""

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

from openai import APIError, AsyncOpenAI
from openai.lib._pydantic import to_strict_json_schema

from extractor_training.data_tools import DATA_DIR, load_split, parse_output
from neo4j_graph_ltm.ltm_extractor import ground_facts
from neo4j_graph_ltm.ltm_models import ExtractionResult, normalize_text
from neo4j_graph_ltm.memory_config import ModelConfig


def signature(fact, *, qualified=False):
    triple = (normalize_text(fact.subject), fact.relation, normalize_text(fact.object), fact.polarity)
    if qualified:
        return (*triple, fact.memory_kind, fact.valid_from, fact.expires_at, fact.pinned)
    return triple


def measure(example, prediction):
    facts = prediction.facts if prediction is not None else ()
    grounded = ground_facts(prediction, example.message) if prediction is not None else ()
    expected = example.gold.facts
    expected_triples = Counter(signature(fact) for fact in expected)
    actual_triples = Counter(signature(fact) for fact in grounded)
    expected_details = Counter(signature(fact, qualified=True) for fact in expected)
    actual_details = Counter(signature(fact, qualified=True) for fact in grounded)
    return {
        "schema_valid": prediction is not None,
        "store_decision_correct": prediction is not None and prediction.should_store == example.gold.should_store,
        "expected_facts": len(expected),
        "returned_facts": len(facts),
        "grounded_facts": len(grounded),
        "verbatim_evidence_facts": sum(fact.evidence in example.message.content for fact in facts),
        "triple_matches": sum((expected_triples & actual_triples).values()),
        "qualified_matches": sum((expected_details & actual_details).values()),
        "exact_qualified_fact_set": (
            prediction is not None and expected_details == actual_details and len(facts) == len(grounded)
        ),
    }


def summarize(rows):
    totals = Counter()
    for row in rows:
        totals.update(row["metrics"])
    precision = totals["triple_matches"] / totals["returned_facts"] if totals["returned_facts"] else 0.0
    recall = totals["triple_matches"] / totals["expected_facts"] if totals["expected_facts"] else 0.0
    return {
        "examples": len(rows),
        "request_errors": sum(row["request_error"] is not None for row in rows),
        "schema_valid_rate": totals["schema_valid"] / len(rows),
        "store_decision_accuracy": totals["store_decision_correct"] / len(rows),
        "exact_qualified_fact_set_rate": totals["exact_qualified_fact_set"] / len(rows),
        "triple_precision": precision,
        "triple_recall": recall,
        "triple_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "qualified_fact_recall": totals["qualified_matches"] / totals["expected_facts"] if totals["expected_facts"] else None,
        "verbatim_evidence_rate": totals["verbatim_evidence_facts"] / totals["returned_facts"] if totals["returned_facts"] else None,
        "mean_request_ms": sum(row["request_ms"] for row in rows) / len(rows),
    }


async def score(config, examples):
    response_format = {"type": "json_schema", "json_schema": {
        "name": "ExtractionResult", "strict": True,
        "schema": to_strict_json_schema(ExtractionResult),
    }}
    rows = []
    async with AsyncOpenAI(base_url=config.base_url, api_key=config.api_key, timeout=60, max_retries=2) as client:
        for example in examples:
            start = perf_counter()
            raw = prediction = request_error = invalid_output = None
            try:
                response = await client.chat.completions.create(
                    model=config.model, messages=example.prompt(), response_format=response_format,
                )
                if not response.choices:
                    raise ValueError("Provider returned no choices")
                choice = response.choices[0]
                raw = choice.message.content
                if choice.finish_reason != "stop" or choice.message.refusal or not raw:
                    raise ValueError(f"No completed output ({choice.finish_reason})")
                prediction = parse_output(raw)
            except APIError as error:
                request_error = type(error).__name__
            except ValueError as error:
                invalid_output = str(error)
            rows.append({
                "id": example.id, "category": example.category, "output": raw,
                "request_error": request_error, "invalid_output": invalid_output,
                "request_ms": (perf_counter() - start) * 1000,
                "metrics": measure(example, prediction),
            })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=("validation", "held_out"), default="validation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--baseline-model", "--shared-model", action="store_true",
        help="Score the model configured under LTM_BASELINE_*.",
    )
    parser.add_argument("--base-url", help="Override with a separate endpoint without modifying .env.")
    parser.add_argument("--model")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must be a new JSON file")
    if bool(args.base_url) != bool(args.model):
        parser.error("--base-url and --model must be set together")
    if args.base_url and args.baseline_model:
        parser.error("Choose either --baseline-model or an endpoint override")

    if args.base_url:
        key = os.getenv("EXTRACTOR_EVAL_API_KEY")
        if not key:
            parser.error("Set EXTRACTOR_EVAL_API_KEY for the endpoint override")
        config = ModelConfig(args.base_url, args.model, key)
    else:
        config = ModelConfig.load(prefix="LTM_BASELINE" if args.baseline_model else "LTM_EXTRACTION")
    examples = load_split(args.data_dir, args.split)
    rows = asyncio.run(score(config, examples))
    summary = summarize(rows)
    report = {"model": config.model, "split": args.split, "summary": summary, "details": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, ensure_ascii=False)
        target.write("\n")
    print(json.dumps(summary, indent=2))
    if summary["request_errors"]:
        raise SystemExit("Some requests failed. See the per-message results in the report.")


if __name__ == "__main__":
    main()
