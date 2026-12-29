"""Load and validate extraction examples against the memory store's contract."""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from neo4j_graph_ltm.ltm_extractor import EXTRACTION_PROMPT, ground_facts
from neo4j_graph_ltm.ltm_models import ExtractionResult, Message, normalize_text


DATA_DIR = Path(__file__).with_name("data")
SPLITS = ("train", "validation", "held_out")


@dataclass(frozen=True)
class Example:
    id: str
    case_id: str
    category: str
    message: Message
    gold: ExtractionResult

    def prompt(self):
        return [
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": json.dumps({
                "message": self.message.content,
                "occurred_at": self.message.occurred_at.isoformat(),
                "speaker": self.message.user_name,
            }, ensure_ascii=False)},
        ]

    def training_row(self):
        return {
            "prompt": self.prompt(),
            "completion": [{"role": "assistant", "content": self.gold.model_dump_json()}],
        }


def parse_output(raw: str) -> ExtractionResult:
    result = ExtractionResult.model_validate_json(raw, strict=True)
    data = json.loads(raw)
    if not isinstance(data, dict) or data.keys() != ExtractionResult.model_fields.keys():
        raise ValueError("Output must include every ExtractionResult field")
    for collection, items in (("entities", result.entities), ("facts", result.facts)):
        for raw_item, item in zip(data[collection], items, strict=True):
            if raw_item.keys() != type(item).model_fields.keys():
                raise ValueError(f"Every entry in {collection} must include all fields")
    return result


def load_split(data_dir: Path, split: str) -> list[Example]:
    path = data_dir / f"{split}.jsonl"
    examples = []
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                payload = row["input"]
                message = Message(
                    user_id=row["case_id"], user_name=payload["speaker"],
                    conversation_id=row["case_id"], source_id=row["id"],
                    occurred_at=datetime.fromisoformat(payload["occurred_at"]),
                    content=payload["message"],
                )
                gold = parse_output(json.dumps(row["output"], ensure_ascii=False))
                if any(fact.evidence not in message.content for fact in gold.facts):
                    raise ValueError("Evidence must be copied verbatim from the message")
                if len(ground_facts(gold, message)) != len(gold.facts):
                    raise ValueError("A gold fact would be filtered by the store")
                examples.append(Example(row["id"], row["case_id"], row["category"], message, gold))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
    if not examples:
        raise ValueError(f"No examples in {path}")
    return examples


def validate_splits(splits: dict[str, list[Example]]):
    cases, messages, ids = {}, {}, set()
    for split, examples in splits.items():
        for example in examples:
            if example.id in ids:
                raise ValueError(f"Duplicate example ID: {example.id}")
            ids.add(example.id)
            if cases.setdefault(example.case_id, split) != split:
                raise ValueError(f"Case appears in multiple splits: {example.case_id}")
            content = normalize_text(example.message.content)
            if messages.setdefault(content, split) != split:
                raise ValueError(f"Message appears in multiple splits: {example.id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    splits = {split: load_split(args.data_dir, split) for split in SPLITS}
    validate_splits(splits)
    for split, rows in splits.items():
        print(f"{split}: {len(rows)} examples, {sum(not row.gold.should_store for row in rows)} empty outputs")


if __name__ == "__main__":
    main()
