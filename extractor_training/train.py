"""Fine-tune a single-GPU QLoRA extractor and select it using validation loss."""

import argparse
import json
from pathlib import Path

from extractor_training.data_tools import DATA_DIR, load_split, validate_splits


BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--smoke", action="store_true", help="Train for one optimizer step with a small subset.")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")

    train = load_split(args.data_dir, "train")
    validation = load_split(args.data_dir, "validation")
    validate_splits({"train": train, "validation": validation})
    if args.smoke:
        train, validation = train[:8], validation[:4]

    # These packages are installed in the GPU training environment only.
    try:
        import torch  # pyrefly: ignore[missing-import]
        from datasets import Dataset  # pyrefly: ignore[missing-import]
        from peft import LoraConfig  # pyrefly: ignore[missing-import]
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # pyrefly: ignore[missing-import]
        from trl import SFTConfig, SFTTrainer  # pyrefly: ignore[missing-import]
    except ModuleNotFoundError as error:
        parser.error(
            f"Missing training dependency '{error.name}'. On the GPU laptop, install "
            "CUDA-enabled PyTorch, then run: python -m pip install -r "
            "extractor_training/requirements-gpu.txt"
        )

    if not torch.cuda.is_available():
        parser.error("This training script needs an NVIDIA GPU visible to CUDA.")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.revision)
    data = {}
    for name, examples in (("train", train), ("validation", validation)):
        rows = []
        for example in examples:
            row = example.training_row()
            tokens = tokenizer.apply_chat_template(
                row["prompt"] + row["completion"], tokenize=True, return_dict=False,
            )
            if len(tokens) > args.max_length:
                parser.error(f"{example.id} needs {len(tokens)} tokens. Increase --max-length to preserve its answer.")
            rows.append(row)
        data[name] = Dataset.from_list(rows)

    bf16 = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, revision=args.revision, torch_dtype=dtype, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        ),
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=data["train"],
        eval_dataset=data["validation"],
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=str(args.out), max_length=args.max_length, completion_only_loss=True,
            num_train_epochs=args.epochs, max_steps=1 if args.smoke else -1,
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=8, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=1e-4, bf16=bf16, fp16=not bf16, seed=42,
            eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
            metric_for_best_model="eval_loss", greater_is_better=False, save_total_limit=2,
            prediction_loss_only=True, logging_steps=1, report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model(str(args.out / "adapter"))
    metadata = {
        "base_model": args.base_model,
        "revision": getattr(model.config, "_commit_hash", None) or args.revision,
        "train_examples": len(train), "validation_examples": len(validation),
        "best_validation_loss": trainer.state.best_metric, "smoke": args.smoke,
    }
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
