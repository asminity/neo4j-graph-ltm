# Train and test the fact extractor

This folder contains code and instructions for training and scoring a replacement for the chat model that extracts facts. Training and scoring do not need Neo4j. Obtain the labeled dataset separately and place it under `extractor_training/data/`.

## Dataset

| Split | Messages | Purpose |
| --- | ---: | --- |
| `data/train.jsonl` | 1,090 | Train the adapter |
| `data/validation.jsonl` | 200 | Select a checkpoint and inspect mistakes |
| `data/held_out.jsonl` | 300 | Score the selected checkpoint |

All 30 scenarios from `graph_memory_evaluation` are represented, with each scenario assigned to exactly one split. The **71 unique user messages** from those scenarios have message-level labels. The dataset also includes 960 rule-labeled synthetic examples and 559 other examples, including the 90-row Qwen training batch (`QW001`–`QW090`). The rule-labeled examples use separate wording templates and topic pools for each split and cover English and Hinglish. About **25%** of each split contains no facts to save. The dataset's `data/manifest.json` records the source scenarios, imported batches, skipped events, and synthetic expansion counts.

The source benchmark's questions and graph checkpoints measure later steps of the memory pipeline. The JSONL files here label what can be extracted from **one message at a time**. For example, `Yes.` in T11 has an empty output because the extractor does not receive the preceding assistant message. Project and environment qualifiers can appear in fact text because the current output schema has no `scope` field. Importance and confidence values are annotation targets, and are not calibrated probabilities.

The held-out file contains 300 messages, including 285 synthetic examples. Its score measures performance on these designed scenarios. Use independently collected and human-reviewed messages to measure performance on real chats. The original graph evaluation suite shares examples with these splits and should be reported as a regression check after training.

## 1. Copy to the GPU laptop and validate

Run commands from the project root. Copy the training source files from `extractor_training/`, along with `src/`, `pyproject.toml`, the root `README.md`, and `LICENSE`. These files let you install the package that provides the extraction prompt, schema, and evidence rules. Copy the three JSONL files and `manifest.json` into `extractor_training/data/` on the GPU laptop. The source evaluation download is only needed to audit the dataset's origin. Set any API credentials separately on the machine where scoring runs.

Install the project dependencies in a fresh Python environment and validate the dataset. CPU is enough for this command and for scoring a remote endpoint.

```bash
python -m pip install -e .
python -m extractor_training.data_tools
```

## 2. Train on the GPU laptop

Use an NVIDIA GPU visible to CUDA. If you are on Windows, these commands can run in WSL 2 with CUDA configured. Install a CUDA-enabled PyTorch build appropriate for the GPU driver before the training dependencies. [PyTorch installation](https://pytorch.org/get-started/locally/)

On the GPU laptop, select the same Python environment in your editor that you use for the install command. Dataset validation and remote scoring only need the project dependencies from step 1.

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
python -m pip install -r extractor_training/requirements-gpu.txt
python -m extractor_training.train --smoke --out extractor_training/runs/smoke
python -m extractor_training.train --out extractor_training/runs/qwen4b
```

The smoke run performs one optimizer step. The full run uses 4-bit NF4 QLoRA with rank 16, batch size 1, gradient accumulation 8, and a learning rate of `1e-4` for up to three epochs. It saves the checkpoint with the lowest validation loss under `runs/qwen4b/adapter/`. The `training.json` file records the base model, revision, and validation loss. Use `--revision` to pin the base model to a particular revision when reproducing a run.

## 3. Score the selected adapter

Serve the adapter with the same base model and revision through an OpenAI-compatible endpoint that supports strict JSON Schema output. For example, in a separate vLLM environment on a GPU machine with enough memory to serve the base model, run the following command and add `--revision` with the revision from `training.json` when available. [vLLM LoRA serving](https://docs.vllm.ai/en/stable/features/lora/) · [vLLM structured outputs](https://docs.vllm.ai/en/stable/features/structured_outputs/)

```bash
export EXTRACTOR_EVAL_API_KEY="your-local-server-key"
vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-lora --lora-modules extractor=extractor_training/runs/qwen4b/adapter --max-model-len 4096 --api-key "$EXTRACTOR_EVAL_API_KEY"
```

Set `EXTRACTOR_EVAL_API_KEY` in the scoring shell as well. On Windows PowerShell use `$env:EXTRACTOR_EVAL_API_KEY = 'your-local-server-key'`. Replace `127.0.0.1` if the server is running on another machine and the endpoint is reachable from the scoring machine.

```bash
python -m extractor_training.score --split validation --base-url http://127.0.0.1:8000/v1 --model extractor --out extractor_training/runs/qwen-validation.json
python -m extractor_training.score --split held_out --base-url http://127.0.0.1:8000/v1 --model extractor --out extractor_training/runs/qwen-held-out.json
```

Run held-out scoring after model selection. For comparison, set `LTM_BASELINE_BASE_URL`, `LTM_BASELINE_MODEL`, and `LTM_BASELINE_API_KEY` in `.env` and score the same held-out messages using the baseline model:

```bash
python -m extractor_training.score --split held_out --baseline-model --out extractor_training/runs/baseline-held-out.json
```

Start with `schema_valid_rate`, `store_decision_accuracy`, `triple_f1`, `qualified_fact_recall`, and `verbatim_evidence_rate`. Matching triples compares subject, relation, object and polarity after basic name normalization. Qualified matching also checks memory kind, dates, and pinning. Equivalent relation names are counted separately, so inspect per-message results. These scores do not assess entity aliases, free-text scope, or calibration of importance and confidence.

Once the extractor passes your checks, set `LTM_EXTRACTION_BASE_URL`, `LTM_EXTRACTION_MODEL`, and `LTM_EXTRACTION_API_KEY` in the memory project's `.env`. The rest of the memory pipeline can use its existing models.
