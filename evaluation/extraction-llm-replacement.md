# Extraction LLM evaluation and replacement decision

**Recommendation.** Use the memory-extraction model for asynchronous memory writes if the deployment can absorb its latency. It recovered 67.0% of expected qualified facts, compared with 16.2% for `gpt-4.1-mini`. If extraction blocks the chat response, measure end-to-end latency under expected load before switching.

Both reports contain the same 300 held-out example IDs in the same order and the same expected fact count for each example. The table uses the full runs, including the failed baseline request.

| Metric | Memory-extraction model | `gpt-4.1-mini` |
| --- | ---: | ---: |
| Examples | 300 | 300 |
| Request errors | 0 | 1 |
| Schema validity | 100% | 99.67% |
| Store decision accuracy | 98.67% (296 of 300) | 98.00% (294 of 300) |
| Exact qualified fact-set match | 69.00% (207 of 300) | 32.00% (96 of 300) |
| Triple precision | 69.57% | 19.88% |
| Triple recall | 70.03% | 23.23% |
| Triple F1 | 69.80% | 21.43% |
| Qualified fact recall | 67.00% | 16.16% |
| Verbatim evidence rate | 100% | 98.85% |
| Mean request latency | 18.36 seconds | 2.17 seconds |

The baseline recorded an `APIConnectionError` on `SYNHO211:1` and returned schema-valid responses for the other 299 examples. The scorer saved the full report before exiting with the error message. Excluding that row raises baseline exact match to 32.11%, triple F1 to 21.46%, and qualified fact recall to 16.22%. The extraction-quality gap persists.

Before a full rollout, check queue lag and p95 time from message ingestion to memory availability. Review missed facts on real, human-labeled chats. The memory-extraction model still misses about one-third of expected qualified facts, and 285 of the 300 held-out examples are synthetic.

The full memory-extraction and baseline reports were saved locally as `memory-extraction-held-out.json` and `baseline-held-out.json` under `extractor_training/runs/`.
