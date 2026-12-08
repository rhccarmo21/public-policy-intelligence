# Local Language Model Experiment

Model: Qwen2.5-1.5B-Instruct.
Format: GGUF Q4_K_M.
Inference engine: llama.cpp.

The model revision and runtime release are recorded.
Downloaded artifacts are checked against SHA-256
values provided by their respective publishers.

Publisher signatures and attestations were not verified.

The experiment uses four CPU threads and a
2048-token context window.

No GPU offload, system-level installation,
persistent service or external inference API is used.

Five diagnostic requests evaluate:

- Synthetic evidence extraction.
- Real fiscal evidence extraction.
- Missing observations.
- Temporal incompatibility.
- Absence of evidence.

Raw model responses are preserved and compared with
expected JSON objects.

Inference success is distinct from factual correctness.

Evidence is selected manually for these experiments.
Automatic retrieval and enforced factual validation
remain future implementation tasks.

This experiment does not establish production
readiness or generalization.

This source-code distribution excludes original datasets and generated institutional artifacts.
