# Public Policy Intelligence

Institutional closure v1.0.

## Knowledge base

728 fiscal records and explicit absence records.

26 total expenditure observations.
521 functional expenditure observations.
181 unreported capital-function combinations.

## Retrieval experiments

Word TF-IDF.
Character TF-IDF.
Latent semantic analysis.
Hybrid retrieval.

Character retrieval achieved the highest Hit@5
in the 24-query comparative diagnostic experiment.

## Local language model

Qwen2.5-1.5B-Instruct.
GGUF Q4_K_M.
llama.cpp build 10453.
CPU inference.

## Grounded generation

Constrained natural-language parsing.
Structured key lookup.
Pre-generation scope validation.
Post-generation factual validation.
Deterministic fallback.

The initial integrated experiment passed 20 of 20
diagnostic cases, including ten correct abstentions.

Nine of ten raw model outputs matched the expected
structured contract.

## Corpus audit

All 728 records are exercised using four metrics.

The resulting 2,912 checks validate deterministic
retrieval and fallback behavior, not LLM accuracy
on 2,912 independent questions.

## Limitations

Developer-authored diagnostic evaluation.
No independent generalization assessment.
No unrestricted language understanding.
No comprehensive security or adversarial evaluation.
No production deployment.
The source-code distribution excludes model weights, original data and generated products.

The deterministic structured retrieval is sufficient
for supported factual questions. Generative inference
is an experimental component.

## Preservation

Git history, experiment outputs, corpus and runtime
provenance are preserved.

Model weights and the original runtime distribution
are preserved separately from the Git repository.

Notebook restoration evidence is recorded in the
institutional closure backup.

## Next stage

Phase Y: professional portfolio consolidation.
