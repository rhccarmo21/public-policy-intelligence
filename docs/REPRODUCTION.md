# Reproduction guide

## Source-only verification

    uv sync --locked
    uv run --locked pytest
    uv run --locked ruff check .

29 tests passed in the institutional candidate validation.
Model weights and the complete corpus are not required for these tests.

## Required layout

    laboratory/
      projects/
        brazilian-capital-budget-priorities/
          data/processed/capitals-2024-v1/
        public-policy-intelligence/
      infrastructure/
        tools/

The retrieval code locates the sibling project relative to its
source file, not from DATASETS_ROOT. It requires the exact original
CSV byte sequences:

    capital-totals.csv
    82e8f2eaebbabdf040ee94f69c88192bc7571b394c43627b9cb0a9cc622ee40a

    functional-indicators.csv
    6f7aa9c9a5db043c5e9adc67a96b281b2cd09ca8342bd102539492231b2480be

The original research data and corpus are not included.
See the research project's reproduction guide. A fresh source
snapshot may not have these hashes. Do not bypass integrity checks.

## Retrieval (no LLM required)

From this project root:

    uv run --locked python -m public_policy_intelligence.retrieval
    uv run --locked python -m public_policy_intelligence.advanced_retrieval

Expected corpus: reports/outputs/retrieval-v1/knowledge-corpus.json
(728 records), SHA-256:
38a2d481039568b34d3c38323739784661c7dc0546e0fd02ade36950ef22c884

After the corpus is built:

    uv run --locked python -m public_policy_intelligence.retrieval --query "Recife saúde"
    uv run --locked python scripts/assistant_cli.py

## Optional local generation

The original experiment used Qwen2.5-1.5B-Instruct GGUF Q4_K_M,
revision dd26da440ef0330c47919d1ecae0966d24022222, and llama.cpp b10453.

Upstream projects:

- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF
- https://github.com/ggml-org/llama.cpp

The acquisition script downloads runtime and model artifacts via
HTTPS and verifies SHA-256; publisher signatures were not verified.
It requires curl, Linux x86-64, CPU compatibility, internet access
and more than 5 GiB of free disk space. Inspect it before use.
It creates infrastructure/tools/local-inference-v1 and
reports/outputs/local-llm-v1; neither destination may already exist.

Once the original corpus is present:

    uv run --locked python scripts/local_model_experiment.py
    uv run --locked python scripts/run_grounded_rag.py
    uv run --locked python scripts/assistant_cli.py --llm

Type sair to quit. Example:

    Quanto Recife gastou em saúde por habitante em 2024?

Supported queries use a constrained grammar. Unsupported queries
trigger abstention before inference. The final answer is rendered
deterministically from the source even when the LLM output matches.
The generative component is experimental. Full historical
reproduction from this source distribution alone is not established.
