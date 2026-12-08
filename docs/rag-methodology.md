# Evidence-Grounded Fiscal RAG

The assistant retrieves fiscal evidence through
validated municipality, function and year keys.

A constrained bilingual query grammar identifies
supported requests. Unrecognized queries are rejected.

The corpus covers 26 state capitals in fiscal year 2024.

Supported metrics:
- Liquidated expenditure.
- Per-capita expenditure using IBGE.
- Per-capita expenditure using DCA.
- Functional expenditure share.

The local Qwen model generates a structured answer
from the retrieved evidence.

Its JSON response is compared with the authoritative
record. Invalid outputs are replaced by a deterministic
response, with the fallback explicitly identified.

Unsupported queries do not invoke the language model.

Evaluation separates raw LLM accuracy from final
system accuracy.

The twenty diagnostic cases are developer-authored.
They do not establish independent generalization.

This is a constrained RAG demonstration, not an
unrestricted conversational assistant.

For structured factual queries, deterministic retrieval
and rendering are sufficient without an LLM. The
generative component serves an experimental purpose.

No production deployment or external inference API is implemented. The source-code distribution excludes model weights and original data.

## Example

uv run --locked --offline python scripts/run_grounded_rag.py \
  --query "Quanto Recife gastou em saúde por habitante em 2024?"
