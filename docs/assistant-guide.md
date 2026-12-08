# Public Policy Intelligence v1.0

## Interactive deterministic mode

uv run --locked --offline python scripts/assistant_cli.py

## Interactive generative mode

uv run --locked --offline python scripts/assistant_cli.py --llm

The model starts on the first supported query and
is reused until the interactive session ends.

Type sair to terminate the application.

## Single query

uv run --locked --offline python scripts/assistant_cli.py \
  --llm --json \
  --query "Quanto Recife gastou em saúde por habitante em 2024?"

## Supported question structures

Quanto Recife gastou em saúde em 2024?

Quanto Recife gastou em saúde por habitante em 2024?

Quanto Recife gastou em saúde por habitante DCA em 2024?

Qual a participação de saúde na despesa de Recife em 2024?

How much did Recife spend on healthcare in 2024?

## Scope

26 Brazilian state capitals.
Fiscal year 2024.
Liquidated expenditure excluding intra-budgetary transactions.

The application uses a constrained query grammar.
It is not a general-purpose conversational assistant.

Deterministic mode does not require model execution.

Generative mode validates the model output against
the selected authoritative record.

Invalid model output triggers an explicitly identified
deterministic fallback.

Failure to start the model terminates the request.

No external inference API is used.
No public server is exposed.
