# Public Policy Intelligence

## Lexical retrieval baseline

The initial knowledge base uses the reproduced
analytical outputs of Scientific Project 002.

The corpus preserves monetary values as decimal
strings, municipality identifiers, population
denominators and source hashes.

Missing observations remain explicit.

## NLP method

TF-IDF vectorization with word unigrams and bigrams,
accent normalization and cosine similarity.

Selected functional labels include manually authored
Portuguese and English terminology.

The index is rebuilt from JSON rather than loading
serialized executable model objects.

## Evaluation

Twelve developer-authored diagnostic queries.

Metrics: Hit@1, Hit@5 and mean reciprocal rank.

The initial acceptance threshold is ten successful
top-five retrievals out of twelve queries.

This small diagnostic set is not independent
evidence of generalization.

## Limitations

Lexical similarity is not a measure of factual
confidence, semantic understanding or relevance
across unrestricted natural language.

The system retrieves evidence. It does not generate
answers, use dense embeddings or execute a language
model.

No external API, credential or paid service is used.

This source-code distribution excludes original datasets and generated institutional artifacts.
