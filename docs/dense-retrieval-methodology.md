# Dense and Hybrid Retrieval

The experiment compares word TF-IDF, character
TF-IDF, latent semantic analysis and hybrid retrieval.

Truncated SVD projects the lexical representation
into 64 latent dimensions, with random seed 42.

Hybrid retrieval combines nonnegative latent
similarity and character similarity with equal weights.

These weights and dimensions are exploratory choices,
not optimized or independently validated parameters.

Evaluation uses 24 additional answerable queries
and nine unsupported-query diagnostics.

The queries are developer-authored and are not an
independent evaluation of generalization.

Positive retrieval similarity does not establish
that the underlying question can be answered.

The unsupported-query experiment measures candidate
retrieval, not factual answer generation.

No production retrieval method is selected yet.

No neural embedding model, generative language model,
external API or paid service is used.

This source-code distribution excludes original datasets and generated institutional artifacts.
