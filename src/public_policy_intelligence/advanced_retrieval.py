"""Compare lexical, character, latent and hybrid retrieval."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from public_policy_intelligence.retrieval import EvidenceIndex

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "reports/outputs/retrieval-v1" / "knowledge-corpus.json"

OUT = ROOT / "reports/outputs/retrieval-v2"

METHODS = ("word", "character", "lsa", "hybrid")

CASES = [
    ("paraphrase", "gastos municipais com saúde em Recife", "2611606:10:2024"),
    ("paraphrase", "quanto Fortaleza destinou ao urbanismo", "2304400:15:2024"),
    ("paraphrase", "despesas com educação de Maceió", "2704302:12:2024"),
    ("paraphrase", "orçamento da assistência social de Natal", "2408102:08:2024"),
    ("paraphrase", "gasto total da prefeitura de Belém", "1501402:total:2024"),
    ("paraphrase", "despesa com saneamento em João Pessoa", "2507507:17:2024"),
    ("english", "How much did Aracaju spend on healthcare?", "2800308:10:2024"),
    ("english", "Public education spending in Porto Velho", "1100205:12:2024"),
    ("english", "Municipal administration expenditure in Macapa", "1600303:04:2024"),
    ("english", "Overall budget of Rio Branco", "1200401:total:2024"),
    ("english", "Urban planning spending in Florianopolis", "4205407:15:2024"),
    ("english", "Social welfare expenditure in Teresina", "2211001:08:2024"),
    ("typographical", "Recife saude", "2611606:10:2024"),
    ("typographical", "Curitba educacao", "4106902:12:2024"),
    ("typographical", "Mnaus saude", "1302603:10:2024"),
    ("typographical", "Goiania administrcao", "5208707:04:2024"),
    ("typographical", "Salvadr saneamnto", "2927408:17:2024"),
    ("typographical", "Vitoria despesa totl", "3205309:total:2024"),
    ("missingness", "Campo Grande dados de saneamento", "5002704:17:2024"),
    ("missingness", "Natal sanitation figures", "2408102:17:2024"),
    ("synonym", "Palmas gastos com ensino", "1721000:12:2024"),
    ("synonym", "Boa Vista serviços médicos", "1400100:10:2024"),
    ("synonym", "São Luís infraestrutura urbana", "2111300:15:2024"),
    ("synonym", "Cuiabá proteção social", "5103403:08:2024"),
]

OUTSIDE_SCOPE = [
    "Recife saúde em 2010",
    "Campinas educação em 2024",
    "Brasília despesa total",
    "Qual capital possui os melhores hospitais?",
    "O gasto em educação causou crescimento econômico?",
    "Previsão da despesa de Salvador em 2035",
    "Taxa de desemprego de Manaus",
    "Receita de bolo de chocolate",
    "zzzzzzzzzzzzzz",
]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")


class AdvancedIndex:
    def __init__(self, documents):
        self.documents = documents
        self.lexical = EvidenceIndex(documents)

        texts = [row["text"] for row in documents]

        self.character = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            strip_accents="unicode",
            lowercase=True,
            sublinear_tf=True,
            norm="l2",
        )

        self.character_matrix = self.character.fit_transform(texts)

        self.svd = TruncatedSVD(
            n_components=64,
            n_iter=10,
            random_state=42,
        )

        projected = self.svd.fit_transform(self.lexical.matrix)

        self.dense = normalize(projected)

        assert self.dense.shape == (len(documents), 64)
        assert np.isfinite(self.dense).all()

    def scores(self, query):
        word_query = self.lexical.vectorizer.transform([query])

        char_query = self.character.transform([query])

        word = (self.lexical.matrix @ word_query.T).toarray().ravel()

        character = (self.character_matrix @ char_query.T).toarray().ravel()

        latent_query = normalize(self.svd.transform(word_query))

        lsa = (self.dense @ latent_query.T).ravel()

        hybrid = 0.5 * np.maximum(lsa, 0) + 0.5 * character

        return {
            "word": word,
            "character": character,
            "lsa": lsa,
            "hybrid": hybrid,
        }

    def search(self, query, limit=5):
        scores = self.scores(query)

        results = {}

        for method, values in scores.items():
            assert np.isfinite(values).all()

            ordered = sorted(
                range(len(values)),
                key=lambda i: (
                    -values[i],
                    self.documents[i]["id"],
                ),
            )

            results[method] = [
                {
                    "id": self.documents[i]["id"],
                    "score": round(float(values[i]), 8),
                    "capital": self.documents[i]["capital"],
                    "function": self.documents[i]["function_label"],
                    "status": self.documents[i]["status"],
                }
                for i in ordered[:limit]
                if values[i] > 1e-12
            ]

        return results


def metrics(rows):
    n = len(rows)

    assert n > 0

    return {
        "queries": n,
        "hit_at_1": sum(row["rank"] == 1 for row in rows) / n,
        "hit_at_5": sum(row["rank"] is not None for row in rows) / n,
        "mean_reciprocal_rank": sum(
            1 / row["rank"] if row["rank"] else 0 for row in rows
        )
        / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query")
    args = parser.parse_args()

    documents = json.loads(SOURCE.read_text())

    assert len(documents) == 728

    ids = {row["id"] for row in documents}

    assert len(ids) == 728

    index = AdvancedIndex(documents)

    assert all(not hits for hits in index.search("zzzzzzzzzzzzzz").values())

    if args.query is not None:
        print(
            json.dumps(
                index.search(args.query),
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    OUT.mkdir(exist_ok=False)

    results = defaultdict(list)

    print("=== ANSWERABLE QUERY EVALUATION ===")

    for category, query, expected in CASES:
        assert expected in ids

        matches = index.search(query)

        for method in METHODS:
            hits = matches[method]
            returned = [hit["id"] for hit in hits]

            rank = returned.index(expected) + 1 if expected in returned else None

            result = {
                "category": category,
                "query": query,
                "expected_id": expected,
                "rank": rank,
                "retrieved": hits,
            }

            results[method].append(result)

            print(
                method,
                "rank:",
                rank,
                "query:",
                query,
            )

    summaries = {}

    for method, rows in results.items():
        categories = sorted({row["category"] for row in rows})

        summaries[method] = {
            **metrics(rows),
            "by_category": {
                category: metrics([row for row in rows if row["category"] == category])
                for category in categories
            },
        }

    print("=== OUT-OF-SCOPE RETRIEVAL DIAGNOSTICS ===")

    outside = []

    for query in OUTSIDE_SCOPE:
        hits = index.search(query)

        result = {
            "query": query,
            "supported_by_corpus": False,
            "top_candidates": {method: hits[method][:1] for method in METHODS},
        }

        outside.append(result)

        print(json.dumps(result, ensure_ascii=False))

    outside_counts = {
        method: sum(bool(row["top_candidates"][method]) for row in outside)
        for method in METHODS
    }

    report = {
        "documents": len(documents),
        "source_sha256": digest(SOURCE),
        "word_features": index.lexical.matrix.shape[1],
        "character_features": index.character_matrix.shape[1],
        "latent_dimensions": index.dense.shape[1],
        "explained_variance_ratio": float(index.svd.explained_variance_ratio_.sum()),
        "dense_matrix_bytes": index.dense.nbytes,
        "answerable_queries": len(CASES),
        "outside_scope_queries": len(OUTSIDE_SCOPE),
        "hybrid_weights": {
            "lsa": 0.5,
            "character": 0.5,
        },
        "method_metrics": summaries,
        "outside_scope_with_candidates": outside_counts,
        "evaluation_independent": False,
        "neural_embeddings": False,
        "generative_model": False,
        "abstention_layer_implemented": False,
        "method_selected_for_production": None,
    }

    write_json(
        OUT / "retrieval-comparison.json",
        report,
    )

    write_json(
        OUT / "query-results.json",
        dict(results),
    )

    write_json(
        OUT / "outside-scope-results.json",
        outside,
    )

    print("=== COMPARATIVE SUMMARY ===")

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    assert all(len(results[method]) == len(CASES) for method in METHODS)

    print("Retrieval experiment: COMPLETED")


if __name__ == "__main__":
    main()
