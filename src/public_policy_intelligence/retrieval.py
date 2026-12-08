"""Retrieve traceable public policy evidence using lexical NLP."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT.parent
    / "brazilian-capital-budget-priorities"
    / "data/processed/capitals-2024-v1"
)

OUT = ROOT / "reports/outputs/retrieval-v1"

ALIASES = {
    "total": "despesa total gasto total total expenditure overall budget",
    "04": "administracao administration",
    "08": "assistencia social social assistance welfare",
    "10": "saude health healthcare",
    "12": "educacao education",
    "15": "urbanismo urban development urban planning",
    "17": "saneamento sanitation",
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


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


def build_corpus():
    totals_path = SOURCE / "capital-totals.csv"
    functions_path = SOURCE / "functional-indicators.csv"

    hashes = {
        totals_path.name: digest(totals_path),
        functions_path.name: digest(functions_path),
    }

    assert hashes[totals_path.name] == (
        "82e8f2eaebbabdf040ee94f69c88192bc7571b394c43627b9cb0a9cc622ee40a"
    )

    assert hashes[functions_path.name] == (
        "6f7aa9c9a5db043c5e9adc67a96b281b2cd09ca8342bd102539492231b2480be"
    )

    totals = read_csv(totals_path)
    functions = read_csv(functions_path)

    assert len(totals) == 26
    assert len(functions) == 521

    labels = defaultdict(set)
    observed = {}
    sums = defaultdict(lambda: Decimal("0.00"))

    for row in functions:
        code = row["municipality_code"]
        function = row["function_code"]

        key = (code, function)

        assert key not in observed

        observed[key] = row
        labels[function].add(row["function_label"])
        sums[code] += Decimal(row["expenditure_brl"])

    assert len(labels) == 27

    documents = []

    for city in totals:
        code = city["municipality_code"]
        name = city["municipality_name"]
        region = city["region"]
        state = city["state"]

        assert city["year"] == "2024"
        assert city["stage"] == "liquidated"

        assert sums[code] == Decimal(city["expenditure_brl"])

        for function in ["total", *sorted(labels)]:
            record = city if function == "total" else observed.get((code, function))

            label = (
                "Despesa total" if function == "total" else sorted(labels[function])[0]
            )

            aliases = ALIASES.get(function, "")

            status = "observed" if record else "not_reported"

            status_text = (
                "observado reported"
                if record
                else "nao reportado ausente missing unreported"
            )

            text = (
                f"{name} {name} {state} {region} "
                f"{label} {aliases} {aliases} "
                f"2024 {status_text}"
            )

            filename = totals_path.name if function == "total" else functions_path.name

            document = {
                "id": f"{code}:{function}:2024",
                "text": text,
                "capital": name,
                "municipality_code": code,
                "region": region,
                "function": function,
                "function_label": label,
                "year": 2024,
                "status": status,
                "expenditure_brl": (record["expenditure_brl"] if record else None),
                "ibge_per_capita_brl": (
                    record["ibge_per_capita_brl"] if record else None
                ),
                "dca_per_capita_brl": (
                    record["dca_per_capita_brl"] if record else None
                ),
                "expenditure_share_pct": (
                    "100.0000"
                    if function == "total"
                    else record["expenditure_share_pct"]
                    if record
                    else None
                ),
                "source": {
                    "organization": "SICONFI and IBGE",
                    "research_commit": "1391016",
                    "file": filename,
                    "sha256": hashes[filename],
                    "population_reference": "2024-07-01",
                },
            }

            documents.append(document)

    assert len(documents) == 728
    assert len({row["id"] for row in documents}) == 728

    assert sum(row["status"] == "not_reported" for row in documents) == 181

    return documents


class EvidenceIndex:
    def __init__(self, documents):
        self.documents = documents

        self.vectorizer = TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(1, 2),
            norm="l2",
            sublinear_tf=True,
        )

        self.matrix = self.vectorizer.fit_transform([row["text"] for row in documents])

    def search(self, query, limit=5):
        if not 1 <= limit <= 20:
            raise ValueError("Limit must be between 1 and 20")

        if not query.strip():
            return []

        vector = self.vectorizer.transform([query])

        if vector.nnz == 0:
            return []

        scores = (self.matrix @ vector.T).toarray().ravel()

        ordered = sorted(
            range(len(scores)),
            key=lambda i: (-scores[i], self.documents[i]["id"]),
        )

        return [
            {
                "retrieval_score": round(float(scores[i]), 8),
                "evidence": self.documents[i],
            }
            for i in ordered[:limit]
            if scores[i] > 0
        ]


def evaluate(index):
    cases = [
        ("São Paulo despesa total", "3550308:total:2024"),
        ("Vitória total expenditure", "3205309:total:2024"),
        ("Recife saúde", "2611606:10:2024"),
        ("Manaus healthcare", "1302603:10:2024"),
        ("Salvador education", "2927408:12:2024"),
        ("Curitiba educação", "4106902:12:2024"),
        ("Fortaleza urbanismo", "2304400:15:2024"),
        ("Porto Alegre urban development", "4314902:15:2024"),
        ("Goiânia administration", "5208707:04:2024"),
        ("Belém assistência social", "1501402:08:2024"),
        ("Natal saneamento não reportado", "2408102:17:2024"),
        ("Campo Grande sanitation missing", "5002704:17:2024"),
    ]

    results = []

    for query, expected in cases:
        hits = index.search(query)

        ids = [hit["evidence"]["id"] for hit in hits]

        rank = ids.index(expected) + 1 if expected in ids else None

        result = {
            "query": query,
            "expected_id": expected,
            "rank": rank,
            "hit_at_5": rank is not None,
            "hit_at_1": rank == 1,
        }

        results.append(result)

        print(json.dumps(result, ensure_ascii=False))

    n = len(results)

    report = {
        "documents": len(index.documents),
        "vocabulary_size": len(index.vectorizer.vocabulary_),
        "matrix_shape": list(index.matrix.shape),
        "nonzero_features": int(index.matrix.nnz),
        "queries": n,
        "hit_at_1": sum(row["hit_at_1"] for row in results) / n,
        "hit_at_5": sum(row["hit_at_5"] for row in results) / n,
        "mean_reciprocal_rank": sum(
            1 / row["rank"] if row["rank"] else 0 for row in results
        )
        / n,
        "out_of_vocabulary_returns_empty": (index.search("zzzzzzzzzzzzzz") == []),
        "evaluation_type": "developer_authored_diagnostic_queries",
        "independent_evaluation": False,
        "retrieval_method": "TF-IDF cosine similarity",
        "dense_embeddings": False,
        "generative_model": False,
        "results": results,
    }

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--query")
    parser.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()

    if args.query is not None:
        documents = json.loads((OUT / "knowledge-corpus.json").read_text())

        result = EvidenceIndex(documents).search(args.query, args.limit)

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    documents = build_corpus()

    index = EvidenceIndex(documents)

    OUT.mkdir(exist_ok=False)

    write_json(OUT / "knowledge-corpus.json", documents)

    report = evaluate(index)

    write_json(OUT / "retrieval-evaluation.json", report)

    write_json(
        OUT / "example-retrieval.json",
        index.search("Recife saúde"),
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))

    assert report["out_of_vocabulary_returns_empty"]

    assert report["hit_at_5"] >= 10 / 12, "Retrieval baseline requires improvement"

    print("Lexical retrieval baseline: PASSED")


if __name__ == "__main__":
    main()
