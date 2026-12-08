"""Constrained natural-language retrieval and factual validation."""

import json
import re
import unicodedata
from decimal import Decimal

ALIASES = {
    "total": ("total", "despesa total", "total expenditure"),
    "04": ("administracao", "administration"),
    "08": ("assistencia social", "social assistance"),
    "10": ("saude", "health", "healthcare"),
    "12": ("educacao", "education"),
    "15": ("urbanismo", "urban development", "urban planning"),
    "17": ("saneamento", "sanitation"),
}

PATTERNS = [
    (
        r"quanto (?P<city>.+?) gastou em (?P<function>.+?) "
        r"por habitante dca em (?P<year>\d{4})",
        "dca_per_capita_brl",
    ),
    (
        r"quanto (?P<city>.+?) gastou em (?P<function>.+?) "
        r"por habitante(?: ibge)? em (?P<year>\d{4})",
        "ibge_per_capita_brl",
    ),
    (
        r"quanto (?P<city>.+?) gastou em (?P<function>.+?) "
        r"em (?P<year>\d{4})",
        "expenditure_brl",
    ),
    (
        r"quanto (?P<city>.+?) gastou no total em (?P<year>\d{4})",
        "expenditure_brl",
    ),
    (
        r"qual a participacao de (?P<function>.+?) "
        r"na despesa de (?P<city>.+?) em (?P<year>\d{4})",
        "expenditure_share_pct",
    ),
    (
        r"how much did (?P<city>.+?) spend on (?P<function>.+?) "
        r"per inhabitant in (?P<year>\d{4})",
        "ibge_per_capita_brl",
    ),
    (
        r"how much did (?P<city>.+?) spend on (?P<function>.+?) "
        r"in (?P<year>\d{4})",
        "expenditure_brl",
    ),
]

METRICS = {
    "ibge_per_capita_brl": "Despesa por habitante (IBGE)",
    "dca_per_capita_brl": "Despesa por habitante (DCA)",
    "expenditure_brl": "Despesa liquidada",
    "expenditure_share_pct": "Participação na despesa total",
}


def normalize(value):
    text = unicodedata.normalize("NFKD", value.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.strip().rstrip("?").split())


def unsupported(reason):
    return {
        "status": "unsupported",
        "value": None,
        "evidence_id": None,
        "reason": reason,
        "metric": None,
        "evidence": None,
    }


class EvidenceGate:
    def __init__(self, documents):
        self.records = {}
        self.cities = {}
        self.functions = {}

        for row in documents:
            city = normalize(row["capital"])
            code = row["municipality_code"]
            function = row["function"]

            assert self.cities.setdefault(city, code) == code

            key = (code, function, row["year"])

            assert key not in self.records

            self.records[key] = row

            label = re.sub(r"^\d+\s*-\s*", "", row["function_label"])

            names = (label, *ALIASES.get(function, ()))

            for name in names:
                normalized = normalize(name)
                assert self.functions.setdefault(normalized, function) == function

    def resolve(self, question):
        if len(question) > 500:
            return unsupported("query_too_long")

        text = normalize(question)

        for pattern, metric in PATTERNS:
            match = re.fullmatch(pattern, text)

            if match is None:
                continue

            fields = match.groupdict()

            year = int(fields["year"])

            if year != 2024:
                return unsupported("year_not_covered")

            city = self.cities.get(fields["city"])

            if city is None:
                return unsupported("municipality_not_covered")

            function = self.functions.get(fields.get("function", "total"))

            if function is None:
                return unsupported("function_not_recognized")

            row = self.records.get((city, function, year))

            if row is None:
                return unsupported("evidence_not_available")

            assert row["status"] in {"observed", "not_reported"}

            value = row[metric]

            if row["status"] == "observed":
                assert isinstance(value, str)
                assert Decimal(value).is_finite()
            else:
                assert value is None

            return {
                "status": row["status"],
                "value": value,
                "evidence_id": row["id"],
                "reason": None,
                "metric": metric,
                "evidence": row,
            }

        return unsupported("unsupported_query_structure")


def contract(result):
    return {field: result[field] for field in ("status", "value", "evidence_id")}


def validate_model_output(raw, result):
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return False

    return isinstance(parsed, dict) and parsed == contract(result)


def render_answer(result):
    if result["status"] == "unsupported":
        return (
            "Não posso responder com a base fiscal disponível. "
            f"Motivo: {result['reason']}."
        )

    row = result["evidence"]

    description = f"{row['capital']} — {row['function_label']} — {row['year']}"

    if result["status"] == "not_reported":
        return f"{description}: dado não reportado. Ausência não equivale a zero."

    metric = result["metric"]
    precision = 4 if metric == "expenditure_share_pct" else 2

    formatted = format(Decimal(result["value"]), f",.{precision}f").translate(
        str.maketrans(",.", ".,")
    )

    value = formatted + "%" if metric == "expenditure_share_pct" else "R$ " + formatted

    return f"{description}: {METRICS[metric]} = {value}."


def finalize(result, raw=None):
    if result["status"] == "unsupported":
        mode = "abstention"
    elif validate_model_output(raw, result):
        mode = "validated_model_output"
    else:
        mode = "deterministic_fallback"

    evidence = result["evidence"]

    return {
        **contract(result),
        "metric": result["metric"],
        "reason": result["reason"],
        "answer": render_answer(result),
        "response_mode": mode,
        "source": evidence["source"] if evidence else None,
    }
