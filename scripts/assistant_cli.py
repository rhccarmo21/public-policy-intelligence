"""Interactive fiscal assistant with optional local generation."""

import argparse
import json
import tempfile
from contextlib import ExitStack

from local_model_experiment import CORPUS, digest
from run_grounded_rag import generate, inference_server

from public_policy_intelligence.grounded import EvidenceGate, finalize

CORPUS_HASH = "38a2d481039568b34d3c38323739784661c7dc0546e0fd02ade36950ef22c884"


def load_gate():
    assert digest(CORPUS) == CORPUS_HASH

    documents = json.loads(CORPUS.read_text())

    assert len(documents) == 728

    return EvidenceGate(documents)


def query(gate, question, use_llm, stack, session):
    result = gate.resolve(question)

    if result["status"] == "unsupported":
        response = finalize(result)
        response["llm_invoked"] = False
        return response

    if not use_llm:
        response = finalize(result)
        response["response_mode"] = "deterministic_only"
        response["llm_invoked"] = False
        return response

    if "address" not in session:
        log = stack.enter_context(tempfile.TemporaryFile(mode="w+"))

        session["address"] = stack.enter_context(inference_server(log))

    try:
        raw = generate(session["address"], question, result)

        response = finalize(result, raw)

    except (OSError, ValueError, KeyError, TypeError) as exc:
        response = finalize(result)
        response["model_error"] = type(exc).__name__

    response["llm_invoked"] = True

    return response


def display(response, as_json):
    if as_json:
        print(
            json.dumps(
                response,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return

    print("\n" + response["answer"])

    print("Modo:", response["response_mode"])

    if response["source"]:
        print(
            "Evidência:",
            response["evidence_id"],
            "| Fontes: SICONFI e IBGE",
            "| Projeto:",
            response["source"]["research_commit"],
        )

    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--query")

    args = parser.parse_args()

    gate = load_gate()

    session = {}

    with ExitStack() as stack:
        if args.query is not None:
            response = query(gate, args.query, args.llm, stack, session)

            display(response, args.json)
            return

        print("PUBLIC POLICY INTELLIGENCE")
        print("26 capitais estaduais | Exercício de 2024")
        print("Modo:", "LLM local" if args.llm else "Determinístico")
        print("Digite sair para encerrar.")
        print()
        print("Exemplo:")
        print("Quanto Recife gastou em saúde por habitante em 2024?")
        print()

        while True:
            try:
                question = input("Pergunta: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if question.casefold() in {"sair", "exit", "quit"}:
                break

            if not question:
                continue

            response = query(gate, question, args.llm, stack, session)

            display(response, args.json)


if __name__ == "__main__":
    main()
