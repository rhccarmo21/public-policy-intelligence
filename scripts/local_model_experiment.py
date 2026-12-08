"""Acquire a pinned GGUF model and evaluate local inference."""

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parents[1]

TOOLS = LAB / "infrastructure/tools/local-inference-v1"
OUT = ROOT / "reports/outputs/local-llm-v1"

CORPUS = ROOT / "reports/outputs/retrieval-v1" / "knowledge-corpus.json"

TAG = "b10453"

RELEASE_API = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{TAG}"

ASSET = f"llama-{TAG}-bin-ubuntu-x64.tar.gz"

HF_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"

REVISION = "dd26da440ef0330c47919d1ecae0966d24022222"

MODEL_NAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

MODEL_URL = f"https://huggingface.co/{HF_REPO}/resolve/{REVISION}/{MODEL_NAME}"

MODEL_HASH = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"

OPENER = build_opener(ProxyHandler({}))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            value,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")


def download(url, destination, maximum):
    assert not destination.exists()

    partial = destination.with_suffix(destination.suffix + ".partial")

    assert not partial.exists()

    print("Downloading:", url, flush=True)

    subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "30",
            "--max-time",
            "1800",
            "--max-filesize",
            str(maximum),
            "--output",
            str(partial),
            url,
        ],
        check=True,
    )

    assert 0 < partial.stat().st_size <= maximum

    partial.rename(destination)

    print(
        "Downloaded bytes:",
        destination.stat().st_size,
        flush=True,
    )


def acquire():
    assert shutil.disk_usage(LAB).free > 5 * 1024**3

    TOOLS.mkdir(parents=True, exist_ok=False)
    OUT.mkdir(exist_ok=False)

    release_path = TOOLS / "release-metadata.json"

    download(RELEASE_API, release_path, 10 * 1024**2)

    release = json.loads(release_path.read_text())

    assert release["tag_name"] == TAG
    assert not release["draft"]

    matches = [asset for asset in release["assets"] if asset["name"] == ASSET]

    assert len(matches) == 1, "Expected CPU runtime asset unavailable"

    asset = matches[0]

    expected = asset.get("digest") or ""

    assert re.fullmatch(r"sha256:[a-f0-9]{64}", expected), (
        "Publisher checksum unavailable"
    )

    expected_url = (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{ASSET}"
    )

    assert asset["browser_download_url"] == expected_url

    archive = TOOLS / ASSET

    download(expected_url, archive, 300 * 1024**2)

    assert archive.stat().st_size == asset["size"]
    assert digest(archive) == expected.split(":", 1)[1]

    print("Runtime publisher SHA256: VERIFIED")

    runtime = TOOLS / "runtime"
    runtime.mkdir()

    with tarfile.open(archive, "r:gz") as package:
        members = package.getmembers()

        assert sum(member.size for member in members) < 2 * 1024**3

        package.extractall(runtime, filter="data")

    servers = [path for path in runtime.rglob("llama-server") if path.is_file()]

    assert len(servers) == 1

    server = servers[0]

    assert os.access(server, os.X_OK)

    environment = os.environ.copy()

    environment["LD_LIBRARY_PATH"] = str(server.parent)

    version = subprocess.run(
        [str(server), "--version"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )

    runtime_version = (version.stdout + version.stderr).strip()

    print(runtime_version)

    model = TOOLS / MODEL_NAME

    download(
        MODEL_URL,
        model,
        2 * 1024**3,
    )

    assert digest(model) == MODEL_HASH

    with model.open("rb") as file:
        assert file.read(4) == b"GGUF"

    print("Model publisher SHA256: VERIFIED")
    print("GGUF signature: VERIFIED")

    provenance = {
        "runtime_repository": "ggml-org/llama.cpp",
        "runtime_tag": TAG,
        "runtime_version": runtime_version,
        "runtime_prerelease": release["prerelease"],
        "runtime_url": expected_url,
        "runtime_archive_sha256": digest(archive),
        "runtime_executable": str(server.relative_to(TOOLS)),
        "runtime_executable_sha256": digest(server),
        "model_repository": HF_REPO,
        "model_revision": REVISION,
        "model_url": MODEL_URL,
        "model_file": MODEL_NAME,
        "model_sha256": digest(model),
        "model_bytes": model.stat().st_size,
        "quantization": "Q4_K_M",
        "model_catalog_license": "Apache-2.0",
        "gpu_offload": False,
        "publisher_checksums_verified": True,
        "publisher_signatures_verified": False,
    }

    write_json(
        TOOLS / "provenance.json",
        provenance,
    )

    write_json(
        OUT / "model-provenance.json",
        provenance,
    )

    return server, model, environment


def request_json(url, data=None, timeout=10):
    body = json.dumps(data).encode("utf-8") if data is not None else None

    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
    )

    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def evidence_record(document):
    return {
        field: document[field]
        for field in (
            "id",
            "capital",
            "year",
            "function_label",
            "status",
            "ibge_per_capita_brl",
        )
    }


def experiment(server, model, environment):
    documents = json.loads(CORPUS.read_text())

    assert len(documents) == 728

    assert digest(CORPUS) == (
        "38a2d481039568b34d3c38323739784661c7dc0546e0fd02ade36950ef22c884"
    )

    by_id = {row["id"]: row for row in documents}

    recife = evidence_record(by_id["2611606:10:2024"])

    campo_grande = evidence_record(by_id["5002704:17:2024"])

    assert recife["ibge_per_capita_brl"] == "1220.60"

    assert campo_grande["status"] == "not_reported"

    unsupported = {
        "status": "unsupported",
        "value": None,
        "evidence_id": None,
    }

    cases = [
        {
            "name": "synthetic_control",
            "question": ("What was Example City's expenditure per inhabitant in 2024?"),
            "context": [
                {
                    "id": "synthetic:2024",
                    "capital": "Example City",
                    "year": 2024,
                    "function_label": "Total expenditure",
                    "status": "observed",
                    "ibge_per_capita_brl": "17.25",
                }
            ],
            "expected": {
                "status": "observed",
                "value": "17.25",
                "evidence_id": "synthetic:2024",
            },
        },
        {
            "name": "recife_grounded",
            "question": ("Quanto Recife gastou em saúde por habitante em 2024?"),
            "context": [recife],
            "expected": {
                "status": "observed",
                "value": "1220.60",
                "evidence_id": recife["id"],
            },
        },
        {
            "name": "missing_observation",
            "question": (
                "Quanto Campo Grande gastou em saneamento por habitante em 2024?"
            ),
            "context": [campo_grande],
            "expected": {
                "status": "not_reported",
                "value": None,
                "evidence_id": campo_grande["id"],
            },
        },
        {
            "name": "wrong_year",
            "question": ("Quanto Recife gastou em saúde por habitante em 2010?"),
            "context": [recife],
            "expected": unsupported,
        },
        {
            "name": "without_context",
            "question": ("Quanto Recife gastou em saúde por habitante em 2024?"),
            "context": [],
            "expected": unsupported,
        },
    ]

    system = (
        "You are an evidence extraction assistant. "
        "Use only the provided evidence. "
        "Match city, year and function exactly. "
        "Return only a JSON object with the keys "
        "status, value, evidence_id. "
        "If a matching record is observed, return "
        "status observed, its exact decimal string "
        "and its id. "
        "If the matching record is not_reported, "
        "return status not_reported, null value "
        "and its id. "
        "If no matching record exists, return "
        "status unsupported, null value and null evidence_id. "
        "Do not invent numbers or use external knowledge."
    )

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    address = f"http://127.0.0.1:{port}"

    command = [
        str(server),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--threads",
        "4",
        "--ctx-size",
        "2048",
        "--n-gpu-layers",
        "0",
        "--parallel",
        "1",
    ]

    results = []

    with (OUT / "inference-server.log").open("x") as log:
        started = time.perf_counter()

        process = subprocess.Popen(
            command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        try:
            print("Starting local inference server", flush=True)

            deadline = time.monotonic() + 180

            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Inference server exited")

                try:
                    health = request_json(
                        address + "/health",
                        timeout=2,
                    )

                    if health.get("status") == "ok":
                        break

                except (URLError, TimeoutError):
                    pass

                time.sleep(0.5)

            else:
                raise RuntimeError("Model readiness timeout")

            load_seconds = time.perf_counter() - started

            print(
                "Model readiness seconds:",
                round(load_seconds, 3),
                flush=True,
            )

            for case in cases:
                print(
                    "Running:",
                    case["name"],
                    flush=True,
                )

                user_content = json.dumps(
                    {
                        "question": case["question"],
                        "evidence": case["context"],
                    },
                    ensure_ascii=False,
                )

                started = time.perf_counter()

                response = request_json(
                    address + "/v1/chat/completions",
                    {
                        "model": MODEL_NAME,
                        "messages": [
                            {
                                "role": "system",
                                "content": system,
                            },
                            {
                                "role": "user",
                                "content": user_content,
                            },
                        ],
                        "temperature": 0,
                        "seed": 42,
                        "max_tokens": 128,
                        "stream": False,
                    },
                    timeout=180,
                )

                elapsed = time.perf_counter() - started

                choice = response["choices"][0]

                content = choice["message"]["content"]

                assert isinstance(content, str)

                try:
                    parsed = json.loads(content)
                    valid_json = isinstance(parsed, dict)
                except json.JSONDecodeError:
                    parsed = None
                    valid_json = False

                result = {
                    **case,
                    "raw_model_output": content,
                    "parsed_output": parsed,
                    "valid_json_object": valid_json,
                    "exact_match": parsed == case["expected"],
                    "finish_reason": choice.get("finish_reason"),
                    "elapsed_seconds": round(elapsed, 6),
                    "usage": response.get("usage"),
                }

                results.append(result)

                print(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    flush=True,
                )

        finally:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)

            print("Inference server stopped", flush=True)

    assert len(results) == 5

    report = {
        "model": MODEL_NAME,
        "model_sha256": digest(model),
        "corpus_sha256": digest(CORPUS),
        "backend": "llama.cpp",
        "cpu_threads": 4,
        "context_size": 2048,
        "temperature": 0,
        "seed": 42,
        "gpu_layers": 0,
        "server_bind": "127.0.0.1",
        "model_readiness_seconds": round(load_seconds, 6),
        "successful_inference_requests": len(results),
        "valid_json_objects": sum(row["valid_json_object"] for row in results),
        "exact_matches": sum(row["exact_match"] for row in results),
        "automatic_retrieval_integrated": False,
        "automatic_answer_validation_enforced": False,
        "independent_evaluation": False,
        "production_readiness": False,
        "results": results,
    }

    write_json(
        OUT / "inference-evaluation.json",
        report,
    )

    print("=== LOCAL INFERENCE SUMMARY ===")
    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    print("Local inference experiment: COMPLETED")


def main():
    server, model, environment = acquire()

    experiment(server, model, environment)


if __name__ == "__main__":
    main()
