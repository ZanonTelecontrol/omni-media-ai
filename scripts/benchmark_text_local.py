"""Benchmark reproduzível do TextService local em processos isolados.

Exemplo:
  .venv/bin/python scripts/benchmark_text_local.py --threads 4 6 8 \
      --dtypes bfloat16 float32 --runs 2 --warmups 1

Cada combinação é executada em subprocesso porque threads do PyTorch são globais.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLES = {
    "pequeno": "Cliente solicita cancelamento do pedido 12345.",
    "medio": (
        "Cliente Maria Souza informa que comprou o pedido 12345 em 10/08/2026, "
        "no valor de R$ 299,90. O produto chegou com defeito e ela solicita "
        "cancelamento, estorno no cartão final 1234 e confirmação por e-mail."
    ),
    "ocr_nf": (
        "DANFE - Documento Auxiliar da Nota Fiscal Eletrônica. Emitente: Loja Exemplo "
        "S.A., CNPJ 12.345.678/0001-90. NF-e 123456 série 3. Data de emissão "
        "18/08/2026. Destinatário: Cliente Teste, CPF 123.456.789-00. Valor total: "
        "R$ 1.249,90. Natureza da operação: Venda de mercadoria."
    ),
}


@dataclass
class Measurement:
    sample: str
    input_tokens: int
    output_tokens: int
    elapsed_ms: float
    tokens_per_second: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--threads", nargs="+", type=int, default=[4, 6, 8])
    parser.add_argument("--dtypes", nargs="+", choices=["float32", "bfloat16"], default=["float32"])
    parser.add_argument("--model", default=os.getenv("TEXT_MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=1)
    return parser.parse_args()


def percentile_95(values: list[float]) -> float:
    return sorted(values)[max(0, round(0.95 * len(values)) - 1)]


def run_child(args: argparse.Namespace) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    os.environ.update(
        {
            "TEXT_BACKEND": "local",
            "TEXT_LOCAL_RUNTIME": "transformers",
            "TEXT_MODEL_NAME": args.model,
            "TEXT_LOCAL_DTYPE": args.dtypes[0],
            "TEXT_NUM_THREADS": str(args.threads[0]),
            "TEXT_NUM_INTEROP_THREADS": "1",
            "TEXT_MAX_NEW_TOKENS": str(args.max_new_tokens),
        }
    )
    from app.services.text_service import TextService

    cold_started = time.perf_counter()
    service = TextService()
    service.load_model()
    cold_start_ms = (time.perf_counter() - cold_started) * 1000

    for _ in range(args.warmups):
        service.interpret(SAMPLES["pequeno"], max_tokens=args.max_new_tokens)

    measurements: list[Measurement] = []
    for _ in range(args.runs):
        for name, text in SAMPLES.items():
            input_tokens = len(service._tokenizer(text, return_tensors="pt")["input_ids"][0])
            started = time.perf_counter()
            result = service.interpret(text, max_tokens=args.max_new_tokens)
            elapsed_ms = (time.perf_counter() - started) * 1000
            output_tokens = len(service._tokenizer(result, return_tensors="pt")["input_ids"][0])
            measurements.append(
                Measurement(
                    sample=name,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    elapsed_ms=elapsed_ms,
                    tokens_per_second=(output_tokens / (elapsed_ms / 1000)) if elapsed_ms else 0.0,
                )
            )

    print(
        json.dumps(
            {
                "model": args.model,
                "runtime": "transformers",
                "dtype": args.dtypes[0],
                "threads": args.threads[0],
                "interop_threads": 1,
                "max_new_tokens": args.max_new_tokens,
                "cold_start_ms": round(cold_start_ms, 1),
                "measurements": [asdict(item) for item in measurements],
            }
        )
    )


def run_matrix(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[1]
    for dtype in args.dtypes:
        for threads in args.threads:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                "--threads", str(threads),
                "--dtypes", dtype,
                "--model", args.model,
                "--max-new-tokens", str(args.max_new_tokens),
                "--runs", str(args.runs),
                "--warmups", str(args.warmups),
            ]
            completed = subprocess.run(command, cwd=root, check=True, text=True, capture_output=True)
            payload = json.loads(completed.stdout.splitlines()[-1])
            print("\n" + "-" * 72)
            print(f"Modelo: {payload['model']} | runtime: transformers | dtype: {dtype} | threads: {threads}")
            print(f"Cold start: {payload['cold_start_ms']:.1f} ms | max_new_tokens: {payload['max_new_tokens']}")
            for sample in SAMPLES:
                values = [item for item in payload["measurements"] if item["sample"] == sample]
                elapsed = [item["elapsed_ms"] for item in values]
                speed = [item["tokens_per_second"] for item in values]
                first = values[0]
                print(f"{sample:8s} input={first['input_tokens']:3d} output={first['output_tokens']:3d} p50={statistics.median(elapsed):8.1f}ms p95={percentile_95(elapsed):8.1f}ms tokens/s={statistics.mean(speed):.2f}")


if __name__ == "__main__":
    arguments = parse_args()
    run_child(arguments) if arguments.child else run_matrix(arguments)
