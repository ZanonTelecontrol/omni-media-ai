"""
Benchmark manual de desempenho para a feature de moderação de imagem.

Mede, com os serviços REAIS carregados (não mocks), os requisitos de
desempenho R1.9 (p95 de POST /extrairTextoImagem <= 3000 ms), R3.11
(SafetyService.classify() <= 1000 ms) e R5.12 (OcrService.extract_text()
<= 1500 ms).

Requisitos para executar este script:
  - Pesos do SafetyService baixados via huggingface_hub (primeira execução
    fará o download; execuções seguintes usam o cache local).
  - Binário `tesseract` instalado no sistema, com o traineddata do idioma
    configurado em OCR_LANGUAGE (padrão "por"): `apt install tesseract-ocr
    tesseract-ocr-por`.
  - Variáveis de ambiente/`.env` da aplicação configuradas normalmente.

Este script é de execução MANUAL no Hardware de Referência. Não faz parte da
suíte automatizada (pytest) e não é executado em CI: com mocks a medida não
significa nada, e com modelos reais 20 iterações já levam bastante tempo por
conta do carregamento dos modelos.

Uso:
    python scripts/benchmark_moderation.py
"""

from __future__ import annotations

import io
import math
import time

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

# Limites de referência dos requisitos de desempenho.
THRESHOLD_ROUTE_P95_MS = 3000.0
THRESHOLD_CLASSIFY_MS = 1000.0
THRESHOLD_EXTRACT_TEXT_MS = 1500.0

NUM_REQUESTS = 20
NUM_ISOLATED_RUNS = 5


def _make_sample_image_bytes() -> bytes:
    """Gera uma imagem JPEG válida e simples em memória, via PIL."""
    image = Image.new("RGB", (640, 480), color=(200, 200, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def _percentile_95(samples_ms: list[float]) -> float:
    """
    p95 por ordenação simples: ordena as amostras e usa o índice
    ceil(0.95 * n) - 1 (1-indexado -> 0-indexado). Sem dependência de
    biblioteca estatística, adequado para o N pequeno usado aqui.
    """
    ordered = sorted(samples_ms)
    n = len(ordered)
    index = math.ceil(0.95 * n) - 1
    index = min(max(index, 0), n - 1)
    return ordered[index]


def _verdict(value_ms: float, threshold_ms: float) -> str:
    return "PASS" if value_ms <= threshold_ms else "FAIL"


def _print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def benchmark_safety_classify(safety_service, image_bytes: bytes) -> list[float]:
    """Executa SafetyService.classify() isoladamente algumas vezes."""
    _print_header("SafetyService.classify() — execuções isoladas")
    timings_ms: list[float] = []
    for i in range(NUM_ISOLATED_RUNS):
        start = time.perf_counter()
        category, score = safety_service.classify(image_bytes)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings_ms.append(elapsed_ms)
        print(
            f"  run {i + 1}/{NUM_ISOLATED_RUNS}: {elapsed_ms:.1f} ms "
            f"(categoria={category!r}, score={score:.4f})"
        )
    return timings_ms


def benchmark_ocr_extract_text(ocr_service, image_path: str) -> list[float]:
    """Executa OcrService.extract_text() isoladamente algumas vezes."""
    _print_header("OcrService.extract_text() — execuções isoladas")
    timings_ms: list[float] = []
    for i in range(NUM_ISOLATED_RUNS):
        start = time.perf_counter()
        texto = ocr_service.extract_text(image_path)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings_ms.append(elapsed_ms)
        print(
            f"  run {i + 1}/{NUM_ISOLATED_RUNS}: {elapsed_ms:.1f} ms "
            f"({len(texto)} caracteres reconhecidos)"
        )
    return timings_ms


def benchmark_analisar_imagem_route(
    client: TestClient, image_bytes: bytes
) -> list[float]:
    """Envia NUM_REQUESTS requisições sequenciais a /extrairTextoImagem."""
    _print_header(f"POST /extrairTextoImagem — {NUM_REQUESTS} requisições sequenciais")
    timings_ms: list[float] = []
    for i in range(NUM_REQUESTS):
        files = {"image": ("benchmark.jpg", io.BytesIO(image_bytes), "image/jpeg")}
        start = time.perf_counter()
        response = client.post("/extrairTextoImagem", files=files)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings_ms.append(elapsed_ms)
        print(
            f"  request {i + 1:2d}/{NUM_REQUESTS}: {elapsed_ms:7.1f} ms "
            f"(status={response.status_code})"
        )
    return timings_ms


def main() -> None:
    image_bytes = _make_sample_image_bytes()

    print("Carregando a aplicação e os serviços reais (SafetyService, OcrService,")
    print("TranscriptionService, VisionService)... isso pode levar algum tempo na")
    print("primeira execução (download de pesos do SafetyService).")

    with TestClient(app) as client:
        safety_service = app.state.safety_service
        ocr_service = app.state.ocr_service

        # --- Medidas isoladas dos serviços ---
        classify_timings_ms = benchmark_safety_classify(safety_service, image_bytes)

        # extract_text() exige um caminho de arquivo real em disco.
        import tempfile
        from pathlib import Path

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name
        try:
            extract_text_timings_ms = benchmark_ocr_extract_text(
                ocr_service, tmp_path
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        # --- Medida da rota completa ---
        route_timings_ms = benchmark_analisar_imagem_route(client, image_bytes)

    # --- Relatório final ---
    route_p95_ms = _percentile_95(route_timings_ms)
    classify_p95_ms = _percentile_95(classify_timings_ms)
    extract_text_p95_ms = _percentile_95(extract_text_timings_ms)

    _print_header("Resultado")
    print(
        f"POST /extrairTextoImagem            p95 = {route_p95_ms:8.1f} ms  "
        f"(limite {THRESHOLD_ROUTE_P95_MS:.0f} ms)  "
        f"-> {_verdict(route_p95_ms, THRESHOLD_ROUTE_P95_MS)}  [R1.9]"
    )
    print(
        f"SafetyService.classify()        p95 = {classify_p95_ms:8.1f} ms  "
        f"(limite {THRESHOLD_CLASSIFY_MS:.0f} ms)  "
        f"-> {_verdict(classify_p95_ms, THRESHOLD_CLASSIFY_MS)}  [R3.11]"
    )
    print(
        f"OcrService.extract_text()       p95 = {extract_text_p95_ms:8.1f} ms  "
        f"(limite {THRESHOLD_EXTRACT_TEXT_MS:.0f} ms)  "
        f"-> {_verdict(extract_text_p95_ms, THRESHOLD_EXTRACT_TEXT_MS)}  [R5.12]"
    )
    print()


if __name__ == "__main__":
    main()
