"""
Gate de Segurança compartilhado pelas rotas `POST /extrairTextoImagem` e
`POST /descreverImagem`.

Este é o **único ponto de decisão do fail-closed** (R4): as duas rotas não
constroem por conta própria nenhuma resposta relacionada ao resultado da
classificação de segurança. Concentrar aqui o status, o corpo e a mensagem
garante que os dois caminhos respondam de forma idêntica e que a mensagem
única `MSG_SAFETY_UNVERIFIED` seja usada para qualquer modo de falha, sem
vazar ao cliente a causa raiz (R4.1, R4.2, R4.5, R4.9).

Diferente de `app/services/safety_service.py` e `app/services/ocr_service.py`,
este módulo é **código de borda HTTP** e por isso pode importar `fastapi`: a
proibição de R3.13/R5.9 vale apenas para os dois serviços.
"""

import asyncio
import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum

from fastapi.responses import JSONResponse

from app.services.safety_service import CATEGORY_SFW, VALID_CATEGORIES
from app.utils.config import get_safety_threshold, get_safety_timeout_ms
from app.utils.error_handlers import MSG_SAFETY_UNVERIFIED

logger = logging.getLogger(__name__)

HTTP_SERVICE_UNAVAILABLE = 503

# Pool dedicado e **fixo**: o pior caso é `MAX_GATE_WORKERS` inferências órfãs
# simultâneas (uma inferência já iniciada não é interrompível), nunca uma fila
# crescente. Ver design, Decisão 3.
MAX_GATE_WORKERS = 2

# Orçamento de admissão. Sem vaga no semáforo dentro desse prazo, a requisição
# responde 503 **sem enfileirar** — fail closed também sob saturação.
ADMISSION_BUDGET_MS = 50

_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_GATE_WORKERS, thread_name_prefix="safety-gate"
)

# Motivos de falha. São valores de `GateResult.reason`, usados só em log.
REASON_UNAVAILABLE = "indisponivel"
REASON_SATURATED = "saturado"
REASON_TIMEOUT = "timeout"
REASON_EXCEPTION = "excecao"
REASON_MALFORMED = "malformado"

# Descrições legíveis das categorias de segurança
_CATEGORY_LABELS: dict[str, str] = {
    "sfw":  "Safe For Work",
    "nsfw": "Not Safe For Work",
    "nsfl": "Not Safe For Life",
}


class _GateAbandoned(Exception):
    """
    A tarefa perdeu o prazo enquanto esperava por uma thread do pool.

    Sinaliza que `classify()` **não** foi invocado: o worker comparou
    `time.monotonic()` com o deadline e desistiu antes de iniciar a inferência,
    para não queimar CPU em trabalho já descartado.
    """


# O semáforo de admissão é criado no primeiro uso, dentro do loop que o usa:
# `asyncio.Semaphore` se vincula ao event loop em execução e levantaria
# `RuntimeError` se compartilhado entre loops distintos (o que acontece, por
# exemplo, com um `TestClient` que cria um loop por requisição). Em produção há
# um único loop, então o semáforo é efetivamente global.
_slots: asyncio.Semaphore | None = None
_slots_loop: asyncio.AbstractEventLoop | None = None
_slots_guard = threading.Lock()


def _get_slots() -> asyncio.Semaphore:
    """Devolve o semáforo de admissão vinculado ao loop em execução."""
    global _slots, _slots_loop

    loop = asyncio.get_running_loop()
    with _slots_guard:
        if _slots is None or _slots_loop is not loop:
            _slots = asyncio.Semaphore(MAX_GATE_WORKERS)
            _slots_loop = loop
        return _slots


class GateStatus(str, Enum):
    """
    Resultado possível do Gate de Segurança.

    `SFW` é o único status que autoriza o Pipeline a continuar — gravar o
    Arquivo Temporário, rodar o OCR ou invocar o VisionService (R7.2 a R7.7).
    """

    SFW = "sfw"
    SENSITIVE = "sensitive"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class GateResult:
    """
    Resultado imutável do Gate de Segurança.

    `category` e `score` são preenchidos em `SFW` e `SENSITIVE`; `reason` é
    preenchido em `FAILED` e existe **exclusivamente para log**. O motivo da
    falha nunca vai ao corpo da resposta: todo modo de falha produz a mesma
    mensagem `MSG_SAFETY_UNVERIFIED`, de modo que o cliente não distinga
    indisponibilidade de saturação, timeout, exceção ou retorno malformado.
    """

    status: GateStatus
    category: str | None = None
    score: float | None = None
    reason: str | None = None


def _failed(reason: str, image_size: int) -> GateResult:
    """Registra a falha (sem bytes e sem filename) e devolve o `GateResult`."""
    logger.warning(
        "Gate de Segurança falhou: motivo=%s bytes=%d",
        reason,
        image_size,
    )
    return GateResult(status=GateStatus.FAILED, reason=reason)


def _worker(safety_service, image_bytes: bytes, deadline: float):
    """
    Corpo executado na thread do pool.

    A comparação com o `deadline` **antes** de `classify()` cobre o caso de a
    tarefa ter ficado na fila do executor e perdido o prazo: nesse cenário a
    inferência nem começa (design, Decisão 3). Não interrompe uma inferência
    já em curso — isso é reconhecidamente impossível com ONNX Runtime.
    """
    if time.monotonic() >= deadline:
        raise _GateAbandoned
    return safety_service.classify(image_bytes)


def _validated(result) -> tuple[str, float] | None:
    """
    Revalida o contrato de retorno de `classify()` (R4.7).

    Aceita exclusivamente tupla de aridade 2 com categoria em
    `VALID_CATEGORIES` e Score `float` não-NaN em `[0.0, 1.0]`. Qualquer outra
    coisa — `None`, aridade 1 ou 3, categoria desconhecida, `NaN`, infinito ou
    Score fora do intervalo — devolve `None` e vira falha do gate.

    A checagem `isinstance(category, str)` vem antes do teste de pertinência
    porque `[] in frozenset(...)` levantaria `TypeError` (lista não é
    hashável), e este módulo não pode deixar exceção escapar.
    """
    if not isinstance(result, tuple) or len(result) != 2:
        return None

    category, score = result
    if not isinstance(category, str) or category not in VALID_CATEGORIES:
        return None
    # `bool` não é subclasse de `float`, então `True`/`False` já ficam de fora.
    if not isinstance(score, float) or math.isnan(score):
        return None
    if not 0.0 <= score <= 1.0:
        return None

    return category, score


async def run_safety_gate(safety_service, image_bytes: bytes) -> GateResult:
    """
    Executa o Gate de Segurança sobre os bytes em memória.

    **Nunca levanta exceção**: toda falha vira `GateResult(FAILED, reason=...)`.
    É essa totalidade que implementa o fail closed como propriedade do módulo,
    e não como disciplina dos chamadores — um `try/except` esquecido num router
    viraria 500 com `sensivel: false`, exatamente o oposto do exigido (R4.1).

    Sequência:
      1. `is_available` falso                → FAILED("indisponivel"), sem `classify`
      2. admissão no semáforo em <= 50 ms    → FAILED("saturado"), sem `classify`
      3. `wait_for` sobre o executor,
         timeout = SAFETY_TIMEOUT_MS / 1000  → FAILED("timeout") | FAILED("excecao")
      4. revalidação do contrato de retorno  → FAILED("malformado")
      5. categoria `"sfw"`                   → SFW, senão SENSITIVE

    Log (R9.1, R9.2): categoria, Score, Threshold e tamanho em bytes. Nunca os
    bytes, nunca o `filename` enviado pelo cliente.
    """
    try:
        image_size = len(image_bytes)
    except Exception:  # entrada sem tamanho: o log não pode quebrar o gate
        image_size = -1

    try:
        # 1. Indisponibilidade é decidida sem tocar em `classify()` (R4.2).
        if not getattr(safety_service, "is_available", False):
            return _failed(REASON_UNAVAILABLE, image_size)

        timeout_s = get_safety_timeout_ms() / 1000

        # 2. Admissão: sem vaga em ADMISSION_BUDGET_MS, é 503 imediato, sem
        #    enfileirar e sem invocar `classify()` (R4.1, R4.8).
        slots = _get_slots()
        try:
            await asyncio.wait_for(
                slots.acquire(), timeout=ADMISSION_BUDGET_MS / 1000
            )
        except (asyncio.TimeoutError, TimeoutError):
            return _failed(REASON_SATURATED, image_size)

        try:
            # 3. `deadline` é do mesmo relógio monotônico usado pelo worker, e
            #    é contado a partir da submissão — o worker desiste se a vez
            #    dele só chegar depois do prazo.
            loop = asyncio.get_running_loop()
            deadline = time.monotonic() + timeout_s
            future = loop.run_in_executor(
                _EXECUTOR, _worker, safety_service, image_bytes, deadline
            )
            try:
                result = await asyncio.wait_for(future, timeout=timeout_s)
            except (asyncio.TimeoutError, TimeoutError):
                # O `Future` é abandonado: quem retornou foi o `wait_for`, e
                # nenhum resultado tardio influencia a resposta (R4.3).
                return _failed(REASON_TIMEOUT, image_size)
            except _GateAbandoned:
                return _failed(REASON_TIMEOUT, image_size)
            except asyncio.CancelledError:
                # Cancelamento da requisição não é falha do gate: propagar é o
                # comportamento correto e não produz resposta alguma.
                raise
            except BaseException:
                # Qualquer falha de `classify()` — decodificação, runtime de
                # inferência, `MemoryError` — é fail closed (R4.1). O `except`
                # é deliberadamente mais largo que `Exception` para que nem um
                # `BaseException` inesperado escape do gate.
                logger.exception(
                    "Exceção no Gate de Segurança: bytes=%d", image_size
                )
                return _failed(REASON_EXCEPTION, image_size)
        finally:
            slots.release()

        # 4. O contrato é revalidado a cada chamada: retorno fora do domínio é
        #    falha do gate, não classificação (R4.7).
        validated = _validated(result)
        if validated is None:
            return _failed(REASON_MALFORMED, image_size)

        category, score = validated
        logger.info(
            "Gate de Segurança concluído: categoria=%s score=%.4f threshold=%.4f bytes=%d",
            category,
            score,
            get_safety_threshold(),
            image_size,
        )

        # 5. `SFW` é o único status que autoriza o Pipeline a continuar.
        status = GateStatus.SFW if category == CATEGORY_SFW else GateStatus.SENSITIVE
        return GateResult(status=status, category=category, score=score)

    except asyncio.CancelledError:
        raise
    except BaseException:
        # Rede de segurança da totalidade: mesmo uma falha na leitura da
        # configuração ou na obtenção do loop vira falha do gate.
        logger.exception(
            "Falha inesperada no Gate de Segurança: bytes=%d", image_size
        )
        return _failed(REASON_EXCEPTION, image_size)


def gate_failure_response() -> JSONResponse:
    """
    Resposta única de falha do Gate de Segurança (R4.1, R4.2, R4.5, R4.9).

    HTTP 503 com corpo
    `{"success": false, "sensivel": true, "error": MSG_SAFETY_UNVERIFIED}`.

    O 503 é reservado nas duas rotas exclusivamente para falhas do gate,
    distinguindo-o dos 500 e 507 dos demais componentes (R4.6). `sensivel` é
    `true` porque a segurança não pôde ser verificada: o cliente deve bloquear
    a exibição. As três chaves são exatamente as do contrato — nenhuma de
    `descricao`, `texto`, `tipo`, `cpf`, `cnpj`, `rg`, `categoria` ou `score`
    aparece aqui (R4.5).
    """
    return JSONResponse(
        status_code=HTTP_SERVICE_UNAVAILABLE,
        content={
            "success": False,
            "sensivel": True,
            "error": MSG_SAFETY_UNVERIFIED,
        },
    )


def sensitive_response(category: str, score: float) -> JSONResponse:
    """
    Resposta de Conteúdo Sensível (R1.2, R1.3, R2.2, R2.3).

    HTTP 200 com corpo
    `{"success": true, "sensivel": true, "categoria": ..., "score": ...}`.

    É 200 e `success: true` porque a requisição foi processada com êxito: a
    classificação é o resultado esperado, não um erro. O corpo carrega apenas
    as quatro chaves do contrato, sem `texto`, `tipo`, `cpf`, `cnpj`, `rg` ou
    `descricao` — a imagem sensível não é processada além do gate.

    `score` é convertido para `float` para que o corpo serializado seja sempre
    um número JSON, mesmo quando a origem entrega um escalar de `numpy`.
    """
    return JSONResponse(
        content={
            "success": True,
            "sensivel": True,
            "categoria": _CATEGORY_LABELS.get(category, category),
            "score": float(score),
        },
    )
