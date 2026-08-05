import json
import logging
import time
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from app.utils.error_handlers import MSG_IMAGE_ERROR, MSG_IMAGE_INVALID
from app.utils.image_upload_handler import validate_image_extension, validate_magic_bytes
from app.utils.safety_gate import GateStatus, gate_failure_response, run_safety_gate, sensitive_response
from app.utils.upload_handler import read_and_validate_size, remove_temp_file, save_temp_file

logger = logging.getLogger(__name__)
router = APIRouter()


def _ms(t0: float) -> int:
    """Milissegundos desde t0."""
    return int((time.monotonic() - t0) * 1000)


def _invalid_file_response() -> JSONResponse:
    """400 sem a chave `sensivel` (R2.5)."""
    return JSONResponse(
        status_code=400,
        content={"success": False, "error": MSG_IMAGE_INVALID},
    )


def _processing_error_response(status_code: int) -> JSONResponse:
    """507/500 com `sensivel: false` (R2.6, R2.7, R2.12, R10.6)."""
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR},
    )


@router.post("/descreverImagem")
async def descrever_imagem(
    request: Request,
    image: UploadFile | None = File(default=None),
    tasks: Annotated[str | None, Form()] = None,
    detalhado: Annotated[str | None, Form()] = None,
    max_image_size: Annotated[int | None, Form()] = None,
    max_tokens: Annotated[int | None, Form()] = None,
) -> JSONResponse:
    """
    POST /descreverImagem

    Parâmetros (multipart/form-data):
      - image: arquivo de imagem (jpg, jpeg, png, webp, máx 100 MB)
      - tasks: JSON string com lista de campos a analisar, ex: ["produtos","danos"]
               Campos disponíveis: objetos, pessoas, produtos, marcas, acoes, danos, textos
               Se omitido, retorna descrição completa em texto.
      - detalhado: "true" (padrão) extrai os dados completos de cada campo.
                   "false" retorna apenas true/false indicando se o campo existe na imagem.
                   Ignorado quando tasks não é fornecido.
      - max_image_size: resolução máxima da imagem antes de enviar ao modelo (px).
                        Sobrescreve VISION_MAX_IMAGE_SIZE do .env para esta requisição.
      - max_tokens: número máximo de tokens gerados na resposta.
                    Sobrescreve VISION_MAX_NEW_TOKENS do .env para esta requisição.

    Returns:
        200: {"success": true, "sensivel": false, "resultado": {...}}
        200: {"success": true, "sensivel": true, "categoria": ..., "score": ...}
        400: {"success": false, "error": "Arquivo inválido."}
        500: {"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."}
        503: {"success": false, "sensivel": true, "error": MSG_SAFETY_UNVERIFIED}
        507: {"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."}
    """
    # Parseia o campo tasks (JSON string) → lista de strings
    task_list: list[str] | None = None
    if tasks:
        try:
            parsed = json.loads(tasks)
            if isinstance(parsed, list):
                task_list = [str(t) for t in parsed]
        except (json.JSONDecodeError, TypeError):
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Campo 'tasks' deve ser um JSON array, ex: [\"produtos\",\"danos\"]"},
            )

    # Parseia o campo detalhado: aceita "false"/"0"/"no" como False, qualquer outro valor como True
    _detalhado = detalhado is None or detalhado.strip().lower() not in ("false", "0", "no")
    temp_path: Path | None = None
    t0 = time.monotonic()
    logger.info("[T0] request recebida")
    try:
        # --- Validation phase (no disk writes, no gate) ---
        # Ordem: extensão → tamanho (única leitura do UploadFile) → magic bytes.
        try:
            ext = validate_image_extension(image.filename if image else None)
            content = await read_and_validate_size(image)
            validate_magic_bytes(content)
        except ValueError as exc:
            logger.warning("Validação de imagem falhou: %s", exc)
            return _invalid_file_response()

        logger.info("[T1] download/leitura concluídos: %dms | tamanho=%d bytes", _ms(t0), len(content))

        # --- Gate de Segurança (R2.1, R2.9, R7.1 etapa 4) ---
        safety_service = request.app.state.safety_service
        gate = await run_safety_gate(safety_service, content)

        if gate.status is GateStatus.FAILED:
            return gate_failure_response()
        if gate.status is GateStatus.SENSITIVE:
            return sensitive_response(gate.category, gate.score)

        # --- Gate concluído com SFW: prossegue o Pipeline ---
        try:
            temp_path = save_temp_file(content, ext)
        except OSError as exc:
            logger.exception("Falha de escrita em disco: %s", exc)
            return _processing_error_response(507)

        logger.info("[T2] arquivo temporário salvo: %dms | path=%s", _ms(t0), temp_path)

        vision_service = request.app.state.vision_service
        resposta_bruta = vision_service.describe(
            str(temp_path),
            task_list,
            detalhado=_detalhado,
            max_image_size=max_image_size,
            max_tokens=max_tokens,
        )

        logger.info("[T7] resposta do modelo recebida e parseada: %dms", _ms(t0))

        if not resposta_bruta.strip():
            logger.error("VisionService retornou resposta vazia")
            return _processing_error_response(500)

        # Tenta parsear como JSON; se falhar:
        # - com tasks: retorna 500 (o modelo deveria ter gerado JSON estruturado)
        # - sem tasks: devolve o texto bruto (resposta descritiva é esperada)
        try:
            texto_limpo = resposta_bruta.strip()
            # Remove blocos de código que o modelo pode inserir:
            # ```json ... ```, ``` ... ```, ou apenas ``` no início
            if texto_limpo.startswith("```"):
                # Remove a linha de abertura (ex: "```json" ou "```")
                texto_limpo = texto_limpo.split("\n", 1)[-1]
                # Remove o fechamento ``` no final, se presente
                if "```" in texto_limpo:
                    texto_limpo = texto_limpo.rsplit("```", 1)[0]
                texto_limpo = texto_limpo.strip()
            resultado = json.loads(texto_limpo)
        except (json.JSONDecodeError, ValueError):
            logger.warning("Resposta do modelo não é JSON válido, retornando como texto bruto")
            resultado = resposta_bruta

        logger.info("[T8] retorno ao cliente: %dms", _ms(t0))

        return JSONResponse(
            content={"success": True, "sensivel": False, "resultado": resultado}
        )

    except Exception:
        logger.exception("Falha no processamento pós-gate")
        return _processing_error_response(500)

    finally:
        # Sempre remove o Arquivo Temporário, se algum foi criado.
        remove_temp_file(temp_path)
        # A guarda `temp_path is not None` é essencial: sem ela, um 503 do
        # gate (que nunca cria arquivo) poderia ser sobrescrito por 500,
        # violando "exatamente uma resposta com código 503" (R4.9, R10.6).
        if temp_path is not None and Path(temp_path).exists():
            logger.error("Arquivo temporário não removido: %s", temp_path)
            return _processing_error_response(500)
