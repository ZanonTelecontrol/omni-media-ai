import logging
from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app.utils.error_handlers import MSG_IMAGE_ERROR, MSG_IMAGE_INVALID
from app.utils.image_upload_handler import validate_image_extension, validate_magic_bytes
from app.utils.safety_gate import GateStatus, gate_failure_response, run_safety_gate, sensitive_response
from app.utils.upload_handler import read_and_validate_size, remove_temp_file, save_temp_file

logger = logging.getLogger(__name__)
router = APIRouter()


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
) -> JSONResponse:
    """
    POST /descreverImagem

    Recebe arquivo de imagem, executa o Gate de Segurança e, se a imagem for
    segura, gera a descrição textual pelo VisionService existente.

    Returns:
        200: {"success": true, "sensivel": false, "descricao": ...}
        200: {"success": true, "sensivel": true, "categoria": ..., "score": ...}
        400: {"success": false, "error": "Arquivo inválido."}
        500: {"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."}
        503: {"success": false, "sensivel": true, "error": MSG_SAFETY_UNVERIFIED}
        507: {"success": false, "sensivel": false, "error": "Erro ao analisar a imagem."}
    """
    temp_path: Path | None = None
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

        vision_service = request.app.state.vision_service
        descricao = vision_service.describe(str(temp_path))

        if not descricao.strip():
            logger.error("VisionService retornou descrição vazia")
            return _processing_error_response(500)

        return JSONResponse(
            content={"success": True, "sensivel": False, "descricao": descricao}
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
