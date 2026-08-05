import logging
from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app.utils.document_extractor import extract_documents
from app.utils.error_handlers import MSG_IMAGE_ERROR, MSG_IMAGE_INVALID
from app.utils.image_type import classify_image_type
from app.utils.image_upload_handler import validate_image_extension, validate_magic_bytes
from app.utils.config import get_ocr_document_min_chars
from app.utils.safety_gate import GateStatus, gate_failure_response, run_safety_gate, sensitive_response
from app.utils.upload_handler import read_and_validate_size, remove_temp_file, save_temp_file

logger = logging.getLogger(__name__)
router = APIRouter()


def _invalid_file_response() -> JSONResponse:
    """400 sem a chave `sensivel` (R1.5)."""
    return JSONResponse(
        status_code=400,
        content={"success": False, "error": MSG_IMAGE_INVALID},
    )


def _processing_error_response(status_code: int) -> JSONResponse:
    """507/500 com `sensivel: false` (R1.6, R1.7, R6.11, R10.6)."""
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR},
    )


@router.post("/extrairTextoImagem")
async def extrair_texto_imagem(
    request: Request,
    image: UploadFile | None = File(default=None),
) -> JSONResponse:
    """
    POST /extrairTextoImagem

    Recebe arquivo de imagem, executa o Gate de Segurança e, se a imagem for
    segura, executa OCR, classifica o Tipo de Imagem e extrai CPF/CNPJ/RG.

    Returns:
        200: {"success": true, "sensivel": false, "tipo": ..., "texto": ...,
              "cpf": [...], "cnpj": [...], "rg": [...]}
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

        # --- Gate de Segurança (R1.1, R7.1 etapa 4) ---
        safety_service = request.app.state.safety_service
        gate = await run_safety_gate(safety_service, content)

        if gate.status is GateStatus.FAILED:
            return gate_failure_response()
        if gate.status is GateStatus.SENSITIVE:
            return sensitive_response(gate.category, gate.score)

        # --- Gate concluído com SFW: prossegue o Pipeline (R7.7) ---
        try:
            temp_path = save_temp_file(content, ext)
        except OSError as exc:
            logger.exception("Falha de escrita em disco: %s", exc)
            return _processing_error_response(507)

        ocr_service = request.app.state.ocr_service
        texto = ocr_service.extract_text(str(temp_path))
        logger.info("OCR concluído: comprimento=%d", len(texto))

        # Exatamente uma invocação, com a string exata do OCR (R6.5).
        documentos = extract_documents(texto)
        logger.info(
            "Extração de documentos concluída: cpf=%d cnpj=%d rg=%d cartao=%d",
            len(documentos.get("cpf", [])),
            len(documentos.get("cnpj", [])),
            len(documentos.get("rg", [])),
            len(documentos.get("cartao", [])),
        )

        tipo = classify_image_type(texto, documentos, get_ocr_document_min_chars())

        return JSONResponse(
            content={
                "success": True,
                "sensivel": False,
                "tipo": tipo,
                "texto": texto,
                "cpf": documentos.get("cpf", []),
                "cnpj": documentos.get("cnpj", []),
                "rg": documentos.get("rg", []),
                "cartao": documentos.get("cartao", []),
            }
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
