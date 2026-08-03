from fastapi import APIRouter, UploadFile, File, Request
from fastapi.responses import JSONResponse
import logging
from app.utils.upload_handler import (
    validate_extension, read_and_validate_size, save_temp_file, remove_temp_file
)
from app.utils.error_handlers import (
    error_response,
    MSG_FORMAT_INVALID, MSG_TOO_LARGE, MSG_AUDIO_CORRUPT,
    MSG_DISK_FULL, MSG_SERVICE_UNAVAIL, MSG_INTERNAL_ERROR
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/transcreverAudio")
async def transcrever_audio(
    request: Request,
    audio: UploadFile = File(...),
) -> JSONResponse:
    """
    Recebe arquivo de áudio, valida, transcreve e retorna texto.

    Returns:
        200: {"success": true, "texto": str}
        413: {"success": false, "erro": str}  — arquivo muito grande
        415: {"success": false, "erro": str}  — extensão não suportada
        422: {"success": false, "erro": str}  — campo ausente ou áudio corrompido
        500: {"success": false, "erro": str}  — erro inesperado
        503: {"success": false, "erro": str}  — modelo indisponível
        507: {"success": false, "erro": str}  — falha de escrita em disco
    """
    temp_path = None
    try:
        # 1. Validate extension → ValueError → 415
        ext = validate_extension(audio.filename)

        # 2. Read and validate size → ValueError → 413
        content = await read_and_validate_size(audio)

        # 3. Save temp file → OSError → 507
        temp_path = save_temp_file(content, ext)

        # 4. Check model availability → RuntimeError → 503
        service = request.app.state.transcription_service
        if not service.is_available:
            raise RuntimeError("modelo indisponível")

        # 5. Transcribe → ValueError → 422 (corrupt), RuntimeError → 503
        texto = service.transcribe(str(temp_path))

        # 6. Return success
        return JSONResponse(content={"success": True, "texto": texto})

    except ValueError as exc:
        logger.exception("Erro de validação: %s", exc)
        # Distinguish: extension error vs size error vs audio corrupt
        msg = str(exc)
        if "Extensão" in msg or "extensão" in msg:
            return error_response(415, MSG_FORMAT_INVALID)
        elif "100 MB" in msg or "excede" in msg:
            return error_response(413, MSG_TOO_LARGE)
        else:
            return error_response(422, MSG_AUDIO_CORRUPT)

    except OSError as exc:
        logger.exception("Erro de disco: %s", exc)
        return error_response(507, MSG_DISK_FULL)

    except RuntimeError as exc:
        logger.exception("Erro de runtime: %s", exc)
        return error_response(503, MSG_SERVICE_UNAVAIL)

    except Exception as exc:
        logger.exception("Erro inesperado: %s", exc)
        return error_response(500, MSG_INTERNAL_ERROR)

    finally:
        remove_temp_file(temp_path)
