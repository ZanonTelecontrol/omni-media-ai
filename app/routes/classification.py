"""
Rota POST /classificarImagem

Detecção zero-shot rápida de conceitos em imagens via CLIP.
Retorna true/false por conceito em ~200–500ms em CPU.

Ideal para verificar presença de elementos antes de acionar
o VisionService (mais pesado) para extração detalhada.
"""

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
    return int((time.monotonic() - t0) * 1000)


def _invalid_file_response() -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"success": False, "error": MSG_IMAGE_INVALID},
    )


def _processing_error_response(status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR},
    )


@router.post("/classificarImagem")
async def classificar_imagem(
    request: Request,
    image: UploadFile | None = File(default=None),
    tasks: Annotated[str | None, Form()] = None,
    threshold: Annotated[float | None, Form()] = None,
) -> JSONResponse:
    """
    POST /classificarImagem

    Detecção zero-shot rápida via CLIP. Retorna true/false por conceito
    sem extrair dados — ideal para triagem antes do /descreverImagem.

    Parâmetros (multipart/form-data):
      - image: arquivo de imagem (jpg, jpeg, png, webp, máx 100 MB)
      - tasks: JSON array de conceitos a verificar (em inglês para melhor precisão).
               Ex: ["credit card", "document", "person", "damage"]
      - threshold: limiar de similaridade (0.0–1.0). Padrão: CLIP_THRESHOLD do .env.
                   Valores menores = mais sensível (mais true); maiores = mais restrito.

    Returns:
        200: {"success": true, "sensivel": false, "resultado": {"credit card": true, ...}}
        200: {"success": true, "sensivel": true, "categoria": ..., "score": ...}
        400: {"success": false, "error": "..."}
        500/507: {"success": false, "sensivel": false, "error": "..."}
    """
    if not tasks:
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Campo 'tasks' é obrigatório. Ex: [\"credit card\",\"damage\"]"},
        )
    try:
        parsed = json.loads(tasks)
        if not isinstance(parsed, list) or not parsed:
            raise ValueError
        task_list = [str(t).strip() for t in parsed if str(t).strip()]
    except (json.JSONDecodeError, ValueError):
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Campo 'tasks' deve ser um JSON array não vazio. Ex: [\"credit card\"]"},
        )

    temp_path: Path | None = None
    t0 = time.monotonic()
    logger.info("[T0] classificarImagem request recebida | tasks=%s", task_list)

    try:
        # Validação da imagem
        try:
            ext = validate_image_extension(image.filename if image else None)
            content = await read_and_validate_size(image)
            validate_magic_bytes(content)
        except ValueError as exc:
            logger.warning("Validação de imagem falhou: %s", exc)
            return _invalid_file_response()

        logger.info("[T1] leitura concluída: %dms | tamanho=%d bytes", _ms(t0), len(content))

        # Gate de segurança
        safety_service = request.app.state.safety_service
        gate = await run_safety_gate(safety_service, content)

        if gate.status is GateStatus.FAILED:
            return gate_failure_response()
        if gate.status is GateStatus.SENSITIVE:
            return sensitive_response(gate.category, gate.score)

        try:
            temp_path = save_temp_file(content, ext)
        except OSError as exc:
            logger.exception("Falha de escrita em disco: %s", exc)
            return _processing_error_response(507)

        logger.info("[T2] arquivo salvo: %dms | path=%s", _ms(t0), temp_path)

        classification_service = request.app.state.classification_service
        resultado = classification_service.classify(
            str(temp_path),
            task_list,
            threshold=threshold,
        )

        logger.info("[T3] classificação concluída: %dms | resultado=%s", _ms(t0), resultado)

        return JSONResponse(
            content={"success": True, "sensivel": False, "resultado": resultado}
        )

    except Exception:
        logger.exception("Falha no processamento de classificação")
        return _processing_error_response(500)

    finally:
        remove_temp_file(temp_path)
        if temp_path is not None and Path(temp_path).exists():
            logger.error("Arquivo temporário não removido: %s", temp_path)
            return _processing_error_response(500)
