"""Endpoint HTTP para análise estrutural de documentos."""

from __future__ import annotations

import logging
import time
import json

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from typing import Annotated

from app.services.document_analysis_service import (
    DocumentAnalysisError,
    EmptyDocumentResultError,
)
from app.utils.error_handlers import (
    MSG_DOCUMENT_EMPTY,
    MSG_DOCUMENT_INTERPRETATION_ERROR,
    MSG_DOCUMENT_PROCESSING_ERROR,
)
from app.utils.document_interpretation_context import build_document_interpretation_context
from app.utils.upload_handler import document_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/analisarDocumento")
async def analisar_documento(
    request: Request,
    file: UploadFile | None = File(default=None),
    max_tokens: Annotated[int | None, Form()] = None,
    repeat_penalty: Annotated[float | None, Form()] = None,
) -> JSONResponse:
    """Recebe o arquivo no form-data, preserva sua estrutura e o interpreta."""
    return await analisar_documento_interpretado(
        request,
        file,
        max_tokens,
        repeat_penalty,
    )


@router.post("/analisarDocumentoInterpretado")
async def analisar_documento_interpretado(
    request: Request,
    file: UploadFile | None = File(default=None),
    max_tokens: Annotated[int | None, Form()] = None,
    repeat_penalty: Annotated[float | None, Form()] = None,
) -> JSONResponse:
    """Analisa documento com PP-StructureV3 e interpreta seu contexto estrutural."""
    total_started = time.monotonic()
    logger.info("[document-interpretation] arquivo recebido")

    try:
        async with document_pipeline(file) as context:
            if context["response"]:
                return context["response"]

            analysis = request.app.state.document_analysis_service.analyze(context["temp_path"])
            structured_context = build_document_interpretation_context(analysis["document"])
            logger.info("[document-interpretation] contexto estruturado: %d caracteres", len(structured_context))

            interpretation_started = time.monotonic()
            raw_interpretation = request.app.state.text_service.interpret(
                structured_context,
                max_tokens=max_tokens,
                repeat_penalty=repeat_penalty,
            )
            interpretation_ms = int((time.monotonic() - interpretation_started) * 1000)
            interpretation = json.loads(raw_interpretation)
            total_ms = int((time.monotonic() - total_started) * 1000)
            analysis["processing"].update(
                interpretation_ms=interpretation_ms,
                time_ms=total_ms,
            )
            logger.info("[document-interpretation] concluído: %dms", total_ms)
            return JSONResponse(content={
                "success": True,
                "document": analysis["document"],
                "interpretation": interpretation,
                "processing": analysis["processing"],
            })
    except EmptyDocumentResultError:
        return JSONResponse(status_code=422, content={"success": False, "error": MSG_DOCUMENT_EMPTY})
    except (DocumentAnalysisError, json.JSONDecodeError, ValueError):
        logger.exception("[document-interpretation] falha no processamento")
        return JSONResponse(status_code=500, content={"success": False, "error": MSG_DOCUMENT_INTERPRETATION_ERROR})
    except Exception:
        logger.exception("[document-interpretation] erro interno")
        return JSONResponse(status_code=500, content={"success": False, "error": MSG_DOCUMENT_INTERPRETATION_ERROR})
