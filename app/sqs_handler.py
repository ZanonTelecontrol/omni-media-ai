"""Workers Lambda acionados por SQS para análise documental e webhooks."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from app.services.document_analysis_service import (
    DocumentAnalysisError,
    DocumentAnalysisService,
    EmptyDocumentResultError,
)
from app.services.document_job_service import DocumentJobNotFoundError, DocumentJobService
from app.services.text_service import TextService
from app.utils.config import get_async_document_lease_seconds
from app.utils.document_interpretation_context import build_document_interpretation_context
from app.utils.upload_handler import remove_temp_file, save_temp_file, validate_document_content

logger = logging.getLogger(__name__)
_document_service: Any | None = None
_text_service: Any | None = None
_job_service: DocumentJobService | None = None


def _services() -> tuple[Any, Any, DocumentJobService]:
    global _document_service, _text_service, _job_service
    if _document_service is None:
        _document_service = DocumentAnalysisService()
        _document_service.load_model()
    if _text_service is None:
        _text_service = TextService()
        _text_service.load_model()
    _job_service = _job_service or DocumentJobService()
    return _document_service, _text_service, _job_service


def _message_job_id(record: dict[str, Any]) -> str:
    payload = json.loads(record["body"])
    if payload.get("schema_version") != 1 or not isinstance(payload.get("job_id"), str):
        raise ValueError("Mensagem de job inválida.")
    return payload["job_id"]


def _process_document_job(job_id: str) -> None:
    document_service, text_service, job_service = _services()
    job = job_service.claim_job(job_id, get_async_document_lease_seconds())
    if job is None:
        return
    temp_path = None
    try:
        content = job_service.download_input(job)
        validate_document_content(content, job["extension"])
        temp_path = save_temp_file(content, job["extension"])
        total_started = time.monotonic()
        analysis = document_service.analyze(temp_path)
        structured_context = build_document_interpretation_context(analysis["document"])
        interpretation_started = time.monotonic()
        interpretation = json.loads(
            text_service.interpret(
                structured_context,
                max_tokens=job.get("max_tokens"),
                repeat_penalty=job.get("repeat_penalty"),
            )
        )
        analysis["processing"].update(
            interpretation_ms=int((time.monotonic() - interpretation_started) * 1000),
            time_ms=int((time.monotonic() - total_started) * 1000),
        )
        result_key = job_service.store_result(
            job_id,
            {"success": True, "document": analysis["document"], "interpretation": interpretation, "processing": analysis["processing"]},
        )
        completed = job_service.complete_job(job_id, result_key)
        if completed and completed.get("webhook_url"):
            try:
                job_service.enqueue_webhook(job_id)
            except Exception:
                logger.exception("[async-document] webhook pendente: job_id=%s", job_id)
    except (ValueError, json.JSONDecodeError, EmptyDocumentResultError, DocumentAnalysisError):
        logger.warning("[async-document] falha permanente: job_id=%s", job_id)
        job_service.fail_job(job_id, "document_processing_failed")
    finally:
        remove_temp_file(temp_path)


def handler(event: dict[str, Any], context: Any) -> dict[str, list[dict[str, str]]]:
    """Processa cada mensagem isoladamente e devolve apenas falhas transitórias ao SQS."""
    failures = []
    for record in event.get("Records", []):
        try:
            _process_document_job(_message_job_id(record))
        except (ValueError, DocumentJobNotFoundError):
            logger.warning("[async-document] mensagem descartada por contrato inválido")
        except Exception:
            logger.exception("[async-document] falha transitória no worker")
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}


def webhook_handler(event: dict[str, Any], context: Any) -> dict[str, list[dict[str, str]]]:
    """Entrega callbacks sem bloquear a conclusão nem reprocessar o documento."""
    job_service = _job_service or DocumentJobService()
    failures = []
    for record in event.get("Records", []):
        try:
            job_service.deliver_webhook(_message_job_id(record))
        except (ValueError, DocumentJobNotFoundError):
            logger.warning("[async-document] mensagem de webhook descartada por contrato inválido")
        except Exception:
            logger.exception("[async-document] falha transitória no webhook")
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}
