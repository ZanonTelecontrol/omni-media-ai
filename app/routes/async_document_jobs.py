"""Contratos HTTP para upload e processamento assíncrono de documentos."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.services.document_job_service import (
    DocumentJobError,
    DocumentJobNotFoundError,
    DocumentUploadNotReadyError,
)

router = APIRouter(prefix="/documentos", tags=["Documentos assíncronos"])


class UploadRequest(BaseModel):
    filename: Annotated[str, Field(min_length=3, max_length=255)]
    content_type: Annotated[str, Field(min_length=3, max_length=128)]
    size_bytes: Annotated[int, Field(gt=0)]


class JobRequest(BaseModel):
    upload_id: Annotated[str, Field(min_length=36, max_length=36)]
    idempotency_key: Annotated[str | None, Field(default=None, min_length=1, max_length=128)] = None
    max_tokens: Annotated[int | None, Field(default=None, ge=16, le=4096)] = None
    repeat_penalty: Annotated[float | None, Field(default=None, ge=1.0, le=2.0)] = None
    webhook: Annotated[str | None, Field(default=None, max_length=2048)] = None


def _service(request: Request):
    return request.app.state.document_job_service


def _status_url(request: Request, job_id: str) -> str:
    return str(request.url_for("consultar_job_documento", job_id=job_id))


@router.post("/uploads", status_code=status.HTTP_201_CREATED)
async def criar_upload(request: Request, payload: UploadRequest) -> dict:
    """Cria uma URL PUT pré-assinada sem aceitar chaves S3 do cliente."""
    try:
        return _service(request).create_upload(**payload.model_dump())
    except DocumentJobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
async def criar_job(request: Request, payload: JobRequest) -> dict:
    """Confirma o upload no S3 e publica um job mínimo para o worker."""
    try:
        job = _service(request).create_job(**payload.model_dump())
    except DocumentJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Upload não encontrado.") from exc
    except DocumentUploadNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DocumentJobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**job, "status_url": _status_url(request, job["job_id"])}


@router.get("/jobs/{job_id}", name="consultar_job_documento")
async def consultar_job_documento(request: Request, job_id: str) -> dict:
    """Consulta o estado e fornece URL temporária apenas para resultados concluídos."""
    try:
        return _service(request).get_job(job_id)
    except DocumentJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job não encontrado.") from exc
