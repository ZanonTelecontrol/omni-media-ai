"""Persistência e orquestração dos jobs assíncronos de documentos."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import socket
import time
import uuid
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlparse

from app.utils.config import (
    get_async_document_bucket,
    get_async_document_job_table,
    get_async_document_queue_url,
    get_async_document_result_prefix,
    get_async_document_upload_prefix,
    get_async_document_url_expiration_seconds,
    get_async_document_webhook_queue_url,
    get_async_document_webhook_signing_secret,
    get_async_job_ttl_seconds,
    get_async_max_upload_size_bytes,
    get_aws_region,
)
from app.utils.upload_handler import DOCUMENT_MIME_TYPES, validate_document_extension

logger = logging.getLogger(__name__)

STATUS_UPLOADING = "uploading"
STATUS_QUEUE_PENDING = "queue_pending"
STATUS_QUEUED = "queued"
STATUS_PROCESSING = "processing"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
TERMINAL_STATUSES = frozenset({STATUS_COMPLETED, STATUS_FAILED})


class DocumentJobError(RuntimeError):
    """Erro seguro para o contrato HTTP dos jobs."""


class DocumentJobNotFoundError(DocumentJobError):
    """O identificador não corresponde a um job existente."""


class DocumentUploadNotReadyError(DocumentJobError):
    """O upload ainda não existe ou não corresponde ao contrato criado."""


class DocumentJobService:
    """Encapsula S3, SQS e DynamoDB sem expor detalhes ao router."""

    is_available = True

    def __init__(self, *, s3_client=None, sqs_client=None, table=None) -> None:
        self._s3 = s3_client
        self._sqs = sqs_client
        self._table = table

    def load_model(self) -> None:
        """Mantém a interface dos serviços iniciados pelo lifespan FastAPI."""

    def _ensure_clients(self) -> None:
        if self._s3 is not None and self._sqs is not None and self._table is not None:
            return
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("boto3 é obrigatório para jobs assíncronos.") from exc
        region = get_aws_region()
        self._s3 = self._s3 or boto3.client("s3", region_name=region)
        self._sqs = self._sqs or boto3.client("sqs", region_name=region)
        self._table = self._table or boto3.resource("dynamodb", region_name=region).Table(
            get_async_document_job_table()
        )

    @staticmethod
    def _now() -> tuple[int, str]:
        now = datetime.now(timezone.utc)
        return int(now.timestamp()), now.isoformat().replace("+00:00", "Z")

    @staticmethod
    def _is_conditional_error(exc: Exception) -> bool:
        response = getattr(exc, "response", {})
        return response.get("Error", {}).get("Code") == "ConditionalCheckFailedException"

    @staticmethod
    def _content_type_for(extension: str) -> str:
        return "application/pdf" if extension == "pdf" else sorted(DOCUMENT_MIME_TYPES[extension])[0]

    @staticmethod
    def _validate_upload_input(filename: str, content_type: str, size_bytes: int) -> tuple[str, str]:
        extension = validate_document_extension(filename)
        normalized_content_type = content_type.split(";", 1)[0].strip().lower()
        if normalized_content_type not in DOCUMENT_MIME_TYPES[extension]:
            raise DocumentJobError("O tipo de conteúdo não corresponde à extensão informada.")
        if not 0 < size_bytes <= get_async_max_upload_size_bytes():
            raise DocumentJobError("O tamanho do arquivo excede o limite assíncrono permitido.")
        return extension, normalized_content_type

    def create_upload(self, *, filename: str, content_type: str, size_bytes: int) -> dict[str, Any]:
        """Cria o registro privado e a URL PUT pré-assinada de curta duração."""
        self._ensure_clients()
        extension, normalized_content_type = self._validate_upload_input(filename, content_type, size_bytes)
        now_epoch, now = self._now()
        upload_id = str(uuid.uuid4())
        key = f"{get_async_document_upload_prefix().rstrip('/')}/{upload_id}.{extension}"
        item = {
            "job_id": upload_id,
            "record_type": "upload",
            "status": STATUS_UPLOADING,
            "input_key": key,
            "extension": extension,
            "content_type": normalized_content_type,
            "size_bytes": size_bytes,
            "created_at": now,
            "updated_at": now,
            "ttl": now_epoch + get_async_job_ttl_seconds(),
        }
        self._table.put_item(Item=item, ConditionExpression="attribute_not_exists(job_id)")
        expires = get_async_document_url_expiration_seconds()
        upload_url = self._s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": get_async_document_bucket(), "Key": key, "ContentType": normalized_content_type},
            ExpiresIn=expires,
            HttpMethod="PUT",
        )
        return {
            "upload_id": upload_id,
            "upload_url": upload_url,
            "required_headers": {"Content-Type": normalized_content_type},
            "expires_in_seconds": expires,
        }

    def _get_item(self, item_id: str) -> dict[str, Any]:
        self._ensure_clients()
        item = self._table.get_item(Key={"job_id": item_id}, ConsistentRead=True).get("Item")
        if not item:
            raise DocumentJobNotFoundError("Job não encontrado.")
        return item

    def _head_expected_upload(self, upload: dict[str, Any]) -> None:
        try:
            response = self._s3.head_object(Bucket=get_async_document_bucket(), Key=upload["input_key"])
        except Exception as exc:
            raise DocumentUploadNotReadyError("O arquivo ainda não foi enviado para o upload informado.") from exc
        actual_type = str(response.get("ContentType") or "").split(";", 1)[0].strip().lower()
        if response.get("ContentLength") != upload["size_bytes"] or actual_type != upload["content_type"]:
            raise DocumentUploadNotReadyError("O arquivo enviado não corresponde ao tamanho ou tipo informado.")

    @staticmethod
    def _job_id_for(upload_id: str, idempotency_key: str | None) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"document-job:{upload_id}:{idempotency_key or upload_id}"))

    def create_job(
        self,
        *,
        upload_id: str,
        idempotency_key: str | None,
        max_tokens: int | None,
        repeat_penalty: float | None,
        webhook: str | None,
    ) -> dict[str, Any]:
        """Confirma o objeto S3, registra o job e emite uma mensagem mínima na fila."""
        self._ensure_clients()
        upload = self._get_item(upload_id)
        if upload.get("record_type") != "upload":
            raise DocumentJobError("O upload informado é inválido.")
        self._head_expected_upload(upload)
        if webhook:
            self.validate_webhook_url(webhook)
            if not get_async_document_webhook_signing_secret():
                raise DocumentJobError("Webhooks não estão configurados neste ambiente.")

        job_id = self._job_id_for(upload_id, idempotency_key)
        now_epoch, now = self._now()
        item = {
            "job_id": job_id,
            "record_type": "job",
            "status": STATUS_QUEUE_PENDING,
            "upload_id": upload_id,
            "input_key": upload["input_key"],
            "extension": upload["extension"],
            "content_type": upload["content_type"],
            "size_bytes": upload["size_bytes"],
            "idempotency_key": idempotency_key or "",
            "max_tokens": max_tokens,
            "repeat_penalty": str(repeat_penalty) if repeat_penalty is not None else None,
            "webhook_url": webhook or "",
            "webhook_status": "not_requested" if not webhook else "pending",
            "attempt": 0,
            "created_at": now,
            "updated_at": now,
            "ttl": now_epoch + get_async_job_ttl_seconds(),
        }
        try:
            self._table.put_item(Item=item, ConditionExpression="attribute_not_exists(job_id)")
        except Exception as exc:
            if not self._is_conditional_error(exc):
                raise
            existing = self._get_item(job_id)
            if existing.get("record_type") != "job" or existing.get("upload_id") != upload_id:
                raise DocumentJobError("A chave de idempotência conflita com outro job.")
            return self._public_job(existing)

        try:
            self._sqs.send_message(
                QueueUrl=get_async_document_queue_url(),
                MessageBody=json.dumps({"schema_version": 1, "job_id": job_id}),
            )
        except Exception as exc:
            logger.exception("[async-document] falha ao publicar job na fila: job_id=%s", job_id)
            raise DocumentJobError("Não foi possível enfileirar o documento.") from exc

        self._table.update_item(
            Key={"job_id": job_id},
            UpdateExpression="SET #status = :queued, updated_at = :updated_at",
            ConditionExpression="#status = :pending",
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={":queued": STATUS_QUEUED, ":pending": STATUS_QUEUE_PENDING, ":updated_at": now},
        )
        item["status"] = STATUS_QUEUED
        item["updated_at"] = now
        return self._public_job(item)

    def _public_job(self, item: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "job_id": item["job_id"],
            "status": item["status"],
            "created_at": item["created_at"],
            "updated_at": item["updated_at"],
        }
        if item.get("status") == STATUS_COMPLETED and item.get("result_key"):
            payload["result_url"] = self._s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": get_async_document_bucket(), "Key": item["result_key"]},
                ExpiresIn=get_async_document_url_expiration_seconds(),
            )
        if item.get("status") == STATUS_FAILED:
            payload["error_code"] = item.get("error_code", "document_processing_failed")
        return payload

    def get_job(self, job_id: str) -> dict[str, Any]:
        item = self._get_item(job_id)
        if item.get("record_type") != "job":
            raise DocumentJobNotFoundError("Job não encontrado.")
        return self._public_job(item)

    def claim_job(self, job_id: str, lease_seconds: int) -> dict[str, Any] | None:
        """Adquire lease condicional; duplicatas SQS e jobs terminais tornam-se no-op."""
        item = self._get_item(job_id)
        if item.get("record_type") != "job" or item.get("status") in TERMINAL_STATUSES:
            return None
        now_epoch, now = self._now()
        status = item.get("status")
        lease_expires_at = int(item.get("lease_expires_at") or 0)
        eligible = status in {STATUS_QUEUED, STATUS_QUEUE_PENDING} or (
            status == STATUS_PROCESSING and lease_expires_at <= now_epoch
        )
        if not eligible:
            return None
        try:
            response = self._table.update_item(
                Key={"job_id": job_id},
                UpdateExpression=(
                    "SET #status = :processing, lease_expires_at = :lease, updated_at = :updated_at "
                    "ADD attempt :one"
                ),
                ConditionExpression="#status = :previous_status",
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":processing": STATUS_PROCESSING,
                    ":lease": now_epoch + lease_seconds,
                    ":updated_at": now,
                    ":one": 1,
                    ":previous_status": status,
                },
                ReturnValues="ALL_NEW",
            )
        except Exception as exc:
            if self._is_conditional_error(exc):
                return None
            raise
        return response.get("Attributes")

    def download_input(self, job: dict[str, Any]) -> bytes:
        """Obtém o arquivo para revalidação completa no worker, sem registrar seu conteúdo."""
        response = self._s3.get_object(Bucket=get_async_document_bucket(), Key=job["input_key"])
        content_length = int(response.get("ContentLength") or 0)
        if not 0 < content_length <= get_async_max_upload_size_bytes():
            raise ValueError("Tamanho do objeto fora do limite permitido.")
        body = response["Body"].read()
        if len(body) != content_length:
            raise ValueError("Leitura incompleta do objeto enviado.")
        return body

    def store_result(self, job_id: str, result: dict[str, Any]) -> str:
        """Persiste o resultado potencialmente grande no bucket privado."""
        key = f"{get_async_document_result_prefix().rstrip('/')}/{job_id}.json"
        body = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._s3.put_object(
            Bucket=get_async_document_bucket(),
            Key=key,
            Body=body,
            ContentType="application/json; charset=utf-8",
            ServerSideEncryption="AES256",
        )
        return key

    def complete_job(self, job_id: str, result_key: str) -> dict[str, Any] | None:
        _, now = self._now()
        try:
            response = self._table.update_item(
                Key={"job_id": job_id},
                UpdateExpression=(
                    "SET #status = :completed, result_key = :result_key, completed_at = :completed_at, "
                    "updated_at = :updated_at REMOVE lease_expires_at"
                ),
                ConditionExpression="#status = :processing",
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":completed": STATUS_COMPLETED,
                    ":result_key": result_key,
                    ":completed_at": now,
                    ":updated_at": now,
                    ":processing": STATUS_PROCESSING,
                },
                ReturnValues="ALL_NEW",
            )
        except Exception as exc:
            if self._is_conditional_error(exc):
                return None
            raise
        return response.get("Attributes")

    def fail_job(self, job_id: str, error_code: str) -> None:
        """Conclui somente falhas permanentes, sem gravar mensagens ou dados do documento."""
        _, now = self._now()
        try:
            self._table.update_item(
                Key={"job_id": job_id},
                UpdateExpression="SET #status = :failed, error_code = :error_code, updated_at = :updated_at REMOVE lease_expires_at",
                ConditionExpression="#status = :processing",
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":failed": STATUS_FAILED,
                    ":processing": STATUS_PROCESSING,
                    ":error_code": error_code,
                    ":updated_at": now,
                },
            )
        except Exception as exc:
            if not self._is_conditional_error(exc):
                raise

    def enqueue_webhook(self, job_id: str) -> None:
        item = self._get_item(job_id)
        if not item.get("webhook_url"):
            return
        self._sqs.send_message(
            QueueUrl=get_async_document_webhook_queue_url(),
            MessageBody=json.dumps({"schema_version": 1, "job_id": job_id}),
        )

    @staticmethod
    def validate_webhook_url(value: str) -> None:
        parsed = urlparse(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise DocumentJobError("O webhook deve usar uma URL HTTPS pública válida.")
        try:
            addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise DocumentJobError("O host do webhook não pôde ser resolvido.") from exc
        for address in addresses:
            if not ipaddress.ip_address(address[4][0]).is_global:
                raise DocumentJobError("O webhook deve apontar para um host público.")

    def deliver_webhook(self, job_id: str) -> None:
        """Entrega pós-conclusão. Falhas são devolvidas ao SQS para retry independente."""
        item = self._get_item(job_id)
        if item.get("status") != STATUS_COMPLETED or not item.get("webhook_url"):
            return
        if item.get("webhook_status") == "delivered":
            return
        self.validate_webhook_url(item["webhook_url"])
        secret = get_async_document_webhook_signing_secret()
        if not secret:
            raise RuntimeError("WEBHOOK_SIGNING_SECRET não configurado.")
        result_url = self._s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": get_async_document_bucket(), "Key": item["result_key"]},
            ExpiresIn=get_async_document_url_expiration_seconds(),
        )
        payload = json.dumps(
            {
                "job_id": job_id,
                "status": STATUS_COMPLETED,
                "completed_at": item.get("completed_at"),
                "result_url": result_url,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        timestamp = str(int(time.time()))
        signature = hmac.new(secret.encode("utf-8"), timestamp.encode("ascii") + b"." + payload, hashlib.sha256).hexdigest()
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("httpx é obrigatório para entrega de webhook.") from exc
        with httpx.Client(timeout=5.0, follow_redirects=False) as client:
            response = client.post(
                item["webhook_url"],
                content=payload,
                headers={
                    "Content-Type": "application/json",
                    "X-Api-Ia-Timestamp": timestamp,
                    "X-Api-Ia-Signature": f"sha256={signature}",
                },
            )
            response.raise_for_status()
        _, now = self._now()
        self._table.update_item(
            Key={"job_id": job_id},
            UpdateExpression="SET webhook_status = :delivered, webhook_delivered_at = :updated_at, updated_at = :updated_at",
            ExpressionAttributeValues={":delivered": "delivered", ":updated_at": now},
        )

    @staticmethod
    def suffix_for(job: dict[str, Any]) -> str:
        return PurePosixPath(job["input_key"]).suffix or ".pdf"
