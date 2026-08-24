"""Contratos sem AWS para os endpoints e workers assíncronos."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image


def _png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(output, format="PNG")
    return output.getvalue()


class FakeJobService:
    def create_upload(self, **payload):
        assert payload["filename"] == "nota.png"
        return {"upload_id": "a" * 36, "upload_url": "https://s3.example/upload", "required_headers": {"Content-Type": "image/png"}, "expires_in_seconds": 900}

    def create_job(self, **payload):
        assert payload["upload_id"] == "a" * 36
        return {"job_id": "b" * 36, "status": "queued", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"}

    def get_job(self, job_id):
        return {"job_id": job_id, "status": "completed", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:01:00Z", "result_url": "https://s3.example/result"}


def test_async_routes_create_upload_enqueue_and_read_status() -> None:
    from app.routes.async_document_jobs import router

    app = FastAPI()
    app.include_router(router)
    app.state.document_job_service = FakeJobService()
    with TestClient(app) as client:
        upload = client.post("/documentos/uploads", json={"filename": "nota.png", "content_type": "image/png", "size_bytes": 100})
        job = client.post("/documentos/jobs", json={"upload_id": "a" * 36, "idempotency_key": "pedido-1"})
        status = client.get("/documentos/jobs/" + "b" * 36)

    assert upload.status_code == 201
    assert job.status_code == 202
    assert job.json()["status_url"].endswith("/documentos/jobs/" + "b" * 36)
    assert status.status_code == 200
    assert status.json()["result_url"] == "https://s3.example/result"


def test_worker_returns_only_transient_failure(monkeypatch, tmp_path: Path) -> None:
    import app.sqs_handler as worker

    document = MagicMock()
    document.analyze.return_value = {"document": {"pages": 1, "text": "nota", "blocks": [], "tables": [], "markdown": "nota"}, "processing": {}}
    text = MagicMock()
    text.interpret.return_value = "{}"
    jobs = MagicMock()
    jobs.claim_job.side_effect = [
        {"job_id": "ok", "extension": "png", "input_key": "inputs/ok.png", "max_tokens": None, "repeat_penalty": None},
        RuntimeError("temporário"),
    ]
    jobs.download_input.return_value = _png()
    jobs.store_result.return_value = "results/ok.json"
    jobs.complete_job.return_value = {"webhook_url": ""}
    monkeypatch.setattr(worker, "_services", lambda: (document, text, jobs))
    monkeypatch.setattr(worker, "save_temp_file", lambda content, extension: tmp_path / f"arquivo.{extension}")

    event = {"Records": [
        {"messageId": "1", "body": '{"schema_version": 1, "job_id": "ok"}'},
        {"messageId": "2", "body": '{"schema_version": 1, "job_id": "retry"}'},
    ]}
    result = worker.handler(event, None)

    assert result == {"batchItemFailures": [{"itemIdentifier": "2"}]}
    jobs.complete_job.assert_called_once_with("ok", "results/ok.json")
