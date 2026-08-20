"""Serviço singleton para análise estrutural de documentos com PP-StructureV3."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.utils.config import (
    get_document_analysis_device,
    get_document_analysis_enable_mkldnn,
    get_document_analysis_engine,
)
from app.utils.document_parser import parse_document_results

logger = logging.getLogger(__name__)


class DocumentAnalysisError(RuntimeError):
    """Falha não recuperável na execução do PP-StructureV3."""


class EmptyDocumentResultError(DocumentAnalysisError):
    """O pipeline foi executado, mas não identificou conteúdo estruturado."""


class DocumentAnalysisService:
    """Mantém uma instância de PP-StructureV3 durante todo o ciclo da API."""

    def __init__(self) -> None:
        self._pipeline: Any | None = None
        self._engine = get_document_analysis_engine()
        self._device = get_document_analysis_device()
        self._enable_mkldnn = get_document_analysis_enable_mkldnn()

    @property
    def is_available(self) -> bool:
        return self._pipeline is not None

    def load_model(self) -> None:
        """Inicializa o pipeline uma única vez, na inicialização da aplicação."""
        if self.is_available:
            return

        if not self._enable_mkldnn:
            os.environ.setdefault("FLAGS_use_mkldnn", "0")
        try:
            from paddleocr import PPStructureV3
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR/PP-StructureV3 não está instalado. Instale as "
                "dependências de requirements/base.txt."
            ) from exc

        try:
            self._pipeline = PPStructureV3(
                device=self._device,
                enable_mkldnn=self._enable_mkldnn,
            )
        except Exception as exc:
            logger.exception("Falha ao inicializar PP-StructureV3 (device=%s).", self._device)
            raise RuntimeError(f"Falha ao inicializar PP-StructureV3: {exc}") from exc

        logger.info(
            "PP-StructureV3 inicializado (engine=%s, device=%s, enable_mkldnn=%s).",
            self._engine,
            self._device,
            self._enable_mkldnn,
        )

    def analyze(self, document: str | Path | bytes, suffix: str = ".pdf") -> dict[str, Any]:
        """Executa PP-StructureV3 e normaliza o resultado para o contrato da API.

        ``bytes`` é aceito para uso programático. A rota usa um caminho temporário
        validado, evitando cópias desnecessárias do upload.
        """
        if not self.is_available:
            raise DocumentAnalysisError(
                "DocumentAnalysisService indisponível: load_model() deve ser chamado antes de analyze()."
            )

        temporary_path: Path | None = None
        try:
            input_path, temporary_path = self._resolve_input(document, suffix)
            pipeline_started = time.monotonic()
            raw_results = list(self._pipeline.predict(input=str(input_path)))
            pipeline_ms = int((time.monotonic() - pipeline_started) * 1000)
            logger.info("[document-analysis] PP-StructureV3 concluído: %dms", pipeline_ms)

            parser_started = time.monotonic()
            parsed = parse_document_results([self._to_mapping(result) for result in raw_results])
            parser_ms = int((time.monotonic() - parser_started) * 1000)
            logger.info("[document-analysis] parser concluído: %dms", parser_ms)

            if not any((parsed["text"].strip(), parsed["blocks"], parsed["tables"], parsed["markdown"].strip())):
                raise EmptyDocumentResultError("PP-StructureV3 retornou um documento sem conteúdo.")

            return {
                "document": parsed,
                "processing": {
                    "engine": "PP-StructureV3",
                    "time_ms": pipeline_ms + parser_ms,
                    "pp_structure_ms": pipeline_ms,
                    "parser_ms": parser_ms,
                },
            }
        except EmptyDocumentResultError:
            raise
        except DocumentAnalysisError:
            raise
        except Exception as exc:
            logger.exception("Falha ao executar PP-StructureV3.")
            raise DocumentAnalysisError(f"Falha ao executar PP-StructureV3: {exc}") from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _resolve_input(document: str | Path | bytes, suffix: str) -> tuple[Path, Path | None]:
        if isinstance(document, bytes):
            if not document:
                raise ValueError("Documento em bytes está vazio.")
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                temporary_file.write(document)
                return Path(temporary_file.name), Path(temporary_file.name)

        path = Path(document)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("Caminho do documento é inválido ou está vazio.")
        return path, None

    @staticmethod
    def _to_mapping(result: Any) -> dict[str, Any]:
        """Converte Result do PaddleOCR ou mocks para uma estrutura serializável."""
        if isinstance(result, Mapping):
            return dict(result)

        for method_name in ("to_dict", "dict"):
            method = getattr(result, method_name, None)
            if callable(method):
                value = method()
                if isinstance(value, Mapping):
                    return dict(value)

        serialized = getattr(result, "json", None)
        if callable(serialized):
            serialized = serialized()
        if isinstance(serialized, str):
            value = json.loads(serialized)
            if isinstance(value, Mapping):
                return dict(value)

        raise TypeError(f"Resultado PP-StructureV3 não serializável: {type(result).__name__}")
