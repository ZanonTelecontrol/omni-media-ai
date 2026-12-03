"""Autenticação por API token (obrigatória) para rotas de uso."""

from __future__ import annotations

import hmac
import os
from typing import Final

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response
from starlette.types import ASGIApp

from app.utils.error_handlers import error_response

ENV_TRANSCRIPTION_API_KEY: Final = "TRANSCRIPTION_API_KEY"
MSG_API_TOKEN_INVALID: Final = "Token de API ausente ou inválido."
MSG_API_TOKEN_REQUIRED: Final = (
    "TRANSCRIPTION_API_KEY é obrigatória. Defina no arquivo .env do host "
    "(fora do git) e reinicie o processo."
)

_PROTECTED_DOC_PATHS: Final = frozenset(
    {
        "/docs",
        "/openapi.json",
        "/docs/oauth2-redirect",
    }
)


class MissingOrInvalidApiToken(Exception):
    """Token ausente ou inválido na requisição."""


def get_required_api_key() -> str:
    """
    Retorna a API key configurada.

    Raises:
        RuntimeError: se a variável estiver ausente ou em branco.
    """
    raw = os.getenv(ENV_TRANSCRIPTION_API_KEY)
    if raw is None or not raw.strip():
        raise RuntimeError(MSG_API_TOKEN_REQUIRED)
    return raw.strip()


def ensure_api_key_configured() -> str:
    """Valida a key no boot; falha o processo se estiver ausente/vazia."""
    return get_required_api_key()


def extract_token_from_headers(request: Request) -> str | None:
    """Extrai token de X-API-Key ou Authorization: Bearer."""
    api_key = request.headers.get("x-api-key")
    if api_key is not None and api_key.strip():
        return api_key.strip()

    authorization = request.headers.get("authorization")
    if authorization is None:
        return None
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() != "bearer" or not value.strip():
        return None
    return value.strip()


def token_matches(provided: str | None, expected: str) -> bool:
    """Comparação timing-safe; False se o token fornecido estiver ausente."""
    if provided is None:
        return False
    return hmac.compare_digest(provided, expected)


def verify_request_api_token(request: Request) -> None:
    """Valida o token da requisição ou levanta MissingOrInvalidApiToken."""
    expected = get_required_api_key()
    provided = extract_token_from_headers(request)
    if not token_matches(provided, expected):
        raise MissingOrInvalidApiToken()


async def require_api_token(request: Request) -> None:
    """Dependency FastAPI: exige token válido."""
    verify_request_api_token(request)


def unauthorized_api_token_response() -> JSONResponse:
    return error_response(401, MSG_API_TOKEN_INVALID)


def register_api_token_exception_handler(app) -> None:
    """Registra handler 401 no formato {"success": false, "erro": ...}."""

    @app.exception_handler(MissingOrInvalidApiToken)
    async def _missing_or_invalid_api_token_handler(
        _request: Request, _exc: MissingOrInvalidApiToken
    ) -> JSONResponse:
        return unauthorized_api_token_response()


class ApiTokenDocsMiddleware(BaseHTTPMiddleware):
    """Exige token em /docs e /openapi.json; demais paths passam."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        path = request.url.path.rstrip("/") or "/"
        if path in _PROTECTED_DOC_PATHS or request.url.path in _PROTECTED_DOC_PATHS:
            try:
                verify_request_api_token(request)
            except (MissingOrInvalidApiToken, RuntimeError):
                return unauthorized_api_token_response()
        return await call_next(request)
