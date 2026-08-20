"""
Rota POST /interpretarTexto

Recebe um texto e retorna um JSON com todas as informações
identificáveis extraídas pelo modelo de linguagem.
"""

import json
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import JSONResponse

from app.services.text_service import LocalContextError
from app.utils.error_handlers import MSG_IMAGE_ERROR

logger = logging.getLogger(__name__)
router = APIRouter()


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def _processing_error_response() -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": MSG_IMAGE_ERROR},
    )


@router.post("/interpretarTexto")
async def interpretar_texto(
    request: Request,
    texto: Annotated[str, Form()],
    max_tokens: Annotated[int | None, Form()] = None,
    repeat_penalty: Annotated[float | None, Form()] = None,
) -> JSONResponse:
    """
    POST /interpretarTexto

    Envia um texto ao modelo de linguagem e retorna um JSON estruturado
    com todas as informações identificáveis.

    Parâmetros (multipart/form-data ou application/x-www-form-urlencoded):
      - texto: texto a ser interpretado (ex: saída de OCR, transcrição, etc.)
      - max_tokens: máximo de tokens gerados. Padrão: VISION_MAX_NEW_TOKENS do .env.

    Returns:
        200: {"success": true, "dados": {...}}
        400: {"success": false, "error": "..."}
        500: {"success": false, "error": "..."}
    """
    if not texto or not texto.strip():
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": "Campo 'texto' não pode ser vazio."},
        )

    t0 = time.monotonic()
    logger.info("[T0] interpretarTexto request recebida | len=%d", len(texto))

    try:
        text_service = request.app.state.text_service
        resposta_bruta = text_service.interpret(
            texto,
            max_tokens=max_tokens,
            repeat_penalty=repeat_penalty,
        )
        logger.info("[T1] modelo respondeu: %dms", _ms(t0))

        # Limpa bloco de código markdown se presente (```json, ```, etc.)
        texto_limpo = resposta_bruta.strip()
        if "```" in texto_limpo:
            partes = texto_limpo.split("```")
            if len(partes) >= 2:
                texto_limpo = partes[1]
                if texto_limpo.startswith("json"):
                    texto_limpo = texto_limpo[4:]
                texto_limpo = texto_limpo.strip()

        # Se não começar com { ou [, tenta encontrar o JSON dentro da string
        if texto_limpo and texto_limpo[0] not in ("{", "["):
            inicio = texto_limpo.find("{")
            if inicio == -1:
                inicio = texto_limpo.find("[")
            if inicio != -1:
                texto_limpo = texto_limpo[inicio:]

        logger.debug("texto_limpo para parse: %r", texto_limpo[:100])

        try:
            dados = json.loads(texto_limpo)
            logger.info("JSON parseado com sucesso: %d chaves", len(dados) if isinstance(dados, dict) else len(dados))
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("Parse JSON falhou (%s), retornando texto bruto", e)
            dados = resposta_bruta

        logger.info("[T2] retorno ao cliente: %dms", _ms(t0))

        return JSONResponse(
            content={"success": True, "dados": dados}
        )

    except LocalContextError as exc:
        logger.warning("Contexto local insuficiente: %s", exc)
        return JSONResponse(status_code=422, content={"success": False, "error": "Texto excede o contexto disponível para interpretação local."})
    except Exception:
        logger.exception("Falha ao interpretar texto")
        return _processing_error_response()
