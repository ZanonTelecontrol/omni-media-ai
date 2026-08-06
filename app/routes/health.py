"""
Rota GET /health

Verifica se a API e todos os serviços estão disponíveis.
"""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["Sistema"])


@router.get(
    "/health",
    summary="Status da API",
    description="Retorna o status de cada serviço carregado no startup.",
    response_description="Status de cada serviço e disponibilidade geral.",
)
async def health(request: Request) -> JSONResponse:
    """
    GET /health

    Verifica o status de todos os serviços da API.

    Returns:
        200: {"status": "ok", "servicos": {...}}
        503: {"status": "degradado", "servicos": {...}} — algum serviço indisponível
    """
    servicos = {
        "transcricao":     getattr(request.app.state, "transcription_service",     None),
        "seguranca":       getattr(request.app.state, "safety_service",            None),
        "ocr":             getattr(request.app.state, "ocr_service",               None),
        "visao":           getattr(request.app.state, "vision_service",            None),
        "classificacao":   getattr(request.app.state, "classification_service",    None),
        "texto":           getattr(request.app.state, "text_service",              None),
    }

    status_servicos = {
        nome: "ok" if svc is not None and getattr(svc, "is_available", True) else "indisponivel"
        for nome, svc in servicos.items()
    }

    todos_ok = all(v == "ok" for v in status_servicos.values())

    return JSONResponse(
        status_code=200 if todos_ok else 503,
        content={
            "status": "ok" if todos_ok else "degradado",
            "servicos": status_servicos,
        },
    )
