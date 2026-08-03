from contextlib import asynccontextmanager
import logging
from pathlib import Path
from fastapi import FastAPI
from app.routes import router
from app.services.transcription_service import TranscriptionService

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Executa startup antes de aceitar conexões e shutdown ao encerrar."""
    service = TranscriptionService()
    try:
        service.load_model()
    except RuntimeError as exc:
        logger.exception("Falha crítica ao carregar o modelo. Abortando inicialização.")
        raise
    app.state.transcription_service = service
    _ensure_uploads_dir()
    yield
    # shutdown: liberar recursos se necessário

def _ensure_uploads_dir() -> None:
    """Cria o diretório uploads/ se não existir."""
    Path("uploads").mkdir(parents=True, exist_ok=True)

app = FastAPI(lifespan=lifespan)
app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
