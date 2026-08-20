from contextlib import asynccontextmanager
import logging
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.routes import router
from app.routes.analysis import router as analysis_router
from app.routes.classification import router as classification_router
from app.routes.document_analysis import router as document_analysis_router
from app.routes.health import router as health_router
from app.routes.safety import router as safety_router
from app.routes.text_interpretation import router as text_interpretation_router
from app.routes.vision import router as vision_router
from app.services.classification_service import ClassificationService
from app.services.document_analysis_service import DocumentAnalysisService
from app.services.text_service import TextService
from app.services.ocr_service import OcrService
from app.services.safety_service import SafetyService
from app.services.transcription_service import TranscriptionService
from app.services.vision_service import VisionService
from app.utils.error_handlers import MSG_DOCUMENT_INVALID, MSG_IMAGE_INVALID

load_dotenv()  # carrega variáveis do .env antes do startup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Executa startup antes de aceitar conexões e shutdown ao encerrar."""
    # TranscriptionService (inalterado)
    service = TranscriptionService()
    try:
        service.load_model()
    except RuntimeError as exc:
        logger.exception("Falha crítica ao carregar o modelo. Abortando inicialização.")
        raise
    app.state.transcription_service = service

    # SafetyService (NOVO) — leve: falha de configuração aparece em segundos
    safety_service = SafetyService()
    try:
        safety_service.load_model()
    except Exception:
        logger.exception("Falha crítica ao carregar SafetyService.")
        raise
    app.state.safety_service = safety_service

    # OcrService (NOVO) — leve: falha de configuração aparece em segundos
    ocr_service = OcrService()
    try:
        ocr_service.load_model()
    except Exception:
        logger.exception("Falha crítica ao carregar OcrService.")
        raise
    app.state.ocr_service = ocr_service

    # DocumentAnalysisService — PP-StructureV3, carregado uma vez e reutilizado.
    document_analysis_service = DocumentAnalysisService()
    try:
        document_analysis_service.load_model()
    except Exception:
        logger.exception("Falha crítica ao carregar PP-StructureV3.")
        raise
    app.state.document_analysis_service = document_analysis_service

    # VisionService
    vs = VisionService()
    try:
        vs.load_model()
    except RuntimeError:
        logger.exception("Falha crítica ao carregar VisionService.")
        raise
    app.state.vision_service = vs

    # ClassificationService (CLIP zero-shot) — leve, ~400 MB
    cs = ClassificationService()
    try:
        cs.load_model()
    except RuntimeError:
        logger.exception("Falha crítica ao carregar ClassificationService.")
        raise
    app.state.classification_service = cs

    # TextService (LLM puro para interpretação de texto) — ~3 GB
    ts = TextService()
    try:
        ts.load_model()
    except RuntimeError:
        logger.exception("Falha crítica ao carregar TextService.")
        raise
    app.state.text_service = ts

    _ensure_uploads_dir()
    yield
    # shutdown: liberar recursos se necessário

def _ensure_uploads_dir() -> None:
    """Cria o diretório uploads/ se não existir."""
    Path("uploads").mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="API IA",
    description=(
        "API de inteligência artificial para análise de imagens, transcrição de áudio "
        "e interpretação de texto.\n\n"
        "## Rotas disponíveis\n"
        "| Rota | Descrição |\n"
        "|------|-----------|\n"
        "| `POST /descreverImagem` | Descreve o conteúdo de uma imagem via modelo de visão (Qwen) |\n"
        "| `POST /extrairTextoImagem` | Extrai texto via OCR e identifica CPF, CNPJ, RG e cartão |\n"
        "| `POST /analisarDocumento` | Recebe arquivo, preserva layout com PP-StructureV3 e interpreta o documento |\n"
        "| `POST /analisarDocumentoInterpretado` | Alias compatível de análise e interpretação estrutural |\n"
        "| `POST /classificarImagem` | Detecta presença de conceitos via CLIP (true/false por task) |\n"
        "| `POST /verificarSeguranca` | Verifica se a imagem contém conteúdo sensível (NSFW/NSFL) |\n"
        "| `POST /interpretarTexto` | Extrai informações estruturadas de um texto via LLM (Groq) |\n"
        "| `POST /transcreverAudio` | Transcreve áudio para texto via Whisper |\n"
        "| `GET  /health` | Status de todos os serviços |\n"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url=None,
)
app.include_router(router,                   tags=["Áudio"])
app.include_router(health_router,            tags=["Sistema"])
app.include_router(vision_router,            tags=["Imagem"])
app.include_router(analysis_router,          tags=["Imagem"])
app.include_router(document_analysis_router, tags=["Documentos"])
app.include_router(classification_router,    tags=["Imagem"])
app.include_router(safety_router,            tags=["Imagem"])
app.include_router(text_interpretation_router, tags=["Texto"])


_IMAGE_ROUTE_PATHS = {"/extrairTextoImagem", "/descreverImagem", "/classificarImagem"}
_DOCUMENT_ROUTE_PATHS = {"/analisarDocumento", "/analisarDocumentoInterpretado"}


@app.exception_handler(RequestValidationError)
async def _image_validation_exception_handler(request: Request, exc: RequestValidationError):
    """Padroniza erros de multipart das rotas de imagem e documentos."""
    if request.url.path in _IMAGE_ROUTE_PATHS:
        return JSONResponse(status_code=400, content={"success": False, "error": MSG_IMAGE_INVALID})
    if request.url.path in _DOCUMENT_ROUTE_PATHS:
        return JSONResponse(status_code=400, content={"success": False, "error": MSG_DOCUMENT_INVALID})
    return await request_validation_exception_handler(request, exc)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
