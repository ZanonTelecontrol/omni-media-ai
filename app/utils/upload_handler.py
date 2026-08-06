import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import UploadFile

logger = logging.getLogger(__name__)

UPLOADS_DIR = Path("uploads")

# Extensões aceitas para áudio
ACCEPTED_EXTENSIONS = {"mp3", "wav", "ogg", "m4a", "flac"}

# Extensões aceitas para imagem
ACCEPTED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB


# ---------------------------------------------------------------------------
# Validação de áudio
# ---------------------------------------------------------------------------

def extract_extension(filename: str | None) -> str | None:
    """Extrai a extensão do nome do arquivo em minúsculas."""
    if not filename:
        return None
    ext = Path(filename).suffix.lstrip(".").lower()
    return ext if ext else None


def validate_extension(filename: str | None) -> str:
    """
    Valida extensão de áudio.

    Raises:
        ValueError: se extensão ausente ou não suportada.
    """
    ext = extract_extension(filename)
    if ext not in ACCEPTED_EXTENSIONS:
        raise ValueError(f"Extensão não suportada: {ext!r}")
    return ext


# ---------------------------------------------------------------------------
# Validação de imagem
# ---------------------------------------------------------------------------

def validate_image_extension(filename: str | None) -> str:
    """
    Valida extensão de imagem (case-insensitive).

    Raises:
        ValueError: se extensão ausente ou não suportada.
    """
    if not filename:
        raise ValueError("Nome de arquivo ausente.")
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext not in ACCEPTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Extensão não suportada: {ext!r}")
    return ext


def validate_magic_bytes(content: bytes) -> None:
    """
    Verifica magic bytes contra assinaturas de imagem (JPEG, PNG, WebP).

    Raises:
        ValueError: se nenhuma assinatura corresponder.
    """
    if content[:3] == b"\xFF\xD8\xFF":
        return
    if content[:8] == b"\x89PNG\r\n\x1a\n":
        return
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return
    raise ValueError("Conteúdo não corresponde a nenhum formato de imagem suportado.")


# ---------------------------------------------------------------------------
# Leitura, gravação e remoção de arquivos
# ---------------------------------------------------------------------------

async def read_and_validate_size(upload: UploadFile) -> bytes:
    """
    Lê os bytes do UploadFile e valida tamanho máximo.

    Raises:
        ValueError: se o tamanho exceder MAX_FILE_SIZE_BYTES.
    """
    file_content: bytes = await upload.read()
    if len(file_content) > MAX_FILE_SIZE_BYTES:
        raise ValueError("Arquivo excede 100 MB.")
    return file_content


def save_temp_file(file_content: bytes, extension: str) -> Path:
    """
    Grava o conteúdo em uploads/<uuid>.<extensão>.

    Raises:
        OSError: se a escrita falhar (disco cheio, permissão negada).
    """
    filename = f"{uuid.uuid4()}.{extension}"
    file_path = UPLOADS_DIR / filename
    file_path.write_bytes(file_content)
    return file_path


def remove_temp_file(file_path: Path | None) -> None:
    """Remove o arquivo temporário se ele existir. Não levanta exceção."""
    if file_path and file_path.exists():
        try:
            file_path.unlink()
        except Exception:
            logger.warning("Não foi possível remover arquivo temporário: %s", file_path)


# ---------------------------------------------------------------------------
# Pipeline de imagem
# ---------------------------------------------------------------------------

@asynccontextmanager
async def image_pipeline(upload: UploadFile, safety_service, usar_safety: bool = True):
    """
    Context manager que encapsula o pipeline comum das rotas de imagem:
      1. Valida extensão, tamanho e magic bytes
      2. Executa o Gate de Segurança (se usar_safety=True)
      3. Salva arquivo temporário em disco
      4. Garante remoção do arquivo temporário no finally

    Parâmetros:
      - upload: arquivo enviado pelo cliente
      - safety_service: instância do SafetyService
      - usar_safety: se False, pula o Gate de Segurança (padrão: True)

    Yields:
        dict com as chaves:
          - "response": JSONResponse pronta se o pipeline deve abortar, None caso contrário
          - "temp_path": Path do arquivo salvo
          - "content":   bytes originais
    """
    from app.utils.safety_gate import GateStatus, gate_failure_response, run_safety_gate, sensitive_response
    from app.utils.error_handlers import MSG_IMAGE_INVALID, MSG_IMAGE_ERROR
    from fastapi.responses import JSONResponse

    ctx: dict = {"response": None, "temp_path": None, "content": None}

    # 1 — Validação (extensão + tamanho + magic bytes)
    try:
        ext = validate_image_extension(upload.filename if upload else None)
        content = await read_and_validate_size(upload)
        validate_magic_bytes(content)
    except ValueError as exc:
        logger.warning("Validação de imagem falhou: %s", exc)
        ctx["response"] = JSONResponse(
            status_code=400,
            content={"success": False, "error": MSG_IMAGE_INVALID},
        )
        yield ctx
        return

    # 2 — Gate de Segurança (opcional)
    if usar_safety:
        gate = await run_safety_gate(safety_service, content)
        if gate.status is GateStatus.FAILED:
            ctx["response"] = gate_failure_response()
            yield ctx
            return
        if gate.status is GateStatus.SENSITIVE:
            ctx["response"] = sensitive_response(gate.category, gate.score)
            yield ctx
            return

    # 3 — Salva arquivo temporário
    try:
        temp_path = save_temp_file(content, ext)
    except OSError as exc:
        logger.exception("Falha de escrita em disco: %s", exc)
        ctx["response"] = JSONResponse(
            status_code=507,
            content={"success": False, "sensivel": False, "error": MSG_IMAGE_ERROR},
        )
        yield ctx
        return

    ctx["temp_path"] = temp_path
    ctx["content"] = content

    try:
        yield ctx
    finally:
        # 4 — Remoção garantida do arquivo temporário
        remove_temp_file(temp_path)
        if temp_path.exists():
            logger.error("Arquivo temporário não removido: %s", temp_path)
