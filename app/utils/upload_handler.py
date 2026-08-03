import os
import uuid
import logging
from pathlib import Path
from fastapi import UploadFile

logger = logging.getLogger(__name__)

UPLOADS_DIR = Path("uploads")
ACCEPTED_EXTENSIONS = {"mp3", "wav", "ogg", "m4a", "flac"}
MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB


def extract_extension(filename: str | None) -> str | None:
    """
    Extrai a extensão do nome do arquivo em minúsculas.
    Retorna None se o nome for None ou não tiver extensão.
    """
    if not filename:
        return None
    ext = Path(filename).suffix.lstrip(".").lower()
    return ext if ext else None


def validate_extension(filename: str | None) -> str:
    """
    Valida que o arquivo tem extensão pertencente ao ACCEPTED_EXTENSIONS.

    Returns:
        Extensão validada em minúsculas.

    Raises:
        ValueError: se extensão ausente ou não suportada.
    """
    ext = extract_extension(filename)
    if ext not in ACCEPTED_EXTENSIONS:
        raise ValueError(f"Extensão não suportada: {ext!r}")
    return ext


async def read_and_validate_size(upload: UploadFile) -> bytes:
    """
    Lê os bytes do UploadFile e valida tamanho máximo.

    Returns:
        Conteúdo binário do arquivo.

    Raises:
        ValueError: se o tamanho exceder MAX_FILE_SIZE_BYTES.
    """
    content: bytes = await upload.read()
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise ValueError("Arquivo excede 100 MB.")
    return content


def save_temp_file(content: bytes, extension: str) -> Path:
    """
    Grava o conteúdo em uploads/<uuid>.<extensão>.

    Returns:
        Path do arquivo gravado.

    Raises:
        OSError: se a escrita falhar (disco cheio, permissão negada).
    """
    filename = f"{uuid.uuid4()}.{extension}"
    path = UPLOADS_DIR / filename
    path.write_bytes(content)
    return path


def remove_temp_file(path: Path | None) -> None:
    """
    Remove o arquivo temporário se ele existir. Não levanta exceção.
    """
    if path and path.exists():
        try:
            path.unlink()
        except Exception:
            logger.warning("Não foi possível remover arquivo temporário: %s", path)
