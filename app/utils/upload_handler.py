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
    file_extension = Path(filename).suffix.lstrip(".").lower()
    return file_extension if file_extension else None


def validate_extension(filename: str | None) -> str:
    """
    Valida que o arquivo tem extensão pertencente ao ACCEPTED_EXTENSIONS.

    Returns:
        Extensão validada em minúsculas.

    Raises:
        ValueError: se extensão ausente ou não suportada.
    """
    file_extension = extract_extension(filename)
    if file_extension not in ACCEPTED_EXTENSIONS:
        raise ValueError(f"Extensão não suportada: {file_extension!r}")
    return file_extension


async def read_and_validate_size(upload: UploadFile) -> bytes:
    """
    Lê os bytes do UploadFile e valida tamanho máximo.

    Returns:
        Conteúdo binário do arquivo.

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

    Returns:
        Path do arquivo gravado.

    Raises:
        OSError: se a escrita falhar (disco cheio, permissão negada).
    """
    filename = f"{uuid.uuid4()}.{extension}"
    file_path = UPLOADS_DIR / filename
    file_path.write_bytes(file_content)
    return file_path


def remove_temp_file(file_path: Path | None) -> None:
    """
    Remove o arquivo temporário se ele existir. Não levanta exceção.
    """
    if file_path and file_path.exists():
        try:
            file_path.unlink()
        except Exception:
            logger.warning("Não foi possível remover arquivo temporário: %s", file_path)
