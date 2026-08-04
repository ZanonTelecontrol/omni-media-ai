from pathlib import Path

ACCEPTED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


def validate_image_extension(filename: str | None) -> str:
    """
    Extrai e valida a extensão do nome do arquivo de imagem (case-insensitive).

    Returns:
        Extensão validada em minúsculas.

    Raises:
        ValueError: se extensão ausente ou não pertencente a ACCEPTED_IMAGE_EXTENSIONS.
    """
    if not filename:
        raise ValueError("Nome de arquivo ausente.")
    extension = Path(filename).suffix.lstrip(".").lower()
    if extension not in ACCEPTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Extensão não suportada: {extension!r}")
    return extension


def validate_magic_bytes(content: bytes) -> None:
    """
    Verifica os magic bytes do conteúdo contra assinaturas conhecidas de imagem:
      - JPEG: b'\\xFF\\xD8\\xFF'
      - PNG:  b'\\x89PNG\\r\\n\\x1a\\n' (8 bytes)
      - WebP: content[0:4] == b'RIFF' and content[8:12] == b'WEBP'

    Raises:
        ValueError: se nenhuma assinatura conhecida corresponder.
    """
    if content[:3] == b"\xFF\xD8\xFF":
        return
    if content[:8] == b"\x89PNG\r\n\x1a\n":
        return
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return
    raise ValueError("Conteúdo não corresponde a nenhum formato de imagem suportado.")
