"""
Testes unitários para app/utils/image_upload_handler.py

Cobre:
  - validate_image_extension: extensões válidas (jpg, jpeg, png, webp), caixa alta
    (JPG, PNG), extensões não suportadas (bmp, gif, tiff), extensão ausente / None
  - validate_magic_bytes: JPEG válido, PNG válido, WebP válido, arquivo corrompido
    com extensão válida (magic bytes inválidos)

Requirements: 5.2, 5.3
"""

import pytest

from app.utils.image_upload_handler import (
    ACCEPTED_IMAGE_EXTENSIONS,
    validate_image_extension,
    validate_magic_bytes,
)

# ---------------------------------------------------------------------------
# Constantes de magic bytes
# ---------------------------------------------------------------------------

JPEG_MAGIC = b"\xFF\xD8\xFF"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
WEBP_MAGIC = b"RIFF\x00\x00\x00\x00WEBP"


# ---------------------------------------------------------------------------
# validate_image_extension
# ---------------------------------------------------------------------------


class TestValidateImageExtension:
    # --- extensões válidas em minúsculas ---

    def test_jpg_extension_accepted(self):
        result = validate_image_extension("photo.jpg")
        assert result == "jpg"

    def test_jpeg_extension_accepted(self):
        result = validate_image_extension("photo.jpeg")
        assert result == "jpeg"

    def test_png_extension_accepted(self):
        result = validate_image_extension("diagram.png")
        assert result == "png"

    def test_webp_extension_accepted(self):
        result = validate_image_extension("banner.webp")
        assert result == "webp"

    # --- extensões em caixa alta (case-insensitive) ---

    def test_jpg_uppercase_accepted_and_lowercased(self):
        result = validate_image_extension("photo.JPG")
        assert result == "jpg"

    def test_png_uppercase_accepted_and_lowercased(self):
        result = validate_image_extension("image.PNG")
        assert result == "png"

    def test_jpeg_uppercase_accepted_and_lowercased(self):
        result = validate_image_extension("scan.JPEG")
        assert result == "jpeg"

    def test_webp_uppercase_accepted_and_lowercased(self):
        result = validate_image_extension("banner.WEBP")
        assert result == "webp"

    def test_mixed_case_extension_accepted(self):
        result = validate_image_extension("photo.Jpg")
        assert result == "jpg"

    # --- todas as extensões aceitas via parametrize ---

    @pytest.mark.parametrize("ext", sorted(ACCEPTED_IMAGE_EXTENSIONS))
    def test_all_accepted_extensions_pass(self, ext: str):
        result = validate_image_extension(f"file.{ext}")
        assert result == ext

    @pytest.mark.parametrize("ext", sorted(ACCEPTED_IMAGE_EXTENSIONS))
    def test_all_accepted_extensions_uppercase_pass(self, ext: str):
        result = validate_image_extension(f"file.{ext.upper()}")
        assert result == ext

    # --- extensões não suportadas ---

    def test_bmp_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension("image.bmp")

    def test_gif_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension("animation.gif")

    def test_tiff_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension("scan.tiff")

    def test_mp4_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension("video.mp4")

    def test_txt_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension("readme.txt")

    # --- ausência de extensão / filename inválido ---

    def test_none_filename_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension(None)

    def test_empty_string_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension("")

    def test_filename_without_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_image_extension("imagefile")

    # --- valor de retorno ---

    def test_returns_lowercase_string(self):
        result = validate_image_extension("photo.JPG")
        assert isinstance(result, str)
        assert result == result.lower()


# ---------------------------------------------------------------------------
# validate_magic_bytes
# ---------------------------------------------------------------------------


class TestValidateMagicBytes:
    # --- formatos válidos ---

    def test_jpeg_magic_bytes_accepted(self):
        content = JPEG_MAGIC + b"\x00" * 100
        validate_magic_bytes(content)  # não deve levantar

    def test_png_magic_bytes_accepted(self):
        content = PNG_MAGIC + b"\x00" * 100
        validate_magic_bytes(content)  # não deve levantar

    def test_webp_magic_bytes_accepted(self):
        content = WEBP_MAGIC + b"\x00" * 100
        validate_magic_bytes(content)  # não deve levantar

    # --- arquivo corrompido com extensão válida (magic bytes inválidos) ---

    def test_corrupted_content_raises_value_error(self):
        """Conteúdo aleatório sem magic bytes conhecidos deve ser rejeitado."""
        content = b"\x00\x01\x02\x03" + b"x" * 100
        with pytest.raises(ValueError):
            validate_magic_bytes(content)

    def test_empty_bytes_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_magic_bytes(b"")

    def test_partial_jpeg_magic_raises_value_error(self):
        """Apenas 2 dos 3 bytes JPEG não deve ser aceito."""
        content = b"\xFF\xD8\x00" + b"\x00" * 100
        with pytest.raises(ValueError):
            validate_magic_bytes(content)

    def test_partial_png_magic_raises_value_error(self):
        """Primeiros 7 bytes PNG mas oitavo incorreto não deve ser aceito."""
        content = b"\x89PNG\r\n\x1a\xFF" + b"\x00" * 100
        with pytest.raises(ValueError):
            validate_magic_bytes(content)

    def test_webp_riff_without_webp_marker_raises_value_error(self):
        """RIFF sem marcador WEBP nos bytes 8-11 não deve ser aceito."""
        content = b"RIFF\x00\x00\x00\x00AVI " + b"\x00" * 100
        with pytest.raises(ValueError):
            validate_magic_bytes(content)

    def test_bmp_magic_raises_value_error(self):
        """BMP (BM) não é um formato suportado."""
        content = b"BM" + b"\x00" * 100
        with pytest.raises(ValueError):
            validate_magic_bytes(content)

    def test_gif_magic_raises_value_error(self):
        """GIF não é um formato suportado."""
        content = b"GIF89a" + b"\x00" * 100
        with pytest.raises(ValueError):
            validate_magic_bytes(content)

    def test_plain_text_raises_value_error(self):
        """Texto simples não corresponde a nenhum formato de imagem."""
        content = b"Hello, world!" + b"\x00" * 50
        with pytest.raises(ValueError):
            validate_magic_bytes(content)

    # --- retorno ---

    def test_valid_jpeg_returns_none(self):
        """validate_magic_bytes deve retornar None para JPEG válido."""
        content = JPEG_MAGIC + b"\x00" * 50
        result = validate_magic_bytes(content)
        assert result is None

    def test_valid_png_returns_none(self):
        result = validate_magic_bytes(PNG_MAGIC + b"\x00" * 50)
        assert result is None

    def test_valid_webp_returns_none(self):
        result = validate_magic_bytes(WEBP_MAGIC + b"\x00" * 50)
        assert result is None

    # --- mensagem de erro informativa ---

    def test_value_error_message_is_descriptive(self):
        content = b"\x00" * 20
        with pytest.raises(ValueError, match="(?i)(formato|suportado|imagem|corresponde)"):
            validate_magic_bytes(content)
