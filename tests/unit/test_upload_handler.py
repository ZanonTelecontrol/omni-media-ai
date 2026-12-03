"""
Testes unitários para app/utils/upload_handler.py

Cobre:
  - extract_extension: nomes válidos, inválidos, None, sem extensão, extensão composta
  - validate_extension: formatos aceitos, formato inválido, None, sem extensão
  - save_temp_file: comportamento normal e propagação de OSError
  - remove_temp_file: arquivo existente, None, caminho inexistente, falha de remoção

Requirements: 1.3, 1.4, 1.5, 1.6, 1.7
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.utils.upload_handler import (
    ACCEPTED_EXTENSIONS,
    extract_extension,
    remove_temp_file,
    save_temp_file,
    validate_extension,
)


# ---------------------------------------------------------------------------
# extract_extension
# ---------------------------------------------------------------------------


class TestExtractExtension:
    def test_simple_valid_extension(self):
        assert extract_extension("audio.mp3") == "mp3"

    def test_uppercase_extension_lowercased(self):
        assert extract_extension("AUDIO.WAV") == "wav"

    def test_mixed_case_extension_lowercased(self):
        assert extract_extension("file.MP3") == "mp3"

    def test_none_returns_none(self):
        assert extract_extension(None) is None

    def test_empty_string_returns_none(self):
        assert extract_extension("") is None

    def test_no_extension_returns_none(self):
        assert extract_extension("noextension") is None

    def test_compound_extension_returns_last_part(self):
        # Path("archive.tar.gz").suffix == ".gz"
        assert extract_extension("archive.tar.gz") == "gz"

    def test_hidden_file_no_extension_returns_none(self):
        # Path(".hidden").suffix == "" → deve retornar None
        assert extract_extension(".hidden") is None

    def test_all_accepted_extensions_extracted(self):
        for ext in ACCEPTED_EXTENSIONS:
            assert extract_extension(f"file.{ext}") == ext

    def test_ogg_extension(self):
        assert extract_extension("recording.ogg") == "ogg"

    def test_m4a_extension(self):
        assert extract_extension("podcast.m4a") == "m4a"

    def test_flac_extension(self):
        assert extract_extension("music.flac") == "flac"


# ---------------------------------------------------------------------------
# validate_extension
# ---------------------------------------------------------------------------


class TestValidateExtension:
    @pytest.mark.parametrize("ext", sorted(ACCEPTED_EXTENSIONS))
    def test_accepted_extensions_pass(self, ext: str):
        filename = f"audio.{ext}"
        result = validate_extension(filename)
        assert result == ext

    @pytest.mark.parametrize("ext", sorted(ACCEPTED_EXTENSIONS))
    def test_accepted_extensions_uppercase_pass(self, ext: str):
        filename = f"audio.{ext.upper()}"
        result = validate_extension(filename)
        assert result == ext

    def test_invalid_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_extension("audio.mp4")

    def test_txt_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_extension("document.txt")

    def test_none_filename_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_extension(None)

    def test_empty_filename_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_extension("")

    def test_no_extension_raises_value_error(self):
        with pytest.raises(ValueError):
            validate_extension("audiofile")

    def test_returns_lowercase_extension(self):
        result = validate_extension("track.WAV")
        assert result == "wav"

    def test_oga_extension_accepted(self):
        assert validate_extension("whatsapp.oga") == "oga"

    def test_opus_extension_accepted(self):
        assert validate_extension("voice.opus") == "opus"

    def test_oga_uppercase_accepted(self):
        assert validate_extension("whatsapp.OGA") == "oga"


# ---------------------------------------------------------------------------
# save_temp_file
# ---------------------------------------------------------------------------


class TestSaveTempFile:
    def test_save_propagates_os_error(self):
        """Mock de write_bytes levantando OSError deve se propagar."""
        content = b"fake audio content"
        extension = "mp3"

        with patch("pathlib.Path.write_bytes", side_effect=OSError("disco cheio")):
            with pytest.raises(OSError):
                save_temp_file(content, extension)

    def test_save_returns_path_with_correct_extension(self, tmp_path: Path):
        """
        Verifica que o arquivo é gravado com a extensão correta.
        Usa o diretório resolvido pela configuração para gravar em temporário.
        """
        content = b"some bytes"
        extension = "wav"

        with patch("app.utils.upload_handler.get_uploads_dir", return_value=str(tmp_path)):
            result = save_temp_file(content, extension)

        assert result.suffix == f".{extension}"
        assert result.exists()
        assert result.read_bytes() == content

    def test_save_creates_unique_filenames(self, tmp_path: Path):
        """Cada chamada deve gerar um nome de arquivo diferente."""
        content = b"data"
        extension = "mp3"

        with patch("app.utils.upload_handler.get_uploads_dir", return_value=str(tmp_path)):
            path1 = save_temp_file(content, extension)
            path2 = save_temp_file(content, extension)

        assert path1 != path2


# ---------------------------------------------------------------------------
# remove_temp_file
# ---------------------------------------------------------------------------


class TestRemoveTempFile:
    def test_removes_existing_file(self, tmp_path: Path):
        """Arquivo existente deve ser removido sem exceção."""
        target = tmp_path / "audio.mp3"
        target.write_bytes(b"content")

        assert target.exists()
        remove_temp_file(target)
        assert not target.exists()

    def test_none_path_does_not_raise(self):
        """None como argumento não deve levantar exceção."""
        remove_temp_file(None)  # deve completar sem erro

    def test_nonexistent_path_does_not_raise(self, tmp_path: Path):
        """Caminho inexistente não deve levantar exceção."""
        nonexistent = tmp_path / "ghost.mp3"
        assert not nonexistent.exists()
        remove_temp_file(nonexistent)  # deve completar sem erro

    def test_removal_failure_logs_warning_and_does_not_raise(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        """
        Quando unlink falha, deve logar um warning e não levantar exceção.
        """
        target = tmp_path / "audio.wav"
        target.write_bytes(b"content")

        with caplog.at_level(logging.WARNING, logger="app.utils.upload_handler"):
            with patch.object(Path, "unlink", side_effect=PermissionError("sem permissão")):
                remove_temp_file(target)  # não deve levantar

        assert any("Não foi possível remover" in record.message for record in caplog.records)
