"""
Teste de regressão (tripwire) para módulos preexistentes preservados.

Cobre:
  - hash SHA-256 do conteúdo de document_extractor.py, image_upload_handler.py,
    upload_handler.py e vision_service.py, fixado como constante para
    detectar qualquer alteração futura (intencional ou acidental) — R12.1
  - presença (e identidade de objeto) dos símbolos reutilizados pelos routers
    (app.routes.analysis e app.routes.vision) nos módulos originais,
    garantindo que os routers de fato reutilizam as funções preexistentes
    em vez de reimplementá-las — R12.2, R12.3, R12.5, R12.6

Requirements: 8.9, 10.4, 11.8, 11.9, 12.1, 12.2, 12.3, 12.5, 12.6

NOTA IMPORTANTE sobre os hashes fixados abaixo:
  Os hashes em EXPECTED_HASHES foram calculados a partir do conteúdo dos
  arquivos NO MOMENTO desta tarefa (19.5). Eles não representam um "antes"
  histórico registrado anteriormente — servem como um marco (pin) a partir
  de agora. Qualquer alteração futura e intencional a um desses arquivos
  DEVE vir acompanhada da atualização deliberada da constante correspondente
  aqui. Se este teste falhar sem que você tenha alterado deliberadamente um
  desses arquivos, trata-se de uma regressão acidental.
"""

import hashlib
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[2] / "app"

DOCUMENT_EXTRACTOR_PATH = APP_DIR / "utils" / "document_extractor.py"
IMAGE_UPLOAD_HANDLER_PATH = APP_DIR / "utils" / "image_upload_handler.py"
UPLOAD_HANDLER_PATH = APP_DIR / "utils" / "upload_handler.py"
VISION_SERVICE_PATH = APP_DIR / "services" / "vision_service.py"

# Hashes SHA-256 fixados (pin) do conteúdo dos arquivos preservados,
# calculados nesta tarefa (19.5). Ver nota no docstring do módulo.
EXPECTED_HASHES = {
    DOCUMENT_EXTRACTOR_PATH: "23395e49f05452e5e59101fa0b3ae2c3b7616c2791f47340225f80db7fd19c44",
    IMAGE_UPLOAD_HANDLER_PATH: "dbc0945e277dc8cc4df6b14b109ea15f6ad6677ed6422f30f8e4314d25148454",
    UPLOAD_HANDLER_PATH: "85b56ffe6cea542956d913fdeed09167dd34f872fabf20f627e957e42e928739",
    VISION_SERVICE_PATH: "2660d62b928edcacacabbe26898e4fd7dcfc8c1f40d067aeae9ed5f99adb1643",
}


def _sha256_of(file_path: Path) -> str:
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


class TestPreservedModuleHashes:
    def test_document_extractor_hash_unchanged(self):
        """O conteúdo de document_extractor.py não deve ter mudado desde esta tarefa."""
        assert DOCUMENT_EXTRACTOR_PATH.is_file(), f"Arquivo não encontrado: {DOCUMENT_EXTRACTOR_PATH}"
        actual = _sha256_of(DOCUMENT_EXTRACTOR_PATH)
        assert actual == EXPECTED_HASHES[DOCUMENT_EXTRACTOR_PATH], (
            f"document_extractor.py foi alterado (hash atual={actual}). "
            "Se a alteração foi intencional, atualize EXPECTED_HASHES."
        )

    def test_image_upload_handler_hash_unchanged(self):
        """O conteúdo de image_upload_handler.py não deve ter mudado desde esta tarefa."""
        assert IMAGE_UPLOAD_HANDLER_PATH.is_file(), f"Arquivo não encontrado: {IMAGE_UPLOAD_HANDLER_PATH}"
        actual = _sha256_of(IMAGE_UPLOAD_HANDLER_PATH)
        assert actual == EXPECTED_HASHES[IMAGE_UPLOAD_HANDLER_PATH], (
            f"image_upload_handler.py foi alterado (hash atual={actual}). "
            "Se a alteração foi intencional, atualize EXPECTED_HASHES."
        )

    def test_upload_handler_hash_unchanged(self):
        """O conteúdo de upload_handler.py não deve ter mudado desde esta tarefa."""
        assert UPLOAD_HANDLER_PATH.is_file(), f"Arquivo não encontrado: {UPLOAD_HANDLER_PATH}"
        actual = _sha256_of(UPLOAD_HANDLER_PATH)
        assert actual == EXPECTED_HASHES[UPLOAD_HANDLER_PATH], (
            f"upload_handler.py foi alterado (hash atual={actual}). "
            "Se a alteração foi intencional, atualize EXPECTED_HASHES."
        )

    def test_vision_service_hash_unchanged(self):
        """O conteúdo de vision_service.py não deve ter mudado desde esta tarefa."""
        assert VISION_SERVICE_PATH.is_file(), f"Arquivo não encontrado: {VISION_SERVICE_PATH}"
        actual = _sha256_of(VISION_SERVICE_PATH)
        assert actual == EXPECTED_HASHES[VISION_SERVICE_PATH], (
            f"vision_service.py foi alterado (hash atual={actual}). "
            "Se a alteração foi intencional, atualize EXPECTED_HASHES."
        )


class TestReusedSymbolsInAnalysisRouter:
    """
    app.routes.analysis deve reutilizar (por identidade de objeto, não
    reimplementação) as funções de image_upload_handler.py,
    upload_handler.py e document_extractor.py.
    """

    def test_analysis_router_reuses_image_upload_handler_symbols(self):
        import app.routes.analysis as analysis_module
        import app.utils.image_upload_handler as image_upload_handler_module

        for name in ("validate_image_extension", "validate_magic_bytes"):
            assert hasattr(analysis_module, name), (
                f"app.routes.analysis deveria expor '{name}' (reutilizado de image_upload_handler)"
            )
            assert getattr(analysis_module, name) is getattr(image_upload_handler_module, name), (
                f"app.routes.analysis.{name} deveria ser o MESMO objeto que "
                f"app.utils.image_upload_handler.{name}"
            )

    def test_analysis_router_reuses_upload_handler_symbols(self):
        import app.routes.analysis as analysis_module
        import app.utils.upload_handler as upload_handler_module

        for name in ("read_and_validate_size", "save_temp_file", "remove_temp_file"):
            assert hasattr(analysis_module, name), (
                f"app.routes.analysis deveria expor '{name}' (reutilizado de upload_handler)"
            )
            assert getattr(analysis_module, name) is getattr(upload_handler_module, name), (
                f"app.routes.analysis.{name} deveria ser o MESMO objeto que "
                f"app.utils.upload_handler.{name}"
            )

    def test_analysis_router_reuses_document_extractor_symbol(self):
        import app.routes.analysis as analysis_module
        import app.utils.document_extractor as document_extractor_module

        assert hasattr(analysis_module, "extract_documents"), (
            "app.routes.analysis deveria expor 'extract_documents' (reutilizado de document_extractor)"
        )
        assert analysis_module.extract_documents is document_extractor_module.extract_documents, (
            "app.routes.analysis.extract_documents deveria ser o MESMO objeto que "
            "app.utils.document_extractor.extract_documents"
        )


class TestReusedSymbolsInVisionRouter:
    """
    app.routes.vision deve reutilizar (por identidade de objeto) as funções
    de image_upload_handler.py e upload_handler.py. Diferente de
    analysis.py, vision.py NÃO usa document_extractor nem classify_image_type.
    """

    def test_vision_router_reuses_image_upload_handler_symbols(self):
        import app.routes.vision as vision_module
        import app.utils.image_upload_handler as image_upload_handler_module

        for name in ("validate_image_extension", "validate_magic_bytes"):
            assert hasattr(vision_module, name), (
                f"app.routes.vision deveria expor '{name}' (reutilizado de image_upload_handler)"
            )
            assert getattr(vision_module, name) is getattr(image_upload_handler_module, name), (
                f"app.routes.vision.{name} deveria ser o MESMO objeto que "
                f"app.utils.image_upload_handler.{name}"
            )

    def test_vision_router_reuses_upload_handler_symbols(self):
        import app.routes.vision as vision_module
        import app.utils.upload_handler as upload_handler_module

        for name in ("read_and_validate_size", "save_temp_file", "remove_temp_file"):
            assert hasattr(vision_module, name), (
                f"app.routes.vision deveria expor '{name}' (reutilizado de upload_handler)"
            )
            assert getattr(vision_module, name) is getattr(upload_handler_module, name), (
                f"app.routes.vision.{name} deveria ser o MESMO objeto que "
                f"app.utils.upload_handler.{name}"
            )

    def test_vision_router_does_not_use_document_extractor(self):
        """
        vision.py não deve reutilizar extract_documents nem classify_image_type
        (esses símbolos são exclusivos do pipeline de análise de documentos).
        """
        import app.routes.vision as vision_module

        assert not hasattr(vision_module, "extract_documents"), (
            "app.routes.vision não deveria expor 'extract_documents'"
        )
        assert not hasattr(vision_module, "classify_image_type"), (
            "app.routes.vision não deveria expor 'classify_image_type'"
        )
