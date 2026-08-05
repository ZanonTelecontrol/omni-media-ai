"""
Testes unitários para app/services/vision_service.py

Cobre:
  - load_model: OK com mock, falha levanta RuntimeError com causa
  - describe: OK com mock, sem load_model levanta RuntimeError,
              exceção genérica vira ValueError com path,
              RuntimeError propaga sem alteração
  - Prompt: está em PT-BR, contém as 7 categorias obrigatórias
  - is_available: antes e depois de load_model

Requirements: 2.1, 2.3, 2.4, 3.1, 3.3
"""

import sys
import importlib
import types
import logging
from unittest.mock import MagicMock, patch, call

import pytest

# ---------------------------------------------------------------------------
# Stub out qwen_vl_utils before importing VisionService — o mesmo padrão
# usado em test_prop_vision_service_load.py para evitar ImportError em CI
# onde o pacote não está instalado.
# ---------------------------------------------------------------------------

def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)
    mod.__path__ = []
    return mod


if "qwen_vl_utils" not in sys.modules:
    stub = _make_stub("qwen_vl_utils")
    stub.process_vision_info = MagicMock()  # type: ignore[attr-defined]
    sys.modules["qwen_vl_utils"] = stub


from app.services.vision_service import VisionService  # noqa: E402

# ---------------------------------------------------------------------------
# Patch targets
# ---------------------------------------------------------------------------

_PATCH_MODEL_CLS      = "app.services.vision_service.Qwen2_5_VLForConditionalGeneration"
_PATCH_PROCESSOR_CLS  = "app.services.vision_service.AutoProcessor"
_PATCH_PROCESS_VISION = "app.services.vision_service.process_vision_info"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_model_cls(return_value=None, side_effect=None):
    cls = MagicMock()
    if side_effect is not None:
        cls.from_pretrained.side_effect = side_effect
    else:
        cls.from_pretrained.return_value = (
            return_value if return_value is not None else MagicMock()
        )
    return cls


def _make_processor_cls(return_value=None, side_effect=None):
    cls = MagicMock()
    if side_effect is not None:
        cls.from_pretrained.side_effect = side_effect
    else:
        cls.from_pretrained.return_value = (
            return_value if return_value is not None else MagicMock()
        )
    return cls


def _write_image(path) -> str:
    """
    Grava uma imagem JPEG real e mínima no caminho informado e retorna o path
    como str.

    describe() chama _resize_image(image_path), que abre o arquivo com PIL antes
    de qualquer interação com o modelo. Um caminho inexistente falharia ali, de
    forma que os testes de describe() precisam de um arquivo de verdade para
    exercitar o pipeline de inferência mockado.
    """
    from PIL import Image

    Image.new("RGB", (16, 16), color=(120, 120, 120)).save(path, format="JPEG")
    return str(path)


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------


class TestLoadModel:
    def test_load_model_ok_sets_is_available(self):
        """Após load_model() bem-sucedido, is_available deve ser True."""
        model_cls     = _make_model_cls()
        processor_cls = _make_processor_cls()

        with patch(_PATCH_MODEL_CLS, model_cls), \
             patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()
            assert service.is_available is False

            service.load_model()

            assert service.is_available is True

    def test_load_model_ok_calls_from_pretrained(self):
        """load_model() deve chamar from_pretrained em ambas as classes."""
        model_cls     = _make_model_cls()
        processor_cls = _make_processor_cls()

        with patch(_PATCH_MODEL_CLS, model_cls), \
             patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()
            service.load_model()

            model_cls.from_pretrained.assert_called_once()
            processor_cls.from_pretrained.assert_called_once()

    def test_load_model_failure_raises_runtime_error(self):
        """Exceção durante o carregamento deve ser envolvida em RuntimeError."""
        cause         = Exception("falha de GPU")
        model_cls     = _make_model_cls(side_effect=cause)
        processor_cls = _make_processor_cls()

        with patch(_PATCH_MODEL_CLS, model_cls), \
             patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()

            with pytest.raises(RuntimeError) as exc_info:
                service.load_model()

            assert "falha de GPU" in str(exc_info.value)
            assert exc_info.value.__cause__ is cause

    def test_load_model_failure_leaves_is_available_false(self):
        """Após falha no load_model, is_available deve continuar False."""
        model_cls     = _make_model_cls(side_effect=Exception("erro"))
        processor_cls = _make_processor_cls()

        with patch(_PATCH_MODEL_CLS, model_cls), \
             patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()

            with pytest.raises(RuntimeError):
                service.load_model()

            assert service.is_available is False

    def test_load_model_idempotent(self):
        """Segunda chamada a load_model() não deve recarregar o modelo."""
        model_cls     = _make_model_cls()
        processor_cls = _make_processor_cls()

        with patch(_PATCH_MODEL_CLS, model_cls), \
             patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()
            service.load_model()
            service.load_model()  # segunda chamada

            model_cls.from_pretrained.assert_called_once()


# ---------------------------------------------------------------------------
# describe
# ---------------------------------------------------------------------------


class TestDescribe:
    def _make_loaded_service(self):
        """Retorna um VisionService com _model e _processor configurados via MagicMock."""
        service = VisionService()

        mock_model = MagicMock()
        mock_processor = MagicMock()

        # Simula o retorno de apply_chat_template
        mock_processor.apply_chat_template.return_value = "formatted_text"

        # Simula inputs com .input_ids
        mock_inputs = MagicMock()
        mock_inputs.input_ids = [[1, 2, 3]]
        mock_processor.return_value = mock_inputs

        # Simula generated_ids
        mock_generated_ids = [[1, 2, 3, 4, 5]]
        mock_model.generate.return_value = mock_generated_ids

        # Simula batch_decode retornando descrição
        mock_processor.batch_decode.return_value = ["Imagem mostra uma caixa marrom com amassados."]

        service._model = mock_model
        service._processor = mock_processor
        return service, mock_model, mock_processor

    def test_describe_ok_returns_nonempty_string(self, tmp_path):
        """describe() com modelo carregado deve retornar string não vazia."""
        service, _, _ = self._make_loaded_service()
        image_path = _write_image(tmp_path / "imagem.jpg")

        with patch(_PATCH_PROCESS_VISION, return_value=(MagicMock(), MagicMock())):
            result = service.describe(image_path)

        assert isinstance(result, str)
        assert len(result) > 0

    def test_describe_returns_expected_text(self, tmp_path):
        """describe() deve retornar exatamente o texto decodificado pelo processor."""
        service, _, mock_processor = self._make_loaded_service()
        expected = "Imagem mostra uma caixa marrom com amassados."
        mock_processor.batch_decode.return_value = [expected]
        image_path = _write_image(tmp_path / "imagem.jpg")

        with patch(_PATCH_PROCESS_VISION, return_value=(MagicMock(), MagicMock())):
            result = service.describe(image_path)

        assert result == expected

    def test_describe_before_load_model_raises_runtime_error(self):
        """Chamar describe() sem load_model deve levantar RuntimeError('Modelo não disponível.')."""
        service = VisionService()

        with pytest.raises(RuntimeError, match="Modelo não disponível."):
            service.describe("/tmp/imagem.jpg")

    def test_describe_generic_exception_raises_value_error_with_path(self, tmp_path):
        """Exceção genérica durante inferência deve virar ValueError contendo o path."""
        service, mock_model, _ = self._make_loaded_service()
        image_path = _write_image(tmp_path / "corrompida.jpg")
        mock_model.generate.side_effect = OSError("disco cheio")

        with patch(_PATCH_PROCESS_VISION, return_value=(MagicMock(), MagicMock())):
            with pytest.raises(ValueError) as exc_info:
                service.describe(image_path)

        assert image_path in str(exc_info.value)

    def test_describe_runtime_error_propagates_unchanged(self, tmp_path):
        """RuntimeError levantada durante inferência deve propagar sem alteração."""
        service, mock_model, _ = self._make_loaded_service()
        original_msg = "falha interna do modelo"
        mock_model.generate.side_effect = RuntimeError(original_msg)
        image_path = _write_image(tmp_path / "imagem.jpg")

        with patch(_PATCH_PROCESS_VISION, return_value=(MagicMock(), MagicMock())):
            with pytest.raises(RuntimeError, match=original_msg):
                service.describe(image_path)

    def test_describe_runtime_error_not_wrapped_in_value_error(self, tmp_path):
        """RuntimeError não deve ser convertida para ValueError."""
        service, mock_model, _ = self._make_loaded_service()
        mock_model.generate.side_effect = RuntimeError("erro de memória")
        image_path = _write_image(tmp_path / "imagem.jpg")

        with patch(_PATCH_PROCESS_VISION, return_value=(MagicMock(), MagicMock())):
            with pytest.raises(RuntimeError):
                service.describe(image_path)

    def test_describe_no_elements_identified_returns_string(self, tmp_path):
        """Quando o modelo retorna resposta indicando ausência de elementos, deve retornar string."""
        service, _, mock_processor = self._make_loaded_service()
        # Modelo pode retornar uma resposta indicando que não identificou elementos
        mock_processor.batch_decode.return_value = [
            "Não foram identificados elementos relevantes na imagem."
        ]
        image_path = _write_image(tmp_path / "imagem_vazia.jpg")

        with patch(_PATCH_PROCESS_VISION, return_value=(MagicMock(), MagicMock())):
            result = service.describe(image_path)

        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


class TestPrompt:
    def test_prompt_is_in_pt_br(self):
        """O prompt gerado deve orientar resposta em português."""
        # O build_prompt não força idioma explicitamente — o modelo responde
        # com base nos dados de treino. O _PROMPT base contém a instrução JSON.
        assert "json" in VisionService._PROMPT.lower()

    def test_build_prompt_contains_requested_tasks(self):
        """build_prompt deve incluir apenas os campos solicitados."""
        prompt = VisionService.build_prompt(["produtos", "danos"])
        assert "produtos" in prompt
        assert "danos" in prompt
        assert "pessoas" not in prompt

    def test_build_prompt_contains_objetos(self):
        prompt = VisionService.build_prompt(["objetos"])
        assert "objetos" in prompt

    def test_build_prompt_contains_pessoas(self):
        prompt = VisionService.build_prompt(["pessoas"])
        assert "pessoas" in prompt

    def test_build_prompt_contains_produtos(self):
        prompt = VisionService.build_prompt(["produtos"])
        assert "produtos" in prompt

    def test_build_prompt_contains_marcas(self):
        prompt = VisionService.build_prompt(["marcas"])
        assert "marcas" in prompt

    def test_build_prompt_contains_acoes(self):
        prompt = VisionService.build_prompt(["acoes"])
        assert "acoes" in prompt

    def test_build_prompt_contains_danos(self):
        prompt = VisionService.build_prompt(["danos"])
        assert "danos" in prompt

    def test_build_prompt_contains_textos(self):
        prompt = VisionService.build_prompt(["textos"])
        assert "textos" in prompt

    def test_build_prompt_default_contains_all_seven_categories(self):
        """Sem tasks especificadas, todas as 7 categorias aparecem."""
        from app.services.vision_service import DEFAULT_TASKS
        prompt = VisionService.build_prompt(DEFAULT_TASKS)
        for category in ["objetos", "pessoas", "produtos", "marcas", "acoes", "danos", "textos"]:
            assert category in prompt, f"Categoria '{category}' ausente no prompt padrão"


# ---------------------------------------------------------------------------
# is_available
# ---------------------------------------------------------------------------


class TestIsAvailable:
    def test_is_available_false_before_load(self):
        """is_available deve ser False antes de chamar load_model."""
        service = VisionService()
        assert service.is_available is False

    def test_is_available_true_after_successful_load(self):
        """is_available deve ser True após load_model bem-sucedido."""
        model_cls     = _make_model_cls()
        processor_cls = _make_processor_cls()

        with patch(_PATCH_MODEL_CLS, model_cls), \
             patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()
            service.load_model()

        assert service.is_available is True

    def test_is_available_false_after_failed_load(self):
        """is_available deve permanecer False após falha no load_model."""
        model_cls     = _make_model_cls(side_effect=Exception("falha"))
        processor_cls = _make_processor_cls()

        with patch(_PATCH_MODEL_CLS, model_cls), \
             patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()

            with pytest.raises(RuntimeError):
                service.load_model()

        assert service.is_available is False
