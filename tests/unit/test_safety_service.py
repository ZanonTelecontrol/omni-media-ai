"""
Testes unitários para app/services/safety_service.py

Cobre:
  - load_model(): a variante configurada em SAFETY_MODEL_VARIANT é a que é
    solicitada ao hub, e a sessão ONNX é criada com intra_op_num_threads = 4
    (R3.6)
  - load_model(): idempotência — a mesma InferenceSession é reutilizada entre
    chamadas, sem novo download (R3.6)
  - O módulo não importa nenhum símbolo de fastapi nem de starlette (R3.13)
  - classify(): bytes vazios ou indecodificáveis levantam ValueError (R3.14)

Nenhum modelo real é carregado: `hf_hub_download` e `ort` são substituídos no
namespace de app.services.safety_service.

Requirements: 3.6, 3.13, 3.14
"""

import ast
import inspect
from unittest.mock import MagicMock, patch

import pytest

from app.services import safety_service as svc_module
from app.services.safety_service import SafetyService

# ---------------------------------------------------------------------------
# Patch targets — sempre no namespace do módulo sob teste
# ---------------------------------------------------------------------------

_PATCH_HUB_DOWNLOAD = "app.services.safety_service.hf_hub_download"
_PATCH_ORT = "app.services.safety_service.ort"
_PATCH_VARIANT = "app.services.safety_service.get_safety_model_variant"

VARIANTS = ("xs", "s", "m", "l")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ort_stub(input_name: str = "pixel_values"):
    """
    Devolve `(ort_stub, options, session)` — um substituto para o módulo
    `onnxruntime` cujo `InferenceSession` retorna sempre a mesma sessão, para
    que a identidade da sessão possa ser verificada entre chamadas.
    """
    ort_stub = MagicMock(name="ort")

    options = MagicMock(name="SessionOptions")
    ort_stub.SessionOptions.return_value = options

    graph_input = MagicMock()
    graph_input.name = input_name

    session = MagicMock(name="InferenceSession")
    session.get_inputs.return_value = [graph_input]
    ort_stub.InferenceSession.return_value = session

    return ort_stub, options, session


def _loaded_service(variant: str = "s"):
    """
    Devolve `(service, ort_stub, session, hub)` com `load_model()` já concluído
    sobre os dubles — `is_available` é True e nenhum byte de modelo real foi
    tocado.
    """
    ort_stub, _options, session = _make_ort_stub()
    hub = MagicMock(return_value="/cache/modelo.onnx")

    service = SafetyService()
    with patch(_PATCH_HUB_DOWNLOAD, hub), patch(_PATCH_ORT, ort_stub), patch(
        _PATCH_VARIANT, return_value=variant
    ):
        service.load_model()

    return service, ort_stub, session, hub


# ---------------------------------------------------------------------------
# R3.6 — a variante configurada é a variante solicitada ao hub
# ---------------------------------------------------------------------------


class TestLoadModelRequestsConfiguredVariant:
    @pytest.mark.parametrize("variant", VARIANTS)
    def test_hub_download_receives_repo_and_filename_of_variant(self, variant):
        """
        load_model() deve pedir ao hub exatamente o repo e o arquivo .onnx da
        variante devolvida por get_safety_model_variant().
        Requirements: 3.6
        """
        _service, _ort_stub, _session, hub = _loaded_service(variant)

        hub.assert_called_once_with(
            repo_id=f"OwenElliott/image-safety-classifier-{variant}",
            filename=f"onnx/image-safety-classifier-{variant}.onnx",
        )

    def test_variant_is_read_at_load_time(self):
        """
        A variante é resolvida dentro de load_model(), não em tempo de import:
        instanciar o serviço não deve consultar a configuração.
        Requirements: 3.6
        """
        ort_stub, _options, _session = _make_ort_stub()
        variant_reader = MagicMock(return_value="l")

        with patch(_PATCH_HUB_DOWNLOAD, MagicMock(return_value="/cache/m.onnx")), patch(
            _PATCH_ORT, ort_stub
        ), patch(_PATCH_VARIANT, variant_reader):
            service = SafetyService()
            variant_reader.assert_not_called()

            service.load_model()

            variant_reader.assert_called_once()

    def test_inference_session_receives_downloaded_path(self):
        """
        A InferenceSession deve ser aberta sobre o caminho devolvido pelo hub,
        e não sobre um caminho construído no serviço.
        Requirements: 3.6
        """
        ort_stub, options, _session = _make_ort_stub()
        model_path = "/cache/hub/image-safety-classifier-s.onnx"

        service = SafetyService()
        with patch(_PATCH_HUB_DOWNLOAD, MagicMock(return_value=model_path)), patch(
            _PATCH_ORT, ort_stub
        ), patch(_PATCH_VARIANT, return_value="s"):
            service.load_model()

        ort_stub.InferenceSession.assert_called_once_with(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def test_intra_op_num_threads_is_four(self):
        """
        A sessão é aberta com intra_op_num_threads = 4, preservando threads
        para o VisionService no Hardware de Referência.
        Requirements: 3.6
        """
        ort_stub, options, _session = _make_ort_stub()

        service = SafetyService()
        with patch(_PATCH_HUB_DOWNLOAD, MagicMock(return_value="/cache/m.onnx")), patch(
            _PATCH_ORT, ort_stub
        ), patch(_PATCH_VARIANT, return_value="s"):
            service.load_model()

        assert options.intra_op_num_threads == 4

    def test_is_available_false_before_load_and_true_after(self):
        """
        is_available acompanha a existência da sessão: False antes do primeiro
        load_model(), True depois de concluir sem exceção.
        Requirements: 3.6
        """
        assert SafetyService().is_available is False

        service, _ort_stub, _session, _hub = _loaded_service()

        assert service.is_available is True


# ---------------------------------------------------------------------------
# R3.6 — instância única do modelo: a sessão é reutilizada entre chamadas
# ---------------------------------------------------------------------------


class TestLoadModelKeepsSingleSession:
    def test_second_load_model_does_not_download_again(self):
        """
        Com o modelo já carregado, load_model() retorna sem pedir o artefato ao
        hub novamente.
        Requirements: 3.6
        """
        service, ort_stub, _session, hub = _loaded_service()

        with patch(_PATCH_HUB_DOWNLOAD, hub), patch(_PATCH_ORT, ort_stub), patch(
            _PATCH_VARIANT, return_value="s"
        ):
            service.load_model()
            service.load_model()

        hub.assert_called_once()

    def test_session_object_is_reused_across_load_model_calls(self):
        """
        A sessão em memória após várias chamadas de load_model() é o mesmo
        objeto criado na primeira: uma única instância do modelo por serviço.
        Requirements: 3.6
        """
        service, ort_stub, session, hub = _loaded_service()
        first_session = service._session
        assert first_session is session

        with patch(_PATCH_HUB_DOWNLOAD, hub), patch(_PATCH_ORT, ort_stub), patch(
            _PATCH_VARIANT, return_value="s"
        ):
            service.load_model()

        assert service._session is first_session
        ort_stub.InferenceSession.assert_called_once()

    def test_idempotent_load_does_not_change_is_available(self):
        """
        A segunda chamada não altera is_available, mesmo com a configuração de
        variante mudando entre as chamadas.
        Requirements: 3.6
        """
        service, ort_stub, _session, hub = _loaded_service("s")

        with patch(_PATCH_HUB_DOWNLOAD, hub), patch(_PATCH_ORT, ort_stub), patch(
            _PATCH_VARIANT, return_value="l"
        ):
            service.load_model()

        assert service.is_available is True
        hub.assert_called_once()

    def test_two_services_have_independent_sessions(self):
        """
        A instância única é por serviço: dois SafetyService distintos carregam
        cada um a sua sessão, sem estado global compartilhado.
        Requirements: 3.6
        """
        ort_stub, _options, _session = _make_ort_stub()

        def _new_session(*_args, **_kwargs):
            graph_input = MagicMock()
            graph_input.name = "pixel_values"
            session = MagicMock()
            session.get_inputs.return_value = [graph_input]
            return session

        # Uma sessão nova por chamada: é o que permite comparar identidades.
        ort_stub.InferenceSession.side_effect = _new_session

        with patch(_PATCH_HUB_DOWNLOAD, MagicMock(return_value="/cache/m.onnx")), patch(
            _PATCH_ORT, ort_stub
        ), patch(_PATCH_VARIANT, return_value="s"):
            first = SafetyService()
            second = SafetyService()
            first.load_model()
            second.load_model()

        assert first._session is not second._session


# ---------------------------------------------------------------------------
# R3.13 — nenhum símbolo de fastapi ou starlette é importado
# ---------------------------------------------------------------------------


class TestNoFrameworkImports:
    FORBIDDEN = ("fastapi", "starlette")

    def _imported_roots(self) -> set[str]:
        """
        Devolve o conjunto de pacotes raiz importados pelo módulo, extraídos da
        árvore sintática do arquivo-fonte — a checagem não depende do texto
        (comentários e docstrings não contam).
        """
        source = inspect.getsource(svc_module)
        roots: set[str] = set()

        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                roots.add(node.module.split(".")[0])

        return roots

    @pytest.mark.parametrize("package", FORBIDDEN)
    def test_module_does_not_import_web_framework(self, package):
        """
        safety_service.py não importa fastapi nem starlette: o serviço não
        conhece HTTP.
        Requirements: 3.13
        """
        roots = self._imported_roots()

        assert package not in roots, (
            f"app/services/safety_service.py não deve importar '{package}'. "
            f"Imports encontrados: {sorted(roots)}"
        )

    def test_ast_check_actually_sees_the_imports(self):
        """
        Guarda do próprio teste anterior: a extração por AST enxerga os imports
        reais do módulo, então a ausência de fastapi/starlette é informativa.
        Requirements: 3.13
        """
        roots = self._imported_roots()

        assert {"numpy", "onnxruntime", "huggingface_hub", "PIL"} <= roots


# ---------------------------------------------------------------------------
# R3.14 — bytes vazios ou indecodificáveis levantam ValueError
# ---------------------------------------------------------------------------


class TestClassifyRejectsUndecodableBytes:
    def test_empty_bytes_raise_value_error(self):
        """
        Com o serviço disponível, classify(b"") levanta ValueError.
        Requirements: 3.14
        """
        service, _ort_stub, _session, _hub = _loaded_service()

        with pytest.raises(ValueError):
            service.classify(b"")

    def test_empty_bytes_message_mentions_decoding_failure(self):
        """
        A mensagem do ValueError indica falha de decodificação dos bytes da
        imagem.
        Requirements: 3.14
        """
        service, _ort_stub, _session, _hub = _loaded_service()

        with pytest.raises(ValueError) as exc_info:
            service.classify(b"")

        assert "decodificar" in str(exc_info.value).lower()

    def test_empty_bytes_do_not_reach_inference(self):
        """
        Os bytes inválidos são rejeitados antes de qualquer execução do grafo:
        session.run() não é invocado.
        Requirements: 3.14
        """
        service, _ort_stub, session, _hub = _loaded_service()

        with pytest.raises(ValueError):
            service.classify(b"")

        session.run.assert_not_called()

    def test_garbage_bytes_raise_value_error(self):
        """
        Bytes que não são JPEG, PNG nem WebP também levantam ValueError, e não
        uma exceção do PIL vazando para o chamador.
        Requirements: 3.14
        """
        service, _ort_stub, _session, _hub = _loaded_service()

        with pytest.raises(ValueError):
            service.classify(b"nao sou uma imagem" * 8)

    def test_truncated_png_raises_value_error(self):
        """
        Cabeçalho PNG válido com corpo truncado é indecodificável e também
        produz ValueError.
        Requirements: 3.14
        """
        service, _ort_stub, _session, _hub = _loaded_service()
        truncated = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

        with pytest.raises(ValueError):
            service.classify(truncated)

    def test_value_error_is_not_runtime_error(self):
        """
        Serviço disponível + bytes inválidos é ValueError (R3.14), distinto do
        RuntimeError de indisponibilidade.
        Requirements: 3.14
        """
        service, _ort_stub, _session, _hub = _loaded_service()

        with pytest.raises(ValueError):
            service.classify(b"")
