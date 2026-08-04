# Feature: image-analysis, Property 8, 10, 11: load_model() behavior

"""
Property 8:  Falha no carregamento do modelo lança RuntimeError com causa raiz
Property 10: `is_available` reflete corretamente o estado do modelo
Property 11: `load_model()` é idempotente

Validates: Requirements 2.2, 2.6, 2.7

P8  — Para qualquer exceção lançada dentro de `load_model()`, o VisionService
      SHALL propagar um RuntimeError cuja mensagem inclua a representação da
      causa original.

P10 — Para qualquer sequência de chamadas a `load_model()` (com sucesso ou
      falha), `is_available` SHALL ser False antes da primeira chamada
      bem-sucedida, True imediatamente após, e False após qualquer falha.

P11 — Para qualquer N >= 2 chamadas consecutivas a `load_model()` após um
      carregamento bem-sucedido, o modelo SHALL ser instanciado exatamente
      uma vez — as chamadas subsequentes retornam sem re-executar o
      carregamento.
"""

import sys
import importlib
import types
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Stub out heavy optional dependencies before importing the service module.
# qwen_vl_utils is not installed in CI; we provide a minimal stub so the
# top-level `from qwen_vl_utils import process_vision_info` in vision_service
# does not fail at collection time.
# We do NOT stub torch/transformers here — we patch the names that were
# already imported into the vision_service module namespace instead.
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


import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.vision_service import VisionService

# ---------------------------------------------------------------------------
# Patch targets
# ---------------------------------------------------------------------------
# Patch the names as they appear in the vision_service module namespace.
# Using "app.services.vision_service.Qwen2_5_VLForConditionalGeneration"
# replaces the whole class reference in that module with a MagicMock, which
# avoids the transformers lazy-loader trying to access .from_pretrained on
# the real (torch-requiring) class.
# ---------------------------------------------------------------------------

_PATCH_MODEL_CLS = (
    "app.services.vision_service.Qwen2_5_VLForConditionalGeneration"
)
_PATCH_PROCESSOR_CLS = (
    "app.services.vision_service.AutoProcessor"
)


def _mock_model_cls(side_effect=None, return_value=None):
    """Return a MagicMock that acts as the model class in vision_service."""
    cls = MagicMock()
    if side_effect is not None:
        cls.from_pretrained.side_effect = side_effect
    else:
        cls.from_pretrained.return_value = (
            return_value if return_value is not None else MagicMock()
        )
    return cls


def _mock_processor_cls():
    cls = MagicMock()
    cls.from_pretrained.return_value = MagicMock()
    return cls


# ---------------------------------------------------------------------------
# Property 8 — RuntimeError wraps any underlying exception
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(error_message=st.text(min_size=1, max_size=200))
def test_p8_load_model_failure_raises_runtime_error_with_cause(
    error_message: str,
) -> None:
    """
    Validates: Requirements 2.2

    For any exception raised inside load_model(), VisionService must
    re-raise it as RuntimeError whose message contains the original
    exception's string representation.
    """
    original_exc = Exception(error_message)
    model_cls = _mock_model_cls(side_effect=original_exc)
    processor_cls = _mock_processor_cls()

    with patch(_PATCH_MODEL_CLS, model_cls):
        with patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()

            with pytest.raises(RuntimeError) as exc_info:
                service.load_model()

            raised = exc_info.value
            assert error_message in str(raised), (
                f"Expected RuntimeError message to contain {error_message!r}, "
                f"got: {str(raised)!r}"
            )
            assert raised.__cause__ is original_exc, (
                "RuntimeError must chain the original exception as __cause__"
            )


# ---------------------------------------------------------------------------
# Property 10 — is_available reflects model state accurately
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(dummy=st.just(None))
def test_p10_is_available_false_before_any_load(dummy: None) -> None:
    """
    Validates: Requirements 2.6

    is_available must be False before any load_model() call.
    """
    service = VisionService()
    assert service.is_available is False


@settings(max_examples=100)
@given(dummy=st.just(None))
def test_p10_is_available_true_after_successful_load(dummy: None) -> None:
    """
    Validates: Requirements 2.6

    is_available must be True immediately after a successful load_model().
    """
    model_cls = _mock_model_cls()
    processor_cls = _mock_processor_cls()

    with patch(_PATCH_MODEL_CLS, model_cls):
        with patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()
            assert service.is_available is False

            service.load_model()

            assert service.is_available is True, (
                "is_available must be True after a successful load_model()"
            )


@settings(max_examples=100)
@given(error_message=st.text(min_size=1, max_size=200))
def test_p10_is_available_false_after_failed_load(error_message: str) -> None:
    """
    Validates: Requirements 2.6

    is_available must remain False after a failed load_model().
    """
    original_exc = Exception(error_message)
    model_cls = _mock_model_cls(side_effect=original_exc)
    processor_cls = _mock_processor_cls()

    with patch(_PATCH_MODEL_CLS, model_cls):
        with patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()

            with pytest.raises(RuntimeError):
                service.load_model()

            assert service.is_available is False, (
                "is_available must be False after a failed load_model()"
            )


# ---------------------------------------------------------------------------
# Property 11 — load_model() is idempotent
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(n_calls=st.integers(min_value=2, max_value=10))
def test_p11_load_model_is_idempotent(n_calls: int) -> None:
    """
    Validates: Requirements 2.7

    After an initial successful load, calling load_model() N >= 2 times
    total must result in from_pretrained being called exactly once.
    """
    model_cls = _mock_model_cls()
    processor_cls = _mock_processor_cls()

    with patch(_PATCH_MODEL_CLS, model_cls):
        with patch(_PATCH_PROCESSOR_CLS, processor_cls):
            service = VisionService()

            for _ in range(n_calls):
                service.load_model()

            assert model_cls.from_pretrained.call_count == 1, (
                f"from_pretrained must be called exactly once, "
                f"but was called {model_cls.from_pretrained.call_count} times "
                f"for {n_calls} load_model() calls"
            )
            assert service.is_available is True
