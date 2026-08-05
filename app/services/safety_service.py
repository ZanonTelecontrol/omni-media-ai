"""
SafetyService — classificação de segurança de conteúdo de imagem (Requirement 3).

Este módulo não importa nenhum símbolo de `fastapi` ou `starlette` (R3.13): ele
é consumido pelo Gate de Segurança, mas não conhece HTTP.

A regra de decisão vive em `decide_category()`, uma função **pura** de nível de
módulo, sem I/O e sem estado. Mantê-la fora da classe é o que permite testar
integralmente os critérios R3.2, R3.3, R3.4, R3.5 e R3.15 sem carregar modelo.
"""

import logging
from io import BytesIO

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

from app.utils.config import get_safety_model_variant, get_safety_threshold

logger = logging.getLogger(__name__)

CATEGORY_SFW = "sfw"
CATEGORY_NSFW = "nsfw"
CATEGORY_NSFL = "nsfl"

VALID_CATEGORIES: frozenset[str] = frozenset(
    {CATEGORY_SFW, CATEGORY_NSFW, CATEGORY_NSFL}
)

# Artefatos da família OwenElliott/image-safety-classifier (R3.6). A variante é
# resolvida em tempo de carregamento por `get_safety_model_variant()`.
REPO_TEMPLATE = "OwenElliott/image-safety-classifier-{variant}"
ONNX_TEMPLATE = "onnx/image-safety-classifier-{variant}.onnx"

# Lado do quadrado esperado pela entrada do grafo ONNX.
INPUT_SIZE = 224

# Constante, não configurável: preserva threads para o VisionService no
# Hardware de Referência (6 núcleos / 12 threads).
_ORT_INTRA_OP_THREADS = 4


def decide_category(scores: dict[str, float], threshold: float) -> tuple[str, float]:
    """
    Regra de decisão pura, sem I/O e sem estado.

    Args:
        scores: {"sfw": float, "nsfw": float, "nsfl": float}, cada um em [0.0, 1.0].
        threshold: limiar em [0.0, 1.0].

    Returns:
        ("nsfl", score_nsfl) se nsfl >= threshold e nsfl >= nsfw   (empate → nsfl, R3.15)
        ("nsfw", score_nsfw) se nsfw >= threshold e nsfw >  nsfl
        ("sfw",  score_sfw)  se nsfw < threshold e nsfl < threshold

    O Score devolvido é sempre o da categoria efetivamente retornada (R3.3),
    convertido para `float` — os valores chegam de `numpy` no caminho real de
    `classify()`, e a conversão preserva o valor.
    """
    score_sfw = float(scores[CATEGORY_SFW])
    score_nsfw = float(scores[CATEGORY_NSFW])
    score_nsfl = float(scores[CATEGORY_NSFL])

    # Categoria sensível de maior Score (R3.4). O `>=` no primeiro teste é o
    # desempate em "nsfl" exigido pelo R3.15.
    if score_nsfl >= score_nsfw:
        if score_nsfl >= threshold:
            return CATEGORY_NSFL, score_nsfl
    elif score_nsfw >= threshold:
        return CATEGORY_NSFW, score_nsfw

    # Ambos os Scores sensíveis abaixo do Threshold (R3.5).
    return CATEGORY_SFW, score_sfw


class SafetyService:
    """
    Classificador de segurança de conteúdo baseado em ONNX Runtime, mantido em
    memória por todo o ciclo de vida da Application (R3.6).

    O estado é exclusivamente o do modelo carregado: nenhum campo é derivado de
    uma invocação de `classify()` (R3.16).
    """

    def __init__(self) -> None:
        self._session = None  # ort.InferenceSession | None
        self._input_name: str | None = None
        # Ordem das saídas do grafo — usada por classify() para mapear os
        # Scores. É característica do artefato, não de uma invocação.
        self._labels: tuple[str, ...] = ("NSFL", "NSFW", "SFW")
        self._variant: str | None = None

    def load_model(self) -> None:
        """
        Baixa (via cache do huggingface_hub) e abre a InferenceSession ONNX da
        variante indicada por SAFETY_MODEL_VARIANT.

        Idempotente: retorna sem recarregar se is_available é True (R3.9).

        Raises:
            RuntimeError: com a causa raiz na mensagem; is_available continua
                          False (R3.7).
        """
        if self.is_available:
            return

        variant = get_safety_model_variant()
        repo_id = REPO_TEMPLATE.format(variant=variant)
        filename = ONNX_TEMPLATE.format(variant=variant)
        logger.info("Carregando modelo de segurança '%s' (%s)...", repo_id, filename)

        try:
            model_path = hf_hub_download(repo_id=repo_id, filename=filename)

            options = ort.SessionOptions()
            # Constante: preserva threads para o VisionService no Hardware de
            # Referência (6 núcleos / 12 threads).
            options.intra_op_num_threads = _ORT_INTRA_OP_THREADS

            session = ort.InferenceSession(
                model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            input_name = session.get_inputs()[0].name
        except Exception as exc:
            # is_available permanece False porque nenhum atributo foi tocado
            # antes desta linha — a indisponibilidade é estrutural, não uma
            # limpeza de estado no caminho de erro (R3.7).
            logger.exception("Falha ao carregar o modelo de segurança '%s'.", repo_id)
            raise RuntimeError(
                f"Falha ao carregar o modelo de segurança '{repo_id}': {exc}"
            ) from exc

        # Publicação do estado só após todas as etapas concluírem: `_session`
        # é o último atributo atribuído, e é ele que define `is_available`.
        self._input_name = input_name
        self._variant = variant
        self._session = session
        logger.info("Modelo de segurança '%s' carregado com sucesso.", repo_id)

    def classify(self, image_bytes: bytes) -> tuple[str, float]:
        """
        Classifica os bytes em memória. Nunca grava em disco (R3.1, R3.12).

        Não retém referência aos bytes nem ao resultado: tudo abaixo é local da
        chamada (R3.16).

        Raises:
            RuntimeError: se is_available é False — lançado ANTES de qualquer
                          tentativa de decodificação (R3.8).
            ValueError:   se os bytes estão vazios ou não decodificam como
                          imagem JPEG/PNG/WebP (R3.14).
        """
        # 1. Guarda de disponibilidade antes de tocar nos bytes (R3.8).
        if not self.is_available:
            raise RuntimeError(
                "SafetyService indisponível: o modelo de segurança não está "
                "carregado. Invoque load_model() com sucesso antes de classify()."
            )

        session = self._session
        input_name = self._input_name

        # 2. Decodificação exclusivamente em memória, via BytesIO — é o que
        #    garante o R3.12 estruturalmente, e não por disciplina. Bytes vazios
        #    caem aqui como qualquer outro conteúdo indecodificável (R3.14).
        try:
            with Image.open(BytesIO(image_bytes)) as opened:
                image = opened.convert("RGB").resize(
                    (INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR
                )
        except Exception as exc:
            raise ValueError(
                f"Falha ao decodificar os bytes da imagem: {exc}"
            ) from exc

        # 3. Tensor [1, 3, 224, 224] em 0–255: a normalização está embutida no
        #    grafo ONNX, então nada é dividido por 255 aqui.
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[np.newaxis, ...]

        # 4. A softmax também vive no grafo: `probs` já são probabilidades.
        probs = session.run(None, {input_name: pixels})[0][0]

        # 5. Mapeamento pela ordem dos labels do artefato ("NSFL", "NSFW", "SFW").
        scores = {
            label.lower(): float(probs[index])
            for index, label in enumerate(self._labels)
        }

        # 6. A decisão é delegada à função pura; o threshold é lido em tempo de
        #    uso, permitindo recalibrar sem reiniciar a Application.
        return decide_category(scores, get_safety_threshold())

    @property
    def is_available(self) -> bool:
        """True somente após load_model() concluir sem exceção (R3.10)."""
        return self._session is not None
