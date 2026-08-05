"""
ClassificationService — detecção zero-shot de conceitos em imagens via CLIP.

Usa o modelo CLIP (openai/clip-vit-base-patch32 por padrão, configurável via
CLIP_MODEL_NAME) para comparar a imagem com textos descritivos e retornar
true/false por conceito em ~200–500ms em CPU.

Não requer treino: qualquer conceito pode ser passado como string.
"""

import logging
import os

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_NAME = "openai/clip-vit-base-patch32"

# Limiar de similaridade coseno acima do qual o conceito é considerado presente.
# Configurável via CLIP_THRESHOLD no .env (float entre 0.0 e 1.0).
_DEFAULT_THRESHOLD = 0.25

# Prefixo adicionado a cada label para melhorar a similaridade com CLIP.
# CLIP foi treinado com frases, não palavras soltas.
_LABEL_PREFIX = "a photo of"


def _get_threshold() -> float:
    try:
        v = float(os.getenv("CLIP_THRESHOLD", _DEFAULT_THRESHOLD))
        if not 0.0 <= v <= 1.0:
            raise ValueError
        return v
    except ValueError:
        logger.warning("CLIP_THRESHOLD inválido, usando padrão %.2f", _DEFAULT_THRESHOLD)
        return _DEFAULT_THRESHOLD


class ClassificationService:
    """
    Serviço de classificação zero-shot de imagens via CLIP.

    Uso:
        svc = ClassificationService()
        svc.load_model()
        result = svc.classify(image_path, ["cartao de credito", "documento", "pessoa"])
        # {"cartao de credito": True, "documento": False, "pessoa": False}
    """

    def __init__(self) -> None:
        self._model: CLIPModel | None = None
        self._processor: CLIPProcessor | None = None

    def load_model(self) -> None:
        """
        Carrega CLIPModel + CLIPProcessor.
        Idempotente: retorna imediatamente se is_available == True.
        Levanta RuntimeError em caso de falha.
        """
        if self.is_available:
            return

        model_name = os.getenv("CLIP_MODEL_NAME", _DEFAULT_MODEL_NAME).strip()
        logger.info("Carregando ClassificationService (CLIP) '%s'...", model_name)
        try:
            self._model = CLIPModel.from_pretrained(model_name)
            self._model.eval()
            self._processor = CLIPProcessor.from_pretrained(model_name)
            logger.info("ClassificationService '%s' carregado com sucesso.", model_name)
        except Exception as exc:
            logger.exception("Falha ao carregar ClassificationService '%s'.", model_name)
            raise RuntimeError(f"Falha ao carregar ClassificationService: {exc}") from exc

    def classify(
        self,
        image_path: str,
        labels: list[str],
        threshold: float | None = None,
    ) -> dict[str, bool]:
        """
        Classifica a imagem contra os labels fornecidos.

        Args:
            image_path: caminho para o arquivo de imagem.
            labels: lista de conceitos a verificar, ex: ["cartao de credito", "danos"].
            threshold: limiar de similaridade (0.0–1.0). Se None, usa CLIP_THRESHOLD.

        Returns:
            Dicionário {label: bool} indicando presença de cada conceito.

        Raises:
            RuntimeError: se load_model() não foi chamado.
            ValueError: se a imagem não puder ser aberta.
        """
        if not self.is_available:
            raise RuntimeError("ClassificationService não disponível.")
        if not labels:
            return {}

        thr = threshold if threshold is not None else _get_threshold()

        try:
            image = Image.open(image_path).convert("RGB")

            # Monta textos descritivos para cada label
            texts = [f"{_LABEL_PREFIX} {label}" for label in labels]

            inputs = self._processor(
                text=texts,
                images=image,
                return_tensors="pt",
                padding=True,
            )

            with torch.no_grad():
                outputs = self._model(**inputs)

            # Similaridade coseno entre embeddings de imagem e texto (normalizada)
            image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
            similarities = (image_embeds @ text_embeds.T).squeeze(0)  # shape: (n_labels,)

            result = {
                label: float(similarities[i].item()) >= thr
                for i, label in enumerate(labels)
            }

            logger.info(
                "Classificação concluída: threshold=%.2f | %s",
                thr,
                {k: f"{float(similarities[i].item()):.3f}" for i, k in enumerate(labels)},
            )
            return result

        except RuntimeError:
            raise
        except Exception as exc:
            raise ValueError(f"Erro ao classificar imagem '{image_path}': {exc}") from exc

    @property
    def is_available(self) -> bool:
        """True após load_model() bem-sucedido."""
        return self._model is not None and self._processor is not None
