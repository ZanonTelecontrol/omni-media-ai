import logging
import os
from pathlib import Path
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

# Resolução máxima antes de enviar ao modelo — configurável via VISION_MAX_IMAGE_SIZE
# Formato: largura inteira (a altura é mantida proporcionalmente via thumbnail)
_DEFAULT_MAX_IMAGE_SIZE = 384

# Número máximo de tokens gerados — configurável via VISION_MAX_NEW_TOKENS
_DEFAULT_MAX_NEW_TOKENS = 128


def _get_max_image_size() -> int:
    try:
        return int(os.getenv("VISION_MAX_IMAGE_SIZE", _DEFAULT_MAX_IMAGE_SIZE))
    except ValueError:
        logger.warning("VISION_MAX_IMAGE_SIZE inválido, usando padrão %d", _DEFAULT_MAX_IMAGE_SIZE)
        return _DEFAULT_MAX_IMAGE_SIZE


def _get_max_new_tokens() -> int:
    try:
        return int(os.getenv("VISION_MAX_NEW_TOKENS", _DEFAULT_MAX_NEW_TOKENS))
    except ValueError:
        logger.warning("VISION_MAX_NEW_TOKENS inválido, usando padrão %d", _DEFAULT_MAX_NEW_TOKENS)
        return _DEFAULT_MAX_NEW_TOKENS


def _resize_image(image_path: str) -> None:
    """
    Redimensiona a imagem in-place caso exceda VISION_MAX_IMAGE_SIZE.
    Usa thumbnail para preservar proporção.
    """
    size = _get_max_image_size()
    img = Image.open(image_path)
    if img.width > size or img.height > size:
        img.thumbnail((size, size), Image.LANCZOS)
        img.save(image_path)



class VisionService:
    _PROMPT = (
        "Descreva detalhadamente o conteúdo desta imagem em português brasileiro. "
        "Identifique e descreva: "
        "1) objetos principais presentes; "
        "2) pessoas visíveis e suas ações; "
        "3) produtos identificáveis; "
        "4) marcas ou logotipos visíveis; "
        "5) ações ou eventos em andamento; "
        "6) danos, avarias ou anomalias aparentes; "
        "7) textos legíveis presentes na imagem. "
        "Responda exclusivamente em português brasileiro, sem usar outro idioma."
    )

    def __init__(self) -> None:
        self._model = None
        self._processor = None

    def load_model(self) -> None:
        """
        Carrega Qwen2_5_VLForConditionalGeneration + AutoProcessor.
        Idempotente: retorna imediatamente se is_available == True.
        Levanta RuntimeError em caso de falha.
        """
        if self.is_available:
            return
        logger.info("Carregando modelo Vision '%s'...", MODEL_NAME)
        try:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL_NAME
            )
            self._processor = AutoProcessor.from_pretrained(MODEL_NAME)
            logger.info("Modelo '%s' carregado com sucesso.", MODEL_NAME)
        except Exception as exc:
            logger.exception("Falha ao carregar o modelo Vision '%s'.", MODEL_NAME)
            raise RuntimeError(f"Falha ao carregar o modelo: {exc}") from exc

    def describe(self, image_path: str) -> str:
        """
        Gera descrição da imagem no caminho informado.

        Args:
            image_path: caminho absoluto ou relativo para o arquivo de imagem.

        Returns:
            Descrição textual não vazia em português brasileiro.

        Raises:
            RuntimeError: se load_model() ainda não foi chamado com sucesso.
            ValueError: se o arquivo não puder ser aberto/decodificado.
        """
        if not self.is_available:
            raise RuntimeError("Modelo não disponível.")
        try:
            # Redimensiona a imagem para acelerar pré-processamento e inferência em CPU
            _resize_image(image_path)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": self._PROMPT},
                    ],
                }
            ]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            generated_ids = self._model.generate(**inputs, max_new_tokens=_get_max_new_tokens())
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return output_text[0]
        except RuntimeError:
            raise  # propaga RuntimeError do modelo diretamente
        except Exception as exc:
            raise ValueError(f"Imagem indecodificável: {image_path!r}: {exc}") from exc

    @property
    def is_available(self) -> bool:
        """True após load_model() bem-sucedido."""
        return self._model is not None and self._processor is not None
