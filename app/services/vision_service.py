import json
import logging
import os
import time
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)

logger = logging.getLogger(__name__)

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

# ---------------------------------------------------------------------------
# Modelos disponíveis — altere VISION_MODEL_NAME no .env para trocar.
# ---------------------------------------------------------------------------
# Qwen2-VL  (versão anterior, mais leve):
#   Qwen/Qwen2-VL-2B-Instruct   (~4 GB RAM/VRAM)
#   Qwen/Qwen2-VL-7B-Instruct   (~14 GB RAM/VRAM)
#
# Qwen2.5-VL (versão atual, mais capaz):
#   Qwen/Qwen2.5-VL-3B-Instruct (~6 GB RAM/VRAM)  ← padrão anterior
#   Qwen/Qwen2.5-VL-7B-Instruct (~14 GB RAM/VRAM)
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"

# Mapeamento modelo → classe do transformers
_MODEL_CLASS = {
    "Qwen/Qwen2-VL-2B-Instruct":    Qwen2VLForConditionalGeneration,
    "Qwen/Qwen2-VL-7B-Instruct":    Qwen2VLForConditionalGeneration,
    "Qwen/Qwen2.5-VL-3B-Instruct":  Qwen2_5_VLForConditionalGeneration,
    "Qwen/Qwen2.5-VL-7B-Instruct":  Qwen2_5_VLForConditionalGeneration,
}

# Campos de análise suportados e sua descrição curta para o prompt dinâmico
TASK_FIELDS = {
    "objetos":  "objetos principais presentes na imagem",
    "pessoas":  "pessoas visíveis e suas ações",
    "produtos": "produtos identificáveis",
    "marcas":   "marcas ou logotipos visíveis",
    "acoes":    "ações ou eventos em andamento",
    "danos":    "danos, avarias ou anomalias aparentes",
    "textos":   "textos legíveis presentes na imagem",
}

# Prompt padrão usado quando nenhuma task é especificada (comportamento legado)
DEFAULT_PROMPT = (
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

# Resolução máxima antes de enviar ao modelo — configurável via VISION_MAX_IMAGE_SIZE
# Formato: largura inteira (a altura é mantida proporcionalmente via thumbnail)
_DEFAULT_MAX_IMAGE_SIZE = 384

# Número máximo de tokens gerados — configurável via VISION_MAX_NEW_TOKENS
_DEFAULT_MAX_NEW_TOKENS = 128

# Número de threads de inferência — configurável via VISION_NUM_THREADS
# Padrão: todos os núcleos físicos disponíveis
_DEFAULT_NUM_THREADS = os.cpu_count() or 4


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


def _get_num_threads() -> int:
    try:
        return int(os.getenv("VISION_NUM_THREADS", _DEFAULT_NUM_THREADS))
    except ValueError:
        logger.warning("VISION_NUM_THREADS inválido, usando padrão %d", _DEFAULT_NUM_THREADS)
        return _DEFAULT_NUM_THREADS


def _resize_image(image_path: str, override_size: int | None = None) -> None:
    """
    Redimensiona a imagem in-place caso exceda o tamanho máximo.
    Usa thumbnail para preservar proporção.
    override_size tem precedência sobre VISION_MAX_IMAGE_SIZE.
    """
    size = override_size if override_size is not None else _get_max_image_size()
    img = Image.open(image_path)
    if img.width > size or img.height > size:
        img.thumbnail((size, size), Image.LANCZOS)
        img.save(image_path)



class VisionService:
    # Mantido para compatibilidade com testes existentes que verificam o prompt
    _PROMPT = (
        "Analise a imagem e retorne apenas um JSON válido, sem texto adicional. "
        "Responda apenas com o JSON."
    )

    def __init__(self) -> None:
        self._model = None
        self._processor = None

    @staticmethod
    def build_prompt(tasks: list[str] | None, detalhado: bool = True) -> str:
        """
        Gera o prompt a partir das tasks solicitadas.

        - Se tasks for None ou vazia: retorna o prompt descritivo padrão (legado).
        - Se tasks for fornecido e detalhado=True: gera prompt JSON com os dados completos.
        - Se tasks for fornecido e detalhado=False: gera prompt de detecção simples,
          retornando apenas true/false por campo (sem extrair informações).
        """
        if not tasks:
            return DEFAULT_PROMPT

        if not detalhado:
            fields_json = ",\n  ".join(f'"{t}": false' for t in tasks)
            fields_desc = "\n".join(
                f"- {t}: true se existir na imagem, false se não existir" for t in tasks
            )
            return (
                "Analise a imagem e retorne apenas um JSON válido, sem texto adicional.\n\n"
                f"{{\n  {fields_json}\n}}\n\n"
                f"Campos a verificar (responda apenas true ou false para cada):\n{fields_desc}\n\n"
                "Regras:\n"
                "- Responda true se o elemento estiver presente na imagem.\n"
                "- Responda false se o elemento não estiver presente.\n"
                "- Não descreva, não extraia dados, apenas detecte presença.\n"
                "- Responda apenas com o JSON."
            )

        def _default_value(t: str) -> str:
            # Todos os campos usam [] para suportar múltiplos itens (ex: vários cartões)
            return "[]"
        fields_json = ",\n  ".join(f'"{t}": {_default_value(t)}' for t in tasks)
        fields_desc = "\n".join(
            f"- {t}: {TASK_FIELDS[t]}" if t in TASK_FIELDS else f"- {t}: {t}"
            for t in tasks
        )

        return (
            "Analise a imagem e retorne apenas um JSON válido, sem texto adicional.\n\n"
            f"{{\n  {fields_json}\n}}\n\n"
            f"Campos a preencher:\n{fields_desc}\n\n"
            "Regras:\n"
            "- Não explique seu raciocínio.\n"
            "- Não faça introduções.\n"
            "- Não escreva frases desnecessárias.\n"
            "- Cada campo é uma lista. Se houver um item, retorne lista com um elemento.\n"
            "- Se houver múltiplos itens do mesmo tipo, retorne todos na lista.\n"
            "- Cada item da lista pode ser uma string simples ou um objeto, conforme o campo.\n"
            "- Se um campo não existir na imagem, retorne [].\n"
            "- Responda apenas com o JSON."
        )

    def load_model(self) -> None:
        """
        Carrega o modelo de visão + AutoProcessor otimizados para CPU.

        O modelo é selecionado via VISION_MODEL_NAME no .env.
        Padrão: Qwen/Qwen2-VL-2B-Instruct

        Otimizações aplicadas:
        - torch_dtype=bfloat16: reduz uso de memória pela metade e acelera operações
          em CPUs modernas com suporte AVX2/AVX512 (ex: AMD Ryzen 5000+).
        - torch.set_num_threads: usa todos os núcleos disponíveis (configurável via
          VISION_NUM_THREADS).

        Idempotente: retorna imediatamente se is_available == True.
        Levanta RuntimeError em caso de falha.
        """
        if self.is_available:
            return

        num_threads = _get_num_threads()
        torch.set_num_threads(num_threads)
        logger.info("Torch threads configurado: %d", num_threads)

        model_name = os.getenv("VISION_MODEL_NAME", _DEFAULT_MODEL_NAME).strip()
        model_cls = _MODEL_CLASS.get(model_name)
        if model_cls is None:
            # Modelo não mapeado — tenta Qwen2.5-VL como fallback e avisa
            logger.warning(
                "Modelo '%s' não reconhecido no mapeamento. "
                "Usando Qwen2_5_VLForConditionalGeneration como fallback.",
                model_name,
            )
            model_cls = Qwen2_5_VLForConditionalGeneration

        logger.info("Carregando modelo Vision '%s' (bfloat16, cpu)...", model_name)
        try:
            self._model = model_cls.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
            )
            self._model.eval()
            self._processor = AutoProcessor.from_pretrained(model_name)
            logger.info("Modelo '%s' carregado com sucesso (bfloat16).", model_name)
        except Exception as exc:
            logger.exception("Falha ao carregar o modelo Vision '%s'.", model_name)
            raise RuntimeError(f"Falha ao carregar o modelo: {exc}") from exc

    def describe(self, image_path: str, tasks: list[str] | None = None, detalhado: bool = True, max_image_size: int | None = None, max_tokens: int | None = None) -> str:
        """
        Gera análise da imagem no caminho informado.

        Args:
            image_path: caminho para o arquivo de imagem.
            tasks: lista de campos a analisar (ex: ["produtos", "danos"]).
                   Se None ou vazia, usa o prompt descritivo padrão.
            detalhado: se True (padrão), extrai os dados completos de cada campo.
                       Se False, retorna apenas true/false indicando presença de cada campo.
            max_image_size: resolução máxima da imagem (px). Se None, usa VISION_MAX_IMAGE_SIZE.
            max_tokens: número máximo de tokens gerados. Se None, usa VISION_MAX_NEW_TOKENS.

        Returns:
            String JSON com os campos solicitados, ou string bruta se o modelo
            não retornar JSON válido.

        Raises:
            RuntimeError: se load_model() não foi chamado com sucesso.
            ValueError: se o arquivo não puder ser aberto/decodificado.
        """
        if not self.is_available:
            raise RuntimeError("Modelo não disponível.")
        try:
            t0 = time.monotonic()

            # T3 — redimensionamento da imagem
            _resize_image(image_path, override_size=max_image_size)
            logger.info("[T3] resize concluído: %dms", int((time.monotonic() - t0) * 1000))

            prompt = self.build_prompt(tasks or None, detalhado=detalhado)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": prompt},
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
            # Converte tensors de entrada para bfloat16 para compatibilidade com o modelo
            inputs = {
                k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v
                for k, v in inputs.items()
            }

            # T4 — request enviada ao modelo (início da inferência)
            t4 = time.monotonic()
            logger.info("[T4] request enviada ao modelo: %dms | input_tokens=%s",
                        int((t4 - t0) * 1000),
                        inputs.get("input_ids", torch.tensor([])).shape[-1])

            with torch.no_grad():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens or _get_max_new_tokens(),
                )

            # T5/T6 — geração concluída (síncrono: T5 == T6)
            t56 = time.monotonic()
            _in_tokens = inputs.get("input_ids", torch.tensor([[]])).shape[-1]
            _out_tokens = generated_ids.shape[-1]
            if isinstance(_in_tokens, int) and isinstance(_out_tokens, int):
                _new_tokens = _out_tokens - _in_tokens
                _gen_time = t56 - t4
                _tps = _new_tokens / _gen_time if _gen_time > 0 else 0
                logger.info("[T5/T6] geração concluída: %dms | output_tokens=%d | %.2f tokens/s",
                            int((t56 - t0) * 1000), _new_tokens, _tps)
            else:
                logger.info("[T5/T6] geração concluída: %dms", int((t56 - t0) * 1000))

            input_ids = inputs["input_ids"]
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(input_ids, generated_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            # T7 — parse concluído (retorna ao router que loga T7/T8)
            logger.info("[T7-interno] batch_decode concluído: %dms", int((time.monotonic() - t0) * 1000))

            return output_text[0]
        except RuntimeError:
            raise  # propaga RuntimeError do modelo diretamente
        except Exception as exc:
            raise ValueError(f"Imagem indecodificável: {image_path!r}: {exc}") from exc

    def extract_from_text(self, text: str, max_tokens: int | None = None) -> str:
        """
        Extrai informações estruturadas de um texto via o modelo de linguagem.

        Envia apenas texto (sem imagem) ao modelo com um prompt que instrui
        a retornar um JSON com todos os campos identificáveis.

        Args:
            text: texto extraído por OCR ou qualquer fonte.
            max_tokens: máximo de tokens gerados. Se None, usa VISION_MAX_NEW_TOKENS.

        Returns:
            String JSON com os campos extraídos, ou string bruta em caso de falha.

        Raises:
            RuntimeError: se load_model() não foi chamado com sucesso.
        """
        if not self.is_available:
            raise RuntimeError("Modelo não disponível.")

        prompt = (
            "Analise o texto abaixo e retorne apenas um JSON válido com todas as "
            "informações identificáveis organizadas em campos descritivos.\n"
            "Extraia tudo que for relevante: nomes, datas, valores, endereços, "
            "documentos, códigos, itens, totais e qualquer outro dado presente.\n"
            "Regras:\n"
            "- Retorne apenas o JSON, sem texto adicional.\n"
            "- Use chaves em português e snake_case.\n"
            "- Se um campo tiver múltiplos valores, use uma lista.\n"
            "- Não invente dados que não estão no texto.\n\n"
            f"Texto:\n{text}"
        )

        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]

        try:
            t0 = time.monotonic()
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_input],
                return_tensors="pt",
                padding=True,
            )
            inputs = {
                k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v
                for k, v in inputs.items()
            }

            logger.info("[extract_from_text] input_tokens=%s", inputs.get("input_ids", torch.tensor([])).shape[-1])

            with torch.no_grad():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens or _get_max_new_tokens(),
                )

            input_ids = inputs["input_ids"]
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(input_ids, generated_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            logger.info("[extract_from_text] concluído: %dms", int((time.monotonic() - t0) * 1000))
            return output_text[0]

        except RuntimeError:
            raise
        except Exception as exc:
            raise ValueError(f"Erro ao processar texto: {exc}") from exc

    @property
    def is_available(self) -> bool:
        """True após load_model() bem-sucedido."""
        return self._model is not None and self._processor is not None
