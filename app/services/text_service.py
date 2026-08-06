"""
TextService — interpretação de texto via LLM.

Suporta dois backends, configurável via TEXT_BACKEND no .env:

  TEXT_BACKEND=groq  (padrão)
      Usa a API do Groq (llama-3.1-8b-instant por padrão).
      Requer GROQ_API_KEY configurada.
      Resposta típica: 1-3 segundos.

  TEXT_BACKEND=local
      Usa Qwen2.5-1.5B-Instruct rodando localmente via transformers.
      Não requer API key, mas é mais lento (~40s em CPU).
      Configurável via TEXT_MODEL_NAME.
"""

import logging
import os
import time

import torch
from groq import APIConnectionError, APITimeoutError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.utils.config import (
    get_groq_model,
    get_text_backend,
    get_text_local_model,
    get_text_max_tokens,
    get_text_num_threads,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurações compartilhadas
# ---------------------------------------------------------------------------
_DEFAULT_MAX_TOKENS = 512

_SYSTEM_PROMPT = (
    "Você é um assistente especializado em extração de informações estruturadas de textos. "
    "Responda sempre com um JSON válido, sem texto adicional antes ou depois."
)

_USER_PROMPT_TEMPLATE = (
    "Analise o texto abaixo e retorne apenas um JSON válido com as "
    "informações identificáveis organizadas em campos descritivos.\n\n"
    "Regras OBRIGATÓRIAS:\n"
    "- Retorne APENAS o JSON, sem texto antes ou depois, sem blocos markdown.\n"
    "- Use chaves em português e snake_case.\n"
    "- Se um campo aparecer múltiplas vezes com valores DISTINTOS, use uma lista.\n"
    "- Se um campo aparecer múltiplas vezes com valores IGUAIS OU SIMILARES, inclua apenas uma vez.\n"
    "- NÃO repita a mesma chave JSON mais de uma vez.\n"
    "- Não invente dados que não estão no texto.\n"
    "- Se o texto for ilegível ou sem dados úteis, retorne {{}}.\n\n"
    "Texto:\n{text}"
)

# ---------------------------------------------------------------------------
# Configurações do backend Groq
# ---------------------------------------------------------------------------
_DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
_DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
_DEFAULT_NUM_THREADS = 4


def _get_max_tokens() -> int:
    return get_text_max_tokens()


class TextService:
    """
    Serviço de interpretação de texto via LLM.

    Troque o backend alterando TEXT_BACKEND no .env:
      TEXT_BACKEND=groq   → API do Groq (rápido, requer GROQ_API_KEY)
      TEXT_BACKEND=local  → Qwen2.5-1.5B local (lento em CPU, sem API key)
    """

    def __init__(self) -> None:
        self._backend: str = get_text_backend()
        # Groq
        self._groq_client = None
        # Local
        self._model: AutoModelForCausalLM | None = None
        self._tokenizer: AutoTokenizer | None = None

    def load_model(self) -> None:
        """
        Inicializa o backend configurado.
        Idempotente: retorna imediatamente se is_available == True.
        """
        if self.is_available:
            return

        if self._backend == "groq":
            self._load_groq()
        else:
            self._load_local()

    def _load_groq(self) -> None:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY não configurada. "
                "Adicione a chave no .env ou mude TEXT_BACKEND=local."
            )
        self._groq_client = Groq(api_key=api_key)
        logger.info("TextService inicializado (backend=groq | modelo=%s).", get_groq_model())

    def _load_local(self) -> None:
        num_threads = get_text_num_threads()
        torch.set_num_threads(num_threads)
        model_name = get_text_local_model()
        logger.info("TextService carregando modelo local '%s' (bfloat16)...", model_name)
        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.bfloat16
            )
            self._model.eval()
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info("TextService local '%s' carregado.", model_name)
        except Exception as exc:
            logger.exception("Falha ao carregar TextService local '%s'.", model_name)
            raise RuntimeError(f"Falha ao carregar TextService local: {exc}") from exc

    def interpret(self, text: str, max_tokens: int | None = None) -> str:
        """
        Extrai informações estruturadas de um texto e retorna JSON.

        Args:
            text: texto a ser interpretado.
            max_tokens: máximo de tokens gerados. Se None, usa TEXT_MAX_NEW_TOKENS.

        Returns:
            String com a resposta do modelo (JSON ou texto bruto).
        """
        if not self.is_available:
            raise RuntimeError("TextService não disponível.")

        limit = max_tokens or _get_max_tokens()

        if self._backend == "groq":
            return self._interpret_groq(text, limit)
        return self._interpret_local(text, limit)

    def _interpret_groq(self, text: str, max_tokens: int) -> str:
        model = get_groq_model()
        try:
            return self._call_groq(model, text, max_tokens)
        except Exception as exc:
            raise ValueError(f"Erro na chamada ao Groq: {exc}") from exc

    @retry(
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _call_groq(self, model: str, text: str, max_tokens: int) -> str:
        response = self._groq_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _USER_PROMPT_TEMPLATE.format(text=text)},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
        )
        result = response.choices[0].message.content or ""
        logger.info(
            "Groq respondeu: modelo=%s | input=%d | output=%d tokens",
            model,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )
        return result

    def _interpret_local(self, text: str, max_tokens: int) -> str:
        prompt = self._tokenizer.apply_chat_template(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _USER_PROMPT_TEMPLATE.format(text=text)},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {
            k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v
            for k, v in inputs.items()
        }
        input_len = inputs["input_ids"].shape[-1]
        logger.info("[TextService local] input_tokens=%d", input_len)

        t0 = time.monotonic()
        with torch.no_grad():
            generated_ids = self._model.generate(**inputs, max_new_tokens=max_tokens)

        output_ids = generated_ids[0][input_len:]
        result = self._tokenizer.decode(output_ids, skip_special_tokens=True)
        logger.info(
            "[TextService local] concluído: %dms | output_tokens=%d",
            int((time.monotonic() - t0) * 1000),
            len(output_ids),
        )
        return result

    @property
    def is_available(self) -> bool:
        """True após load_model() bem-sucedido."""
        if self._backend == "groq":
            return self._groq_client is not None
        return self._model is not None and self._tokenizer is not None
