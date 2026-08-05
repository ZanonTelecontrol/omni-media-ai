import re

# ---------------------------------------------------------------------------
# Compiled regex patterns
#
# Delimitação numérica: usamos lookbehind (?<!\d) e lookahead (?!\d) em vez de
# confiar apenas em \b, pois \b não separa sequências puramente numéricas de
# forma confiável entre si (ex: "12345678000190" seria capturado como CPF de 11
# dígitos + resto se processado antes do CNPJ).
#
# Ordem de aplicação: CNPJ ANTES de CPF para evitar que 14 dígitos sejam
# capturados como CPF de 11 + dígitos extras.
#
# Cartão de crédito/débito: processado ANTES de CPF/CNPJ/RG para que grupos
# de dígitos pertencentes ao PAN não sejam capturados como outros documentos.
# ---------------------------------------------------------------------------

# Cartão de crédito/débito — PAN (Primary Account Number).
# Formatos aceitos:
#   - 4 grupos de 4 dígitos separados por espaço ou hífen  (padrão Visa/Master/Elo/Hiper)
#   - 4-6-5 dígitos separados por espaço ou hífen           (Amex: 15 dígitos)
#   - 15–19 dígitos contíguos (sem separador)
#
# Nota: PANs de 13–14 dígitos contíguos são excluídos do padrão sem separador
# para evitar colisão com CPF (11 dígitos) e CNPJ (14 dígitos). Esses comprimentos
# ainda são capturados quando escritos com separadores (espaço/hífen).
# Após extração aplicamos validação de Luhn para descartar falsos positivos.
_CARD_RE = re.compile(
    r"(?<!\d)"
    r"("
    r"\d{4}[\s\-]\d{6}[\s\-]\d{5}"            # Amex: 4-6-5 (15 dígitos)
    r"|"
    r"\d{4}[\s\-]\d{4}[\s\-]\d{4}[\s\-]\d{4}" # 4-4-4-4 (16 dígitos)
    r"|"
    r"\d{15,19}"                                # contíguo apenas 15–19 dígitos
    r")"
    r"(?!\d)"
)

# CNPJ: 14 dígitos, aceita pontuação completa ou parcial.
_CNPJ_RE = re.compile(
    r"(?<!\d)"
    r"(\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2})"
    r"(?!\d)"
)

# CPF: 11 dígitos, aceita pontuação completa (XXX.XXX.XXX-XX) ou só dígitos.
_CPF_RE = re.compile(
    r"(?<!\d)"
    r"(\d{3}\.?\d{3}\.?\d{3}-?\d{2})"
    r"(?!\d)"
)

# RG: 7–9 dígitos com dígito verificador [0-9X] (X apenas maiúsculo).
# Formato: (X)X.XXX.XXX-[0-9X]
_RG_RE = re.compile(
    r"(?<!\d)"
    r"(\d{1,2}\.?\d{3}\.?\d{3}-?[0-9X])"
    r"(?!\d|[A-WY-Za-wyzX])"  # não aceita letra após o match (ex: "X" minúsculo seria "x")
)


def _normalize_cpf_cnpj(match: str) -> str:
    """Remove toda pontuação, retorna apenas os dígitos."""
    return re.sub(r"\D", "", match)


def _normalize_card(match: str) -> str:
    """Remove espaços e hífens, retorna apenas os dígitos do PAN."""
    return re.sub(r"[\s\-]", "", match)


def _luhn_valid(number: str) -> bool:
    """
    Valida o número de cartão pelo algoritmo de Luhn.
    Retorna True se o dígito verificador estiver correto.
    """
    digits = [int(d) for d in number]
    digits.reverse()
    total = 0
    for i, d in enumerate(digits):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _normalize_rg(match: str) -> str:
    """Remove pontuação (pontos e traços), preserva X maiúsculo do dígito verificador."""
    # Converte para maiúsculo para garantir que X seja preservado;
    # a regex já restringe o dígito verificador a [0-9X], então letras
    # inválidas nunca chegam aqui.
    return re.sub(r"[.\-]", "", match).upper()


def _dedupe_ordered(items: list[str]) -> list[str]:
    """Deduplica preservando a ordem de primeira ocorrência."""
    return list(dict.fromkeys(items))


# ---------------------------------------------------------------------------
# Normalização de formatos ditados verbalmente
#
# Modelos de transcrição podem escrever documentos ditados como:
#   CPF:  "400, 439, 538, 20"  → "400.439.538-20"
#   CNPJ: "12, 345, 678, 0001, 90" → "12.345.678/0001-90"
#
# O padrão geral é: grupos de dígitos separados por ", " (vírgula+espaço)
# ou " " (só espaço) que, quando concatenados, formam 11 (CPF) ou 14 (CNPJ)
# dígitos. A normalização substitui essas sequências pelo formato pontuado
# padrão para que as regexes existentes as capturem normalmente.
#
# O texto original retornado na resposta HTTP NÃO é alterado — a normalização
# ocorre apenas no texto interno passado às regexes.
# ---------------------------------------------------------------------------

# CPF ditado: 3 dígitos, vírgula/espaço, 3 dígitos, vírgula/espaço,
#             3 dígitos, vírgula/espaço, 2 dígitos
_CPF_SPOKEN_RE = re.compile(
    r"(?<!\d)"
    r"(\d{3})[,\s]+(\d{3})[,\s]+(\d{3})[,\s]+(\d{2})"
    r"(?!\d)"
)

# CNPJ ditado: 2 dígitos, vírgula/espaço, 3 dígitos, vírgula/espaço,
#              3 dígitos, vírgula/espaço, 4 dígitos, vírgula/espaço, 2 dígitos
_CNPJ_SPOKEN_RE = re.compile(
    r"(?<!\d)"
    r"(\d{2})[,\s]+(\d{3})[,\s]+(\d{3})[,\s]+(\d{4})[,\s]+(\d{2})"
    r"(?!\d)"
)


def _normalize_spoken(text: str) -> str:
    """
    Converte documentos ditados verbalmente para o formato pontuado padrão.

    Exemplos:
        "400, 439, 538, 20"          → "400.439.538-20"
        "12, 345, 678, 0001, 90"     → "12.345.678/0001-90"
        "400 439 538 20"             → "400.439.538-20"
    """
    # CNPJ antes do CPF para evitar sobreposição (14 dígitos > 11 dígitos)
    text = _CNPJ_SPOKEN_RE.sub(
        lambda m: f"{m.group(1)}.{m.group(2)}.{m.group(3)}/{m.group(4)}-{m.group(5)}",
        text,
    )
    text = _CPF_SPOKEN_RE.sub(
        lambda m: f"{m.group(1)}.{m.group(2)}.{m.group(3)}-{m.group(4)}",
        text,
    )
    return text


def extract_documents(text: str) -> dict[str, list[str]]:
    """
    Extrai CPF, CNPJ, RG e números de cartão de crédito/débito do texto.

    Antes de aplicar as regexes, o texto é pré-processado por _normalize_spoken()
    para converter documentos ditados verbalmente (ex: "400, 439, 538, 20") para
    o formato pontuado padrão. O texto original retornado na resposta HTTP não é
    alterado — apenas o texto interno usado na extração é normalizado.

    O PAN do cartão é validado pelo algoritmo de Luhn para eliminar falsos
    positivos. Os dígitos do cartão são mascarados na forma "XXXX XXXX XXXX 1234"
    (últimos 4 visíveis) antes de serem incluídos na resposta.

    Args:
        text: Texto transcrito (pode ser vazio).

    Returns:
        Dicionário com exatamente as chaves "cpf", "cnpj", "rg", "cartao",
        cada uma mapeando para lista de strings normalizadas, deduplicadas e
        ordenadas por primeira ocorrência no texto. Nunca levanta exceção para
        entrada str.
    """
    # Normaliza formatos ditados verbalmente antes de aplicar as regexes
    normalized_text = _normalize_spoken(text)

    # --- Cartão (processado primeiro para limpar os dígitos do texto) ---
    card_matches = _CARD_RE.findall(normalized_text)
    card_digits = [_normalize_card(m) for m in card_matches]
    # Filtra pelo Luhn e comprimento válido (13–19)
    valid_cards = [d for d in card_digits if 13 <= len(d) <= 19 and _luhn_valid(d)]    # Mascara: mantém apenas os últimos 4 dígitos visíveis
    masked_cards = _dedupe_ordered([
        f"{'*' * (len(d) - 4)} {d[-4:]}" for d in valid_cards
    ])

    # Remove os trechos de cartão do texto antes de extrair outros documentos
    # para evitar que grupos do PAN sejam capturados como CPF/CNPJ/RG.
    text_no_card = _CARD_RE.sub(lambda m: " " * len(m.group(0)), normalized_text)

    # --- CNPJ (processado antes do CPF para evitar sobreposição) ---
    cnpj_raw = _CNPJ_RE.findall(text_no_card)
    cnpj_list = _dedupe_ordered([_normalize_cpf_cnpj(m) for m in cnpj_raw])

    # --- CPF ---
    text_for_cpf = _CNPJ_RE.sub(lambda m: " " * len(m.group(0)), text_no_card)
    cpf_raw = _CPF_RE.findall(text_for_cpf)
    cpf_list = _dedupe_ordered([_normalize_cpf_cnpj(m) for m in cpf_raw])

    # --- RG ---
    rg_raw = _RG_RE.findall(text_no_card)
    rg_list = _dedupe_ordered([_normalize_rg(m) for m in rg_raw])

    return {"cpf": cpf_list, "cnpj": cnpj_list, "rg": rg_list, "cartao": masked_cards}
