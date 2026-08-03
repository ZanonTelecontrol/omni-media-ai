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
# ---------------------------------------------------------------------------

# CNPJ: 14 dígitos, aceita pontuação completa ou parcial.
# Formatos: XX.XXX.XXX/XXXX-XX | XXXXXXXXXXXXXX | variações com pontuação parcial.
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


def _normalize_rg(match: str) -> str:
    """Remove pontuação (pontos e traços), preserva X maiúsculo do dígito verificador."""
    # Converte para maiúsculo para garantir que X seja preservado;
    # a regex já restringe o dígito verificador a [0-9X], então letras
    # inválidas nunca chegam aqui.
    return re.sub(r"[.\-]", "", match).upper()


def _dedupe_ordered(items: list[str]) -> list[str]:
    """Deduplica preservando a ordem de primeira ocorrência."""
    return list(dict.fromkeys(items))


def extract_documents(text: str) -> dict[str, list[str]]:
    """
    Extrai CPF, CNPJ e RG do texto usando expressões regulares.

    Args:
        text: Texto transcrito (pode ser vazio).

    Returns:
        Dicionário com exatamente as chaves "cpf", "cnpj", "rg",
        cada uma mapeando para lista de strings normalizadas
        (somente dígitos; X maiúsculo para RG), deduplicadas e ordenadas
        por primeira ocorrência no texto. Nunca levanta exceção para entrada str.
    """
    # --- CNPJ (processado antes do CPF para evitar sobreposição) ---
    cnpj_raw = _CNPJ_RE.findall(text)
    cnpj_list = _dedupe_ordered([_normalize_cpf_cnpj(m) for m in cnpj_raw])

    # --- CPF ---
    # Para evitar que trechos já capturados como CNPJ sejam relidos como CPF,
    # substituímos os matches de CNPJ por espaços antes de buscar CPF.
    text_for_cpf = _CNPJ_RE.sub(lambda m: " " * len(m.group(0)), text)
    cpf_raw = _CPF_RE.findall(text_for_cpf)
    cpf_list = _dedupe_ordered([_normalize_cpf_cnpj(m) for m in cpf_raw])

    # --- RG ---
    rg_raw = _RG_RE.findall(text)
    rg_list = _dedupe_ordered([_normalize_rg(m) for m in rg_raw])

    return {"cpf": cpf_list, "cnpj": cnpj_list, "rg": rg_list}
