"""
Testes unitários para app/utils/image_type.py

Cobre:
  - count_alnum_ptbr: texto vazio, só whitespace, pontuação e emoji que não contam,
    acentuadas e cedilha do PT-BR que contam, dígitos/letras de outros scripts
    Unicode que não contam
  - classify_image_type: texto vazio e só whitespace com min_chars=0 → "imagem",
    contagem exatamente no limite → "documento", um caractere abaixo do limite →
    "imagem", precedência do documento encontrado sobre min_chars
  - Domínio fechado do retorno: sempre "documento" ou "imagem"

Requirements: 1.12, 6.10
"""

from app.utils.image_type import (
    ALNUM_PTBR,
    TYPE_DOCUMENT,
    TYPE_IMAGE,
    classify_image_type,
    count_alnum_ptbr,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

EMPTY_DOCS: dict[str, list[str]] = {"cpf": [], "cnpj": [], "rg": []}


def _docs(**kwargs: list[str]) -> dict[str, list[str]]:
    """Monta um dicionário de documentos completo a partir das chaves informadas."""
    docs = {"cpf": [], "cnpj": [], "rg": []}
    docs.update(kwargs)
    return docs


# ---------------------------------------------------------------------------
# count_alnum_ptbr (R6.9)
# ---------------------------------------------------------------------------


class TestCountAlnumPtbr:
    def test_texto_vazio_conta_zero(self):
        """String vazia não tem Caractere Alfanumérico."""
        assert count_alnum_ptbr("") == 0

    def test_so_whitespace_conta_zero(self):
        """Espaços, tabulações e quebras de linha não são contados."""
        assert count_alnum_ptbr("   \t\n\r\n  \f\v ") == 0

    def test_pontuacao_nao_conta(self):
        """Sinais de pontuação e símbolos ficam fora da contagem."""
        assert count_alnum_ptbr(".,;:!?-_()[]{}/\\@#$%&*+=\"'<>|~^`") == 0

    def test_emoji_nao_conta(self):
        """Emoji não é Caractere Alfanumérico."""
        assert count_alnum_ptbr("🙂🎉👍🏽") == 0

    def test_letras_digitos_ascii_contam(self):
        """Letras ASCII e dígitos decimais contam um a um."""
        assert count_alnum_ptbr("abcXYZ0189") == 10

    def test_acentuadas_e_cedilha_contam(self):
        """As acentuadas e o cedilha do PT-BR contam, em ambas as caixas."""
        assert count_alnum_ptbr("áàâãéêíóôõúüç") == 13
        assert count_alnum_ptbr("ÁÀÂÃÉÊÍÓÔÕÚÜÇ") == 13

    def test_mistura_conta_apenas_alfanumericos(self):
        """Em texto real, só os Caracteres Alfanuméricos entram na conta."""
        # "Ação", "n", "12" → 4 + 1 + 2 = 7
        assert count_alnum_ptbr("Ação: n° 12! 🙂") == 7

    def test_digitos_e_letras_de_outros_scripts_nao_contam(self):
        """O conjunto é fechado no PT-BR: outros scripts Unicode não contam."""
        # str.isalnum() aceitaria todos estes; count_alnum_ptbr não.
        assert count_alnum_ptbr("٣Ⅻﬁдあ") == 0

    def test_resultado_nunca_negativo_e_limitado_ao_comprimento(self):
        """A contagem é um inteiro entre 0 e len(text)."""
        text = "abc ç! 9"
        n = count_alnum_ptbr(text)
        assert isinstance(n, int)
        assert 0 <= n <= len(text)

    def test_conjunto_alnum_ptbr_nao_inclui_whitespace_nem_pontuacao(self):
        """Sanidade sobre ALNUM_PTBR, que define a contagem."""
        for char in " \t\n.,-🙂":
            assert char not in ALNUM_PTBR
        for char in "aZ9çÃ":
            assert char in ALNUM_PTBR


# ---------------------------------------------------------------------------
# classify_image_type — texto vazio e só whitespace (R6.10, R1.12)
# ---------------------------------------------------------------------------


class TestTextoSemAlfanumericos:
    def test_texto_vazio_min_chars_zero_e_imagem(self):
        """R6.10: texto vazio é "imagem" mesmo com min_chars = 0."""
        assert classify_image_type("", EMPTY_DOCS, 0) == TYPE_IMAGE

    def test_so_whitespace_min_chars_zero_e_imagem(self):
        """R6.10: texto só com whitespace é "imagem" mesmo com min_chars = 0."""
        assert classify_image_type("  \t\n\n  ", EMPTY_DOCS, 0) == TYPE_IMAGE

    def test_texto_vazio_e_imagem_para_qualquer_min_chars(self):
        """R6.10: o valor de min_chars não muda o resultado do texto vazio."""
        for min_chars in (0, 1, 40, 1000):
            assert classify_image_type("", EMPTY_DOCS, min_chars) == TYPE_IMAGE

    def test_so_pontuacao_e_emoji_min_chars_zero_e_imagem(self):
        """Sem nenhum Caractere Alfanumérico, n = 0 e o resultado é "imagem"."""
        assert classify_image_type("... !!! 🙂", EMPTY_DOCS, 0) == TYPE_IMAGE

    def test_texto_vazio_com_min_chars_zero_nao_vira_documento_por_acaso(self):
        """A condição n >= 1 impede o falso "documento" quando min_chars = 0."""
        assert count_alnum_ptbr("\n\t ") == 0
        assert classify_image_type("\n\t ", EMPTY_DOCS, 0) == TYPE_IMAGE


# ---------------------------------------------------------------------------
# classify_image_type — limite de min_chars (R6.2, R6.3)
# ---------------------------------------------------------------------------


class TestLimiteMinChars:
    def test_contagem_exatamente_no_limite_e_documento(self):
        """n == min_chars satisfaz n >= min_chars → "documento"."""
        text = "a" * 40
        assert count_alnum_ptbr(text) == 40
        assert classify_image_type(text, EMPTY_DOCS, 40) == TYPE_DOCUMENT

    def test_um_caractere_abaixo_do_limite_e_imagem(self):
        """n == min_chars - 1 fica abaixo do limite → "imagem"."""
        text = "a" * 39
        assert count_alnum_ptbr(text) == 39
        assert classify_image_type(text, EMPTY_DOCS, 40) == TYPE_IMAGE

    def test_acima_do_limite_e_documento(self):
        """n > min_chars → "documento"."""
        assert classify_image_type("a" * 41, EMPTY_DOCS, 40) == TYPE_DOCUMENT

    def test_limite_no_ruido_apenas_alfanumericos_contam(self):
        """Pontuação e whitespace não ajudam a alcançar o limite."""
        # 39 alfanuméricos + muita pontuação: continua abaixo de 40.
        text = " ".join("a" * 39) + " ....!!!! 🙂"
        assert count_alnum_ptbr(text) == 39
        assert classify_image_type(text, EMPTY_DOCS, 40) == TYPE_IMAGE

    def test_um_alfanumerico_com_min_chars_um_e_documento(self):
        """Menor caso positivo: n = 1 e min_chars = 1."""
        assert classify_image_type("  a  ", EMPTY_DOCS, 1) == TYPE_DOCUMENT

    def test_um_alfanumerico_com_min_chars_zero_e_documento(self):
        """Com min_chars = 0, basta um Caractere Alfanumérico."""
        assert classify_image_type("ç", EMPTY_DOCS, 0) == TYPE_DOCUMENT


# ---------------------------------------------------------------------------
# classify_image_type — precedência do documento encontrado (R6.1)
# ---------------------------------------------------------------------------


class TestPrecedenciaDocumento:
    def test_cpf_encontrado_com_texto_vazio_e_documento(self):
        """R6.1: documento encontrado vence, sem contar caracteres."""
        docs = _docs(cpf=["12345678909"])
        assert classify_image_type("", docs, 40) == TYPE_DOCUMENT

    def test_cnpj_encontrado_com_min_chars_maior_que_texto_e_documento(self):
        """min_chars inatingível não afeta a precedência do documento."""
        docs = _docs(cnpj=["11222333000181"])
        assert classify_image_type("abc", docs, 10_000) == TYPE_DOCUMENT

    def test_rg_encontrado_com_texto_so_whitespace_e_documento(self):
        """Mesmo sem nenhum Caractere Alfanumérico, o RG força "documento"."""
        docs = _docs(rg=["12.345.678-9"])
        assert classify_image_type("   \n ", docs, 0) == TYPE_DOCUMENT

    def test_listas_vazias_nao_ativam_precedencia(self):
        """Listas vazias caem no passo de densidade de texto."""
        assert classify_image_type("abc", EMPTY_DOCS, 40) == TYPE_IMAGE

    def test_chaves_ausentes_sao_tratadas_como_lista_vazia(self):
        """documents sem as chaves esperadas não levanta exceção."""
        assert classify_image_type("abc", {}, 40) == TYPE_IMAGE
        assert classify_image_type("a" * 40, {}, 40) == TYPE_DOCUMENT


# ---------------------------------------------------------------------------
# classify_image_type — domínio fechado do retorno (R6.4)
# ---------------------------------------------------------------------------


class TestDominioDoRetorno:
    def test_retorno_sempre_documento_ou_imagem(self):
        """R6.4: função total, com apenas dois valores possíveis."""
        casos = [
            ("", EMPTY_DOCS, 0),
            ("   ", EMPTY_DOCS, 0),
            ("a", EMPTY_DOCS, 0),
            ("a" * 40, EMPTY_DOCS, 40),
            ("🙂", EMPTY_DOCS, 1),
            ("", _docs(cpf=["12345678909"]), 999),
        ]
        for text, docs, min_chars in casos:
            assert classify_image_type(text, docs, min_chars) in {
                TYPE_DOCUMENT,
                TYPE_IMAGE,
            }

    def test_constantes_com_os_valores_do_contrato(self):
        """Os valores literais fazem parte do contrato da resposta."""
        assert TYPE_DOCUMENT == "documento"
        assert TYPE_IMAGE == "imagem"
