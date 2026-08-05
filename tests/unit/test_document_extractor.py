"""
Testes unitários para app/utils/document_extractor.py

Cobre:
  - CPF: formatos pontuado e só dígitos
  - CNPJ: pontuação completa, só dígitos, pontuação parcial
  - RG: dígito verificador numérico, dígito verificador X maiúsculo,
        rejeição de X minúsculo como dígito verificador
  - Texto vazio → todas as listas vazias, sem exceção
  - Texto sem documentos → todas as listas vazias
  - Documentos misturados no mesmo texto
  - Sequência de 14 dígitos adjacentes não segmentada como CPF
  - CPF duplicado (formatado e não-formatado) → aparece uma única vez

Requirements: 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 2.4, 3.1, 3.2, 3.3, 3.4, 5.2, 6.1, 6.2
"""

import pytest

from app.utils.document_extractor import extract_documents


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _result(text: str):
    """Atalho que garante que extract_documents sempre retorna o dict esperado."""
    result = extract_documents(text)
    assert isinstance(result, dict)
    assert set(result.keys()) == {"cpf", "cnpj", "rg", "cartao"}
    return result


# ---------------------------------------------------------------------------
# CPF
# ---------------------------------------------------------------------------


class TestCPF:
    def test_cpf_pontuado_aceito(self):
        """CPF com pontuação completa deve ser extraído e normalizado."""
        r = _result("CPF: 123.456.789-09")
        assert r["cpf"] == ["12345678909"]

    def test_cpf_so_digitos_aceito(self):
        """CPF com apenas 11 dígitos deve ser extraído e normalizado."""
        r = _result("CPF: 12345678909")
        assert r["cpf"] == ["12345678909"]

    def test_cpf_normalizado_sem_pontuacao(self):
        """A forma normalizada deve conter apenas os 11 dígitos, sem pontuação."""
        r = _result("123.456.789-09")
        assert r["cpf"] == ["12345678909"]
        assert "." not in r["cpf"][0]
        assert "-" not in r["cpf"][0]

    def test_cpf_multiplos_no_texto(self):
        """Dois CPFs distintos devem ser extraídos na ordem de ocorrência."""
        r = _result("Primeira pessoa: 111.444.777-35. Segunda: 529.982.247-25.")
        assert "11144477735" in r["cpf"]
        assert "52998224725" in r["cpf"]
        assert r["cpf"].index("11144477735") < r["cpf"].index("52998224725")

    def test_cpf_ausente(self):
        """Texto sem CPF deve retornar lista vazia."""
        r = _result("Nenhum documento aqui.")
        assert r["cpf"] == []


# ---------------------------------------------------------------------------
# CNPJ
# ---------------------------------------------------------------------------


class TestCNPJ:
    def test_cnpj_pontuacao_completa(self):
        """CNPJ com pontuação completa deve ser extraído e normalizado."""
        r = _result("CNPJ: 12.345.678/0001-90")
        assert r["cnpj"] == ["12345678000190"]

    def test_cnpj_so_digitos(self):
        """CNPJ com apenas 14 dígitos deve ser extraído e normalizado."""
        r = _result("CNPJ: 12345678000190")
        assert r["cnpj"] == ["12345678000190"]

    def test_cnpj_normalizado_sem_pontuacao(self):
        """A forma normalizada deve conter apenas os 14 dígitos, sem pontuação."""
        r = _result("12.345.678/0001-90")
        assert r["cnpj"] == ["12345678000190"]
        assert "." not in r["cnpj"][0]
        assert "/" not in r["cnpj"][0]
        assert "-" not in r["cnpj"][0]

    def test_cnpj_pontuacao_parcial_pontos_sem_barra_traco(self):
        """CNPJ com pontos mas sem barra e sem traço deve ser extraído."""
        r = _result("12.345.6780001-90")
        assert "12345678000190" in r["cnpj"]

    def test_cnpj_pontuacao_parcial_barra_sem_pontos(self):
        """CNPJ com barra mas sem pontos e sem traço deve ser extraído."""
        r = _result("12345678/0001-90")
        assert "12345678000190" in r["cnpj"]

    def test_cnpj_ausente(self):
        """Texto sem CNPJ deve retornar lista vazia."""
        r = _result("Sem empresa aqui.")
        assert r["cnpj"] == []


# ---------------------------------------------------------------------------
# RG
# ---------------------------------------------------------------------------


class TestRG:
    def test_rg_digito_verificador_numerico(self):
        """RG com dígito verificador numérico deve ser extraído e normalizado."""
        r = _result("RG: 12.345.678-9")
        assert "123456789" in r["rg"]

    def test_rg_digito_verificador_x_maiusculo(self):
        """RG com dígito verificador X maiúsculo deve ser extraído com X preservado."""
        r = _result("RG: 12.345.678-X")
        assert "12345678X" in r["rg"]

    def test_rg_x_minusculo_nao_aceito(self):
        """X minúsculo não deve ser aceito como dígito verificador do RG."""
        r = _result("RG: 12.345.678-x")
        assert "12345678x" not in r["rg"]
        assert "12345678X" not in r["rg"]

    def test_rg_normalizado_sem_pontuacao(self):
        """A forma normalizada deve conter apenas dígitos (e X maiúsculo), sem pontuação."""
        r = _result("12.345.678-9")
        assert "." not in r["rg"][0]
        assert "-" not in r["rg"][0]

    def test_rg_x_maiusculo_preservado_na_normalizacao(self):
        """O X maiúsculo deve ser preservado na forma normalizada."""
        r = _result("1.234.567-X")
        assert any(v.endswith("X") for v in r["rg"])

    def test_rg_ausente(self):
        """Texto sem RG deve retornar lista vazia."""
        r = _result("Sem identidade aqui.")
        assert r["rg"] == []


# ---------------------------------------------------------------------------
# Texto vazio e texto sem documentos
# ---------------------------------------------------------------------------


class TestSemDocumentos:
    def test_texto_vazio_retorna_listas_vazias_sem_excecao(self):
        """String vazia deve retornar três listas vazias sem levantar exceção."""
        r = _result("")
        assert r["cpf"] == []
        assert r["cnpj"] == []
        assert r["rg"] == []

    def test_texto_sem_documentos_retorna_listas_vazias(self):
        """Texto sem nenhum documento deve retornar três listas vazias."""
        r = _result("Hoje o tempo está nublado e sem documentos importantes.")
        assert r["cpf"] == []
        assert r["cnpj"] == []
        assert r["rg"] == []

    def test_texto_apenas_letras_retorna_listas_vazias(self):
        """Texto puramente alfabético não deve produzir nenhum documento."""
        r = _result("abcdefghijklmnopqrstuvwxyz ABCDEFG")
        assert r["cpf"] == []
        assert r["cnpj"] == []
        assert r["rg"] == []


# ---------------------------------------------------------------------------
# Documentos misturados no mesmo texto
# ---------------------------------------------------------------------------


class TestDocumentosMisturados:
    def test_cpf_cnpj_rg_no_mesmo_texto(self):
        """CPF, CNPJ e RG presentes no mesmo texto devem ser extraídos corretamente."""
        texto = (
            "CPF do responsável: 123.456.789-09. "
            "CNPJ da empresa: 12.345.678/0001-90. "
            "RG do sócio: 12.345.678-9."
        )
        r = _result(texto)
        assert "12345678909" in r["cpf"]
        assert "12345678000190" in r["cnpj"]
        assert "123456789" in r["rg"]

    def test_cpf_nao_contaminado_por_cnpj(self):
        """A presença de CNPJ não deve causar extração errada de CPF."""
        texto = "CNPJ: 12345678000190 e CPF: 123.456.789-09"
        r = _result(texto)
        # CNPJ (14 dígitos) não deve aparecer em cpf
        assert "12345678000190" not in r["cpf"]
        # CPF real deve estar presente
        assert "12345678909" in r["cpf"]


# ---------------------------------------------------------------------------
# Não segmentar sequência de 14 dígitos como CPF
# ---------------------------------------------------------------------------


class TestNaoSegmentarCNPJcomoCPF:
    def test_14_digitos_adjacentes_nao_geram_cpf(self):
        """Uma sequência de 14 dígitos adjacentes não deve ser capturada como CPF."""
        r = _result("12345678000190")
        # A sequência pode ser capturada como CNPJ, mas não deve aparecer como CPF
        assert "12345678000190" not in r["cpf"]
        # Os primeiros 11 dígitos também não devem aparecer como CPF separado
        assert "12345678000" not in r["cpf"]

    def test_15_digitos_adjacentes_nao_geram_cpf_nem_cnpj(self):
        """Uma sequência de 15 dígitos não deve ser capturada como CPF nem CNPJ."""
        r = _result("123456789001901")
        assert r["cpf"] == []
        assert r["cnpj"] == []


# ---------------------------------------------------------------------------
# Deduplicação
# ---------------------------------------------------------------------------


class TestDeduplicacao:
    def test_cpf_duplicado_formatado_e_so_digitos_aparece_uma_vez(self):
        """CPF pontuado e o mesmo CPF só com dígitos no texto → uma única entrada."""
        texto = "CPF: 123.456.789-09 e também 12345678909."
        r = _result(texto)
        assert r["cpf"].count("12345678909") == 1

    def test_cpf_duplicado_preserva_primeira_ocorrencia(self):
        """Com dois CPFs distintos e duplicatas, a ordem de primeira ocorrência é preservada."""
        texto = "111.444.777-35 depois 529.982.247-25 e de novo 11144477735."
        r = _result(texto)
        assert r["cpf"][0] == "11144477735"
        assert r["cpf"][1] == "52998224725"
        assert len(r["cpf"]) == 2

    def test_cnpj_duplicado_aparece_uma_vez(self):
        """CNPJ pontuado e o mesmo CNPJ só com dígitos no texto → uma única entrada."""
        texto = "CNPJ: 12.345.678/0001-90 e 12345678000190."
        r = _result(texto)
        assert r["cnpj"].count("12345678000190") == 1

    def test_rg_duplicado_aparece_uma_vez(self):
        """RG pontuado e o mesmo RG sem pontuação no texto → uma única entrada."""
        texto = "RG: 12.345.678-9 e também 123456789."
        r = _result(texto)
        assert r["rg"].count("123456789") == 1


# ---------------------------------------------------------------------------
# Cartão de crédito/débito
# ---------------------------------------------------------------------------


class TestCartao:
    def test_cartao_visa_16_digitos_separados(self):
        """Número Visa 4-4-4-4 com espaços deve ser extraído e mascarado."""
        r = _result("Cartão: 4539 1488 0343 6467")
        assert len(r["cartao"]) == 1
        assert r["cartao"][0].endswith("6467")
        assert "4539" not in r["cartao"][0]

    def test_cartao_mastercard_com_hifens(self):
        """Número Mastercard com hífens deve ser extraído e mascarado."""
        r = _result("Número: 5425-2334-3010-9903")
        assert len(r["cartao"]) == 1
        assert r["cartao"][0].endswith("9903")

    def test_cartao_amex_4_6_5(self):
        """Número Amex no formato 4-6-5 deve ser extraído e mascarado."""
        r = _result("AMEX: 3714 496353 98431")
        assert len(r["cartao"]) == 1
        assert r["cartao"][0].endswith("8431")

    def test_cartao_contiguo_16_digitos(self):
        """PAN de 16 dígitos contíguos válido por Luhn deve ser extraído."""
        r = _result("PAN: 4532015112830366")
        assert len(r["cartao"]) == 1
        assert r["cartao"][0].endswith("0366")

    def test_cartao_invalido_luhn_rejeitado(self):
        """Número com checksum de Luhn inválido não deve ser retornado."""
        # 4532015112830367 — último dígito alterado, Luhn inválido
        r = _result("PAN: 4532015112830367")
        assert r["cartao"] == []

    def test_cartao_ausente_retorna_lista_vazia(self):
        """Texto sem número de cartão deve retornar lista vazia."""
        r = _result("Nenhum cartão aqui.")
        assert r["cartao"] == []

    def test_cartao_mascarado_ultimos_quatro_visiveis(self):
        """Apenas os últimos 4 dígitos devem ser visíveis na máscara."""
        r = _result("4539 1488 0343 6467")
        assert len(r["cartao"]) == 1
        pan = r["cartao"][0].replace(" ", "").replace("*", "")
        assert pan == "6467"

    def test_cartao_duplicado_aparece_uma_vez(self):
        """O mesmo PAN repetido no texto deve aparecer uma única vez."""
        r = _result("4539 1488 0343 6467 e novamente 4539148803436467")
        assert len(r["cartao"]) == 1

    def test_cartao_nao_contamina_cpf(self):
        """Dígitos do PAN não devem ser extraídos como CPF."""
        r = _result("Cartão: 4539 1488 0343 6467")
        assert r["cpf"] == []

    def test_texto_vazio_retorna_cartao_vazio(self):
        """String vazia deve retornar cartao vazio sem exceção."""
        r = _result("")
        assert r["cartao"] == []
