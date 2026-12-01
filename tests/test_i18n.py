"""Idioma da interface: os dois arquivos de textos, números, rótulos e o agente em inglês."""

import re

import pytest

from config import ARQUIVO_MODELO
from graficos import dolar, pct
from i18n import TEXTOS, idioma, lista, numero, t, usar_idioma
from ml.bairros import ESPACOS, VARIAVEIS_PERFIL
from ml.features import CLASSES_BAIRRO, ROTULOS, nome_do_valor, rotulo

CAMPOS = re.compile(r"\{(\w+)\}")
ENTRADAS = [
    "GrLivArea",
    "BedroomAbvGr",
    "TotalBath",
    "GarageCars",
    "OverallCond",
    "Stories",
    "NeighborhoodClass",
]


def test_toda_chave_do_portugues_existe_em_ingles_com_os_mesmos_campos():
    pt, en = TEXTOS["pt"], TEXTOS["en"]
    assert set(pt) - set(en) == set()
    for chave, texto in pt.items():
        if isinstance(texto, list):
            assert len(en[chave]) == len(texto), chave
        else:
            assert set(CAMPOS.findall(texto)) == set(CAMPOS.findall(en[chave])), chave


def test_fora_do_app_o_padrao_e_portugues():
    assert idioma() == "pt"
    assert t("simulador.voltar") == "Voltar para a casa típica"
    with usar_idioma("en"):
        assert idioma() == "en"
        assert t("simulador.voltar") == "Back to the typical house"
        assert t("cartao.faixa", minimo="$1", maximo="$2") == "Likely between $1 and $2"
        assert len(lista("assistente.exemplos")) == 6
    assert idioma() == "pt"


def test_numeros_e_dolares_no_formato_de_cada_idioma():
    assert (numero(1234.5, 1), dolar(215000), dolar(-32400, sinal=True), pct(18.2)) == (
        "1.234,5",
        "US$ 215.000",
        "−US$ 32.400",
        "+18,2%",
    )
    with usar_idioma("en"):
        assert (numero(1234.5, 1), dolar(215000), dolar(32400, sinal=True), pct(-3.25)) == (
            "1,234.5",
            "$215,000",
            "+$32,400",
            "-3.2%",
        )


def test_o_que_aparece_na_tela_tem_traducao_e_o_valor_interno_nao_muda():
    with usar_idioma("en"):
        for coluna in ENTRADAS:
            assert rotulo(coluna) != ROTULOS[coluna], coluna
        nomes = [nome_do_valor("NeighborhoodClass", c) for c in CLASSES_BAIRRO]
        assert nomes == ["Budget", "Mid-range", "Upscale", "Luxury"]
        assert all(f"perfil.{v}" in TEXTOS["en"] for v in VARIAVEIS_PERFIL)
        assert all(f"espacos.{e}" in TEXTOS["en"] for e in ESPACOS)
    assert nome_do_valor("NeighborhoodClass", "Luxo") == "Luxo"
    assert rotulo("GrLivArea") == "Área útil (m²)"


@pytest.mark.skipif(not ARQUIVO_MODELO.exists(), reason="rode python src/treinar.py")
def test_previsao_em_ingles_muda_os_textos_e_nao_o_preco():
    from ml.preditor import PreditorDePreco

    preditor = PreditorDePreco.carregar()
    casa = {"GrLivArea": 180, "NeighborhoodClass": "Luxo"}
    em_portugues = preditor.prever(casa)
    with usar_idioma("en"):
        em_ingles = preditor.prever(casa)
    assert em_ingles.preco == em_portugues.preco
    assert em_ingles.informados == {"Living area (m²)": "180", "Neighborhood tier": "Luxury"}
    assert em_portugues.informados == {"Área útil (m²)": "180", "Padrão do bairro": "Luxo"}


def test_agente_em_ingles_recebe_a_instrucao_de_idioma(novo_agente):
    agente, cliente = novo_agente(["Hi!", "Oi!"])
    agente.responder("hi", idioma="en")
    agente.responder("oi")
    em_ingles, em_portugues = (c["messages"] for c in cliente.chamadas)
    assert em_ingles[1]["role"] == "system" and "inglês" in em_ingles[1]["content"]
    assert [m["role"] for m in em_portugues] == ["system", "user"]  # sem instrução extra
