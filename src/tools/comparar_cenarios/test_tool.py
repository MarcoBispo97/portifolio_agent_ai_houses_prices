"""Testes da tool ``comparar_cenarios`` com o modelo treinado de verdade."""

import json

import pytest

from config import ARQUIVO_MODELO
from ml.preditor import PreditorDePreco
from tools import Recursos
from tools.comparar_cenarios import tool

pytestmark = pytest.mark.skipif(not ARQUIVO_MODELO.exists(), reason="rode python src/treinar.py")

ANTES = {"OverallQual": 8, "GrLivArea": 2000, "Neighborhood": "NridgHt"}


@pytest.fixture(scope="module")
def recursos():
    return Recursos(PreditorDePreco.carregar(), None)


def test_variacoes_somam_a_diferenca_de_preco(recursos):
    comparacao, texto = tool.executar({"antes": ANTES, "mudancas": {"OverallQual": 5}}, recursos)
    soma = sum(v["variacao_usd"] for v in comparacao.variacoes)
    assert soma == pytest.approx(comparacao.diferenca_usd, rel=1e-4)
    enviado = json.loads(texto)
    assert enviado["diferenca_usd"] == round(comparacao.diferenca_usd) < 0
    assert enviado["mudancas"] == {"Qualidade geral (1-10)": "8 → 5"}


def test_campos_que_nao_mudam_ficam_fixos_inclusive_os_assumidos(recursos):
    comparacao, _ = tool.executar({"antes": ANTES, "mudancas": {"OverallQual": 5}}, recursos)
    antes, depois = comparacao.antes.entradas, comparacao.depois.entradas
    assert depois["OverallQual"] == 5
    for campo in ["GrLivArea", "Neighborhood", "BsmtFinSF1", "OverallCond"]:
        assert depois[campo] == antes[campo]  # porão e conservação eram assumidos


def test_variacoes_vem_da_maior_para_a_menor(recursos):
    comparacao, _ = tool.executar({"antes": ANTES, "mudancas": {"GrLivArea": 2500}}, recursos)
    tamanhos = [abs(v["variacao_usd"]) for v in comparacao.variacoes]
    assert tamanhos == sorted(tamanhos, reverse=True)


def test_sem_mudancas_volta_erro_para_o_llm(recursos):
    with pytest.raises(ValueError, match="pelo menos um campo"):
        tool.executar({"antes": ANTES, "mudancas": {}}, recursos)


def test_schema_tem_antes_e_mudancas_com_as_5_caracteristicas():
    parametros = tool.SCHEMA["parameters"]
    assert parametros["required"] == ["antes", "mudancas"]
    for lado in ("antes", "mudancas"):
        assert len(parametros["properties"][lado]["properties"]) == 5


def test_entrada_mostra_antes_e_mudancas():
    assert tool.entrada({"antes": ANTES, "mudancas": {"OverallQual": 5}}) == (
        "OverallQual=8, GrLivArea=2000, Neighborhood=NridgHt → OverallQual=5"
    )
