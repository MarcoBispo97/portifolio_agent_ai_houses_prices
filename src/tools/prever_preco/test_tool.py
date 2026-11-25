"""Testes da tool ``prever_preco``: schema gerado a partir da gold e execução."""

import json

from tests.conftest import PreditorFalso
from tools import Recursos
from tools.prever_preco import tool

ESQUEMA = {
    "GrLivArea": {
        "rotulo": "Área útil acima do solo (pés²)",
        "tipo": "numero",
        "inteiro": True,
        "min": 334.0,
        "max": 4476.0,
        "padrao": 1464.0,
    },
    "KitchenQual": {
        "rotulo": "Qualidade da cozinha",
        "tipo": "categoria",
        "opcoes": ["TA", "Gd", "Ex", "Fa"],
        "padrao": "TA",
    },
    "Neighborhood": {
        "rotulo": "Bairro",
        "tipo": "categoria",
        "opcoes": ["NAmes", "NridgHt"],
        "padrao": "NAmes",
    },
}


def test_schema_tem_um_parametro_opcional_por_caracteristica():
    schema = tool.montar_schema(ESQUEMA)
    propriedades = schema["parameters"]["properties"]
    assert list(propriedades) == list(ESQUEMA)
    assert "required" not in schema["parameters"]  # tudo opcional: casas parecidas completam
    assert propriedades["GrLivArea"]["type"] == ["integer", "null"]
    assert "334 a 4476" in propriedades["GrLivArea"]["description"]


def test_categorias_sao_enums_com_o_significado():
    propriedades = tool.montar_schema(ESQUEMA)["parameters"]["properties"]
    assert propriedades["Neighborhood"]["enum"] == ["NAmes", "NridgHt", None]
    assert "NridgHt=Northridge Heights" in propriedades["Neighborhood"]["description"]
    assert "Gd=Boa" in propriedades["KitchenQual"]["description"]


def test_entrada_ignora_campos_vazios():
    assert tool.entrada({"GrLivArea": 1800, "Neighborhood": None}) == "GrLivArea=1800"
    assert tool.entrada({}) == "(casa típica)"


def test_schema_real_tem_as_5_caracteristicas():
    assert len(tool.SCHEMA["parameters"]["properties"]) == 5


def test_executar_envia_preco_e_shap_ao_llm():
    previsao, texto = tool.executar({"GrLivArea": 1800}, Recursos(PreditorFalso(), None))
    enviado = json.loads(texto)
    assert previsao.preco == enviado["preco_previsto_usd"] == 200_000
    assert enviado["faixa_provavel_usd"] == [180_000, 220_000]
    assert enviado["contribuicoes"][0] == {
        "caracteristica": "Área útil acima do solo (pés²)",
        "valor": "1.800",
        "efeito_usd": 40_000,
        "efeito_pct": 22.1,
    }
