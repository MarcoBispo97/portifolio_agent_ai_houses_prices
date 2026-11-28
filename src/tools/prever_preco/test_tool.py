"""Testes da tool ``prever_preco``: schema gerado a partir da gold e execução."""

import json

from tests.conftest import PreditorFalso
from tools import Recursos
from tools.prever_preco import tool

ESQUEMA = {
    "GrLivArea": {
        "rotulo": "Área útil (m²)",
        "tipo": "numero",
        "inteiro": True,
        "min": 31.0,
        "max": 416.0,
        "padrao": 136.0,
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
    "NeighborhoodClass": {
        "rotulo": "Padrão do bairro",
        "tipo": "categoria",
        "opcoes": ["Popular", "Luxo"],
        "padrao": "Popular",
        "significados": {"Popular": "bairros Old Town", "Luxo": "bairros Northridge Heights"},
    },
}


def test_schema_tem_um_parametro_opcional_por_caracteristica():
    schema = tool.montar_schema(ESQUEMA)
    propriedades = schema["parameters"]["properties"]
    assert list(propriedades) == list(ESQUEMA)
    assert "required" not in schema["parameters"]  # tudo opcional: casas parecidas completam
    # decimal aceito: o Groq recusaria 167.5 m² num campo "integer"
    assert propriedades["GrLivArea"]["type"] == ["number", "null"]
    assert "31 a 416" in propriedades["GrLivArea"]["description"]


def test_categorias_sao_enums_com_o_significado():
    propriedades = tool.montar_schema(ESQUEMA)["parameters"]["properties"]
    assert propriedades["Neighborhood"]["enum"] == ["NAmes", "NridgHt", None]
    assert "NridgHt=Northridge Heights" in propriedades["Neighborhood"]["description"]
    assert "Gd=Boa" in propriedades["KitchenQual"]["description"]


def test_padrao_do_bairro_lista_os_bairros_de_cada_opcao():
    """O usuário pode dizer o nome do bairro: a descrição diz em qual padrão ele está."""
    descricao = tool.montar_schema(ESQUEMA)["parameters"]["properties"]["NeighborhoodClass"]
    assert descricao["enum"] == ["Popular", "Luxo", None]
    assert "Luxo=bairros Northridge Heights" in descricao["description"]
    assert "nome do bairro" in descricao["description"]


def test_entrada_ignora_campos_vazios():
    assert tool.entrada({"GrLivArea": 167, "Neighborhood": None}) == "GrLivArea=167"
    assert tool.entrada({}) == "(casa típica)"


def test_schema_real_tem_as_7_caracteristicas():
    assert len(tool.SCHEMA["parameters"]["properties"]) == 7


def test_executar_envia_preco_e_shap_ao_llm():
    previsao, texto = tool.executar({"GrLivArea": 167}, Recursos(PreditorFalso(), None))
    enviado = json.loads(texto)
    assert previsao.preco == enviado["preco_previsto_usd"] == 200_000
    assert enviado["faixa_provavel_usd"] == [180_000, 220_000]
    assert enviado["contribuicoes"][0] == {
        "caracteristica": "Área útil (m²)",
        "valor": "167",
        "efeito_usd": 40_000,
        "efeito_pct": 22.1,
    }
