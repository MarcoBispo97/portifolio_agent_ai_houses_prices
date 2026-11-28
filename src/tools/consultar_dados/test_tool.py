"""Testes da tool ``consultar_dados``: só um SELECT passa."""

import pandas as pd
import pytest

from tools import Recursos
from tools.consultar_dados import tool
from tools.consultar_dados.banco import (
    BancoSomenteLeitura,
    ConsultaNaoPermitida,
    carregar_casas,
    validar_sql,
)


@pytest.fixture
def banco():
    casas = pd.DataFrame({"Neighborhood": ["NAmes", "NridgHt"], "SalePrice": [150_000, 320_000]})
    return BancoSomenteLeitura(casas)


@pytest.mark.parametrize(
    ("sql", "mensagem"),
    [
        ("DELETE FROM casas", "Apenas consultas SELECT"),
        ("SELECT 1; DROP TABLE casas", "um comando por vez"),
        ("WITH x AS (SELECT 1) INSERT INTO casas SELECT * FROM x", "INSERT"),
        ("SELECT * FROM read_csv('C:/segredos.csv')", "IO Error|Permission|disabled"),
        ("", "vazia"),
    ],
)
def test_so_leitura_e_permitida(banco, sql, mensagem):
    with pytest.raises(Exception, match=mensagem):
        banco.consultar(sql)


def test_validar_tira_o_ponto_e_virgula_do_final():
    assert validar_sql(" SELECT 1 ; ") == "SELECT 1"
    with pytest.raises(ConsultaNaoPermitida):
        validar_sql("PRAGMA version")


def test_executar_devolve_linhas_para_a_tela_e_json_para_o_llm(banco):
    sql = "SELECT Neighborhood, SalePrice FROM casas ORDER BY SalePrice DESC LIMIT 1"
    df, texto = tool.executar({"sql": sql}, Recursos(None, banco))
    assert df["Neighborhood"].tolist() == ["NridgHt"]
    assert texto == '[{"Neighborhood":"NridgHt","SalePrice":320000}]'


def test_padrao_do_bairro_ordena_do_popular_ao_luxo():
    """ORDER BY no padrão do bairro segue o preço, não o alfabeto (Alto padrão vinha antes)."""
    classes = pd.Categorical(
        ["Luxo", "Alto padrão", "Popular", "Médio"],
        categories=["Popular", "Médio", "Alto padrão", "Luxo"],
        ordered=True,
    )
    banco = BancoSomenteLeitura(
        pd.DataFrame({"NeighborhoodClass": classes, "SalePrice": [4, 3, 1, 2]})
    )
    df = banco.consultar("SELECT NeighborhoodClass FROM casas ORDER BY NeighborhoodClass")
    assert df["NeighborhoodClass"].tolist() == ["Popular", "Médio", "Alto padrão", "Luxo"]
    assert df["NeighborhoodClass"].dtype == object  # o ENUM volta como texto para a tela


def test_carregar_casas_guarda_o_padrao_do_bairro_em_ordem_de_preco():
    casas = carregar_casas()
    assert list(casas["NeighborhoodClass"].cat.categories) == [
        "Popular",
        "Médio",
        "Alto padrão",
        "Luxo",
    ]
