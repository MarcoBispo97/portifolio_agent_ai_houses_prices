"""Testes da tool ``consultar_dados``: só um SELECT passa."""

import pandas as pd
import pytest

from tools import Recursos
from tools.consultar_dados import tool
from tools.consultar_dados.banco import BancoSomenteLeitura, ConsultaNaoPermitida, validar_sql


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
