"""Gráficos que dependem do formato dos dados (resultado de SQL no chat)."""

import pandas as pd

from graficos import resultado_sql


def test_sql_com_rotulo_e_valor_vira_barras_em_dolar():
    tabela = pd.DataFrame({"bairro": ["A", "B", "C"], "preco": [100_000, 300_000, 200_000]})
    barras = resultado_sql(tabela).data[0]
    assert list(barras.y) == ["A", "C", "B"]  # o maior no topo
    assert barras.text[-1] == "US$ 300.000"


def test_sql_sem_grafico_util_fica_so_na_tabela():
    assert resultado_sql(pd.DataFrame({"media": [180_000]})) is None  # uma linha
    assert resultado_sql(pd.DataFrame({"a": ["x", "y"], "b": ["z", "w"]})) is None  # sem número
    assert resultado_sql(pd.DataFrame({"a": [str(i) for i in range(40)], "v": range(40)})) is None
