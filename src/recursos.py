"""Recursos compartilhados e em cache das páginas: modelo, banco e relatórios da gold.

A chave do cache inclui a data de alteração da camada gold, então retreinar
(``python src/treinar.py``) é percebido pelo app aberto, sem reiniciar.
"""

from __future__ import annotations

import streamlit as st

from config import ARQUIVO_MODELO, PASTA_GOLD
from ml.preditor import PreditorDePreco
from tools.consultar_dados.banco import BancoSomenteLeitura, carregar_casas
from tools.explicar_modelo.tool import carregar_relatorios


def versao_da_gold() -> float:
    """Data de alteração mais recente dos arquivos da gold (0 quando não há modelo).

    Returns:
        Segundos desde a época.
    """
    arquivos = list(PASTA_GOLD.glob("*"))
    return max((a.stat().st_mtime for a in arquivos), default=0.0)


@st.cache_resource(max_entries=1)
def obter_preditor(versao: float) -> PreditorDePreco:
    """Carrega o modelo uma vez por versão da gold.

    Args:
        versao: ``versao_da_gold()``; faz parte da chave do cache.

    Returns:
        Preditor pronto.
    """
    return PreditorDePreco.carregar(ARQUIVO_MODELO)


@st.cache_resource(max_entries=1)
def obter_banco() -> BancoSomenteLeitura:
    """DuckDB somente leitura sobre a tabela da silver.

    Returns:
        Banco compartilhado por todas as sessões (tem trava para uso concorrente).
    """
    return BancoSomenteLeitura(carregar_casas())


@st.cache_data(max_entries=1)
def obter_relatorios(versao: float) -> dict:
    """Relatórios de treino da camada gold.

    Args:
        versao: ``versao_da_gold()``; faz parte da chave do cache.

    Returns:
        Saída de ``carregar_relatorios``.
    """
    return carregar_relatorios()
