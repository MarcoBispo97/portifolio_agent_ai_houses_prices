"""Recursos compartilhados e em cache das páginas: modelo, banco e relatórios da gold.

A chave do cache inclui a data de alteração da camada gold, então retreinar
(``python src/treinar.py``) é percebido pelo app aberto, sem reiniciar.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from config import ARQUIVO_MODELO, ARQUIVO_SILVER, CONFIG, PASTA_GOLD
from ml.bairros import Agrupamento, agrupar, perfil_dos_bairros
from ml.features import ler_silver, significado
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


@st.cache_data(max_entries=1)
def obter_bairros_de_treino(versao: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perfil dos bairros e as vendas de treino, para a aba interativa de PCA + K-Means.

    Usa a mesma divisão treino/teste do ``src/treinar.py``: as casas de teste não entram.

    Args:
        versao: Data de alteração da silver; faz parte da chave do cache.

    Returns:
        ``(perfil dos bairros com o nome por extenso, vendas de treino com bairro e preço)``.
    """
    silver = ler_silver(ARQUIVO_SILVER)
    treino, _ = train_test_split(
        silver,
        test_size=CONFIG["treino"]["tamanho_teste"],
        random_state=CONFIG["treino"]["semente"],
    )
    perfil = perfil_dos_bairros(treino)
    perfil["nome"] = [significado("Neighborhood", b) for b in perfil.index]
    return perfil, treino[["Neighborhood", "SalePrice"]]


@st.cache_data(max_entries=64)
def obter_agrupamento(
    versao: float, variaveis: tuple[str, ...], espaco: str, k: int
) -> Agrupamento:
    """PCA + K-Means dos bairros de treino, em cache por combinação de controles.

    Args:
        versao: Data de alteração da silver; faz parte da chave do cache.
        variaveis: Variáveis do perfil no PCA (vazio = todas).
        espaco: Onde o K-Means agrupa (chave de ``ml.bairros.ESPACOS``).
        k: Número de grupos.

    Returns:
        O agrupamento, com o nome de cada bairro no perfil.
    """
    perfil, _ = obter_bairros_de_treino(versao)
    return agrupar(perfil, list(variaveis) or None, espaco, k)
