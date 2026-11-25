"""Tool ``explicar_modelo``: como o modelo foi escolhido e o que pesa no preço em geral.

Lê os relatórios que o ``src/treinar.py`` grava na camada gold: comparação de modelos,
seleção forward das características, métricas no teste e importância SHAP global.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd

from config import PASTA_GOLD

if TYPE_CHECKING:
    from tools import Recursos

NOME = "explicar_modelo"
SCHEMA = {
    "name": NOME,
    "description": "Fatos sobre o modelo de ML: qual modelo venceu a comparação e por quê "
    "(erro de validação cruzada de cada candidato), quais 5 características da casa foram "
    "escolhidas e como, o erro em casas nunca vistas no treino e a importância SHAP global "
    "(o que pesa no preço em geral). Sem parâmetros.",
    "parameters": {"type": "object", "properties": {}},
}
ERROS = (FileNotFoundError,)


def carregar_relatorios() -> dict:
    """Lê os relatórios de treino da camada gold.

    Returns:
        ``{"metricas", "comparacao", "comparacao_todas", "selecao", "ranking", "importancia"}``.

    Raises:
        FileNotFoundError: Se o modelo ainda não foi treinado.
    """
    return {
        "metricas": json.loads((PASTA_GOLD / "metricas.json").read_text(encoding="utf-8")),
        "comparacao": pd.read_csv(PASTA_GOLD / "comparacao_modelos.csv"),
        "comparacao_todas": pd.read_csv(PASTA_GOLD / "comparacao_todas_features.csv"),
        "selecao": pd.read_csv(PASTA_GOLD / "selecao_forward.csv"),
        "ranking": pd.read_csv(PASTA_GOLD / "ranking_caracteristicas.csv"),
        "importancia": pd.read_csv(PASTA_GOLD / "importancia_global.csv"),
    }


def entrada(args: dict) -> str:
    """Mostra de onde vêm os fatos em "Ferramentas usadas".

    Args:
        args: Sem argumentos.

    Returns:
        A origem dos dados.
    """
    return "relatórios de data/2_gold"


def executar(args: dict, recursos: Recursos) -> tuple:
    """Resume os relatórios para o LLM.

    Args:
        args: Sem argumentos.
        recursos: Não usado; existe para seguir o contrato das tools.

    Returns:
        ``(relatórios para a tela, JSON para o LLM)``.
    """
    relatorios = carregar_relatorios()
    metricas = relatorios["metricas"]
    resumo = {
        "melhor_modelo": metricas["nome_modelo"],
        "metrica": "RMSE do log do preço = RMSLE do Kaggle; quanto menor, melhor",
        "casas": {"treino": metricas["n_treino"], "teste": metricas["n_teste"]},
        "caracteristicas_escolhidas": metricas["entradas"],
        "features_do_modelo": metricas["features"],
        "features_disponiveis": metricas["n_features_disponiveis"],
        "selecao_forward": relatorios["selecao"][["passo", "rotulo", "cv_rmse"]]
        .round(4)
        .to_dict("records"),
        "teste_5_caracteristicas": metricas["teste"],
        "teste_todas_as_features": metricas["teste_todas_features"],
        "preco_base_usd": round(metricas["preco_base"]),
        "comparacao_modelos_cv": relatorios["comparacao"][["modelo", "tipo", "cv_rmse"]]
        .round(4)
        .to_dict("records"),
        "importancia_global": relatorios["importancia"][["rotulo", "efeito_tipico_pct"]].to_dict(
            "records"
        ),
    }
    return relatorios, json.dumps(resumo, ensure_ascii=False)
