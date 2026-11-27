"""Tool ``explicar_modelo``: como o modelo foi escolhido e o que pesa no preço em geral.

Lê os relatórios que o ``src/treinar.py`` grava na camada gold: comparação de modelos,
ablação das características do comprador, métricas no teste e importância SHAP global, além
dos padrões de bairro da silver (PCA + K-Means do ``EDA/EDA_bairros.ipynb``).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd

from config import ARQUIVO_SILVER, PASTA_GOLD

if TYPE_CHECKING:
    from tools import Recursos

NOME = "explicar_modelo"
SCHEMA = {
    "name": NOME,
    "description": "Fatos sobre o modelo de ML: qual modelo venceu a comparação e por quê "
    "(erro de validação cruzada de cada candidato), quais características do comprador ele "
    "usa e quanto cada uma ajuda (ablação), como o padrão do bairro foi criado (PCA + "
    "clusters), o erro em casas nunca vistas no treino e a importância SHAP global (o que "
    "pesa no preço em geral). Sem parâmetros.",
    "parameters": {"type": "object", "properties": {}},
}
ERROS = (FileNotFoundError,)


def carregar_relatorios() -> dict:
    """Lê os relatórios de treino da camada gold.

    Returns:
        ``{"metricas", "comparacao", "comparacao_todas", "ablacao", "importancia", "bairros"}``.

    Raises:
        FileNotFoundError: Se o modelo ainda não foi treinado.
    """
    return {
        "metricas": json.loads((PASTA_GOLD / "metricas.json").read_text(encoding="utf-8")),
        "comparacao": pd.read_csv(PASTA_GOLD / "comparacao_modelos.csv"),
        "comparacao_todas": pd.read_csv(PASTA_GOLD / "comparacao_todas_features.csv"),
        "ablacao": pd.read_csv(PASTA_GOLD / "ablacao_entradas.csv"),
        "importancia": pd.read_csv(PASTA_GOLD / "importancia_global.csv"),
        "bairros": pd.read_csv(ARQUIVO_SILVER.parent / "classes_bairro.csv"),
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
        "por_que_essas": "são o que um comprador sabe responder sobre a casa; o bairro entra "
        "como padrão (Popular, Médio, Alto padrão, Luxo) em vez dos 25 nomes",
        "ablacao_erro_sem_cada_uma": relatorios["ablacao"][["rotulo", "aumento_do_erro"]]
        .round(4)
        .to_dict("records"),
        "padrao_do_bairro": {
            "como": "perfil de 11 variáveis por bairro (casas de treino) -> PCA (a 1ª "
            "componente resume o padrão) -> K-Means com 4 grupos sobre PC1 e preço mediano",
            "classes": relatorios["bairros"]
            .groupby("classe")["nome"]
            .apply(lambda nomes: ", ".join(nomes))
            .to_dict(),
        },
        "teste_caracteristicas_do_comprador": metricas["teste"],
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
