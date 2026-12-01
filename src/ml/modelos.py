"""O modelo de preço: um CatBoost só, com os parâmetros de ``treino.modelo`` no ``config.yaml``.

Ele é treinado em ``log1p(SalePrice)`` porque a métrica do Kaggle é o RMSE do log do preço
(RMSLE): errar US$ 20 mil pesa mais numa casa de US$ 100 mil do que numa de US$ 500 mil. O log
também deixa a distribuição do preço perto da normal (veja o notebook de EDA).

Pré-processamento de árvore: números passam como estão e categorias viram códigos inteiros
(árvores só precisam de uma ordem para dividir).
"""

from __future__ import annotations

import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ml.features import colunas_categoricas


def criar_modelo(X: pd.DataFrame, parametros: dict, semente: int) -> Pipeline:
    """Monta ``pré-processamento -> CatBoost`` com os parâmetros do ``config.yaml``.

    Args:
        X: Tabela de features (define colunas numéricas e categóricas).
        parametros: Hiperparâmetros do CatBoost, ex.: ``{"depth": 5}``.
        semente: Semente aleatória (mesma semente = mesmo modelo).

    Returns:
        Pipeline não treinado, com as etapas ``prep`` e ``modelo``.
    """
    categoricas = colunas_categoricas(X)
    numericas = [c for c in X.columns if c not in categoricas]
    cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    prep = ColumnTransformer([("num", "passthrough", numericas), ("cat", cat, categoricas)])
    catboost = CatBoostRegressor(
        **parametros,
        random_seed=semente,
        verbose=0,
        allow_writing_files=False,  # não cria a pasta catboost_info/
    )
    return Pipeline([("prep", prep), ("modelo", catboost)])
