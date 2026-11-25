"""Modelos candidatos e o pré-processamento de cada um, todos treinados em ``log1p(SalePrice)``.

O alvo fica em log porque a métrica do Kaggle é o RMSE do log do preço (RMSLE): errar
US$ 20 mil pesa mais numa casa de US$ 100 mil do que numa de US$ 500 mil. O log também deixa
a distribuição do preço perto da normal (veja o notebook de EDA).

Dois tipos de pré-processamento:

* ``linear``: áreas assimétricas recebem ``log1p``, tudo é padronizado e as categorias
  viram one-hot (modelos lineares precisam de números na mesma escala);
* ``arvore``: números passam como estão e categorias viram códigos inteiros (árvores só
  precisam de uma ordem para dividir).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor

from ml.features import colunas_categoricas

SEMENTE = 42
LIMIAR_ASSIMETRIA = 0.75  # |assimetria| acima disso recebe log1p nos modelos lineares


class LogAssimetricas(BaseEstimator, TransformerMixin):
    """Aplica ``log1p`` nas colunas não negativas com assimetria acima do limiar.

    Áreas (terreno, varanda, porão) têm caudas longas à direita; o log impede que poucas
    casas enormes dominem os coeficientes dos modelos lineares.

    Args:
        limiar: Assimetria mínima, em valor absoluto, para aplicar o log.
    """

    def __init__(self, limiar: float = LIMIAR_ASSIMETRIA):
        self.limiar = limiar

    def fit(self, X, y=None):
        """Encontra as colunas assimétricas.

        Args:
            X: Matriz numérica.
            y: Ignorado.

        Returns:
            ``self``.
        """
        tabela = pd.DataFrame(X)
        assimetria = tabela.skew().abs().fillna(0)
        self.colunas_ = np.where((assimetria > self.limiar) & (tabela.min() >= 0))[0]
        return self

    def transform(self, X):
        """Aplica ``log1p`` nas colunas encontradas no ``fit``.

        Args:
            X: Matriz numérica.

        Returns:
            Matriz com o mesmo formato.
        """
        saida = np.asarray(X, dtype=float).copy()
        saida[:, self.colunas_] = np.log1p(np.clip(saida[:, self.colunas_], 0, None))
        return saida


def criar_preprocessamento(tipo: str, X: pd.DataFrame) -> ColumnTransformer:
    """Monta o pré-processamento de um tipo de modelo.

    Args:
        tipo: ``"linear"`` ou ``"arvore"``.
        X: Tabela de features (só para saber quais colunas são categóricas).

    Returns:
        ``ColumnTransformer`` não treinado, com os transformadores ``num`` e ``cat``.
    """
    categoricas = colunas_categoricas(X)
    numericas = [c for c in X.columns if c not in categoricas]
    if tipo == "linear":
        num = Pipeline([("log", LogAssimetricas()), ("escala", StandardScaler())])
        cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        num = "passthrough"
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer([("num", num, numericas), ("cat", cat, categoricas)])


# nome -> (tipo, modelo). Hiperparâmetros: bons pontos de partida conhecidos para Ames; o
# treinar.py ajusta a regularização dos lineares com validação cruzada.
CANDIDATOS = {
    "Ridge": ("linear", Ridge(alpha=10.0)),
    "Lasso": ("linear", Lasso(alpha=0.0005, max_iter=50_000)),
    "ElasticNet": ("linear", ElasticNet(alpha=0.0008, l1_ratio=0.5, max_iter=50_000)),
    "RandomForest": (
        "arvore",
        RandomForestRegressor(n_estimators=500, max_features=0.33, n_jobs=-1, random_state=SEMENTE),
    ),
    "GradientBoosting": (
        "arvore",
        GradientBoostingRegressor(
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.8,
            max_features="sqrt",
            random_state=SEMENTE,
        ),
    ),
    "LightGBM": (
        "arvore",
        LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.02,
            num_leaves=8,
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.4,
            random_state=SEMENTE,
            verbose=-1,
        ),
    ),
    "XGBoost": (
        "arvore",
        XGBRegressor(
            n_estimators=2000,
            learning_rate=0.02,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.4,
            random_state=SEMENTE,
            n_jobs=-1,
        ),
    ),
    "CatBoost": (
        "arvore",
        CatBoostRegressor(
            iterations=2000,
            learning_rate=0.03,
            depth=5,
            random_seed=SEMENTE,
            verbose=0,
            allow_writing_files=False,  # não cria a pasta catboost_info/
        ),
    ),
}


def tipo_de(nome: str) -> str:
    """Tipo de pré-processamento de um candidato.

    Args:
        nome: Nome do candidato, ex.: ``"Lasso"``.

    Returns:
        ``"linear"`` ou ``"arvore"``.
    """
    return CANDIDATOS[nome][0]


def criar_pipeline(nome: str, X: pd.DataFrame, **parametros) -> Pipeline:
    """Monta ``pré-processamento -> modelo`` para um candidato.

    Args:
        nome: Nome do candidato (chave de ``CANDIDATOS``).
        X: Tabela de features (define colunas numéricas e categóricas).
        **parametros: Hiperparâmetros que substituem os padrões (ex.: ``alpha=0.001``).

    Returns:
        Pipeline não treinado, com as etapas ``prep`` e ``modelo``.
    """
    tipo, estimador = CANDIDATOS[nome]
    return Pipeline(
        [
            ("prep", criar_preprocessamento(tipo, X)),
            ("modelo", clone(estimador).set_params(**parametros)),
        ]
    )


class Blend(BaseEstimator, RegressorMixin):
    """Média ponderada de pipelines candidatos (no espaço do log).

    O blend mantém a explicação exata: os valores SHAP de uma média ponderada são a média
    ponderada dos valores SHAP de cada membro (veja ``ml.explicar``).

    Args:
        membros: Nomes dos candidatos, ex.: ``("Lasso", "XGBoost")``.
        pesos: Um peso por membro (normalizados para somar 1).
        parametros: ``{nome: hiperparâmetros}`` opcionais dos membros.
    """

    def __init__(self, membros: tuple, pesos: tuple, parametros: dict | None = None):
        self.membros = membros
        self.pesos = pesos
        self.parametros = parametros

    def fit(self, X: pd.DataFrame, y):
        """Treina todos os membros com os mesmos dados.

        Args:
            X: Tabela de features.
            y: ``log1p(SalePrice)``.

        Returns:
            ``self``.
        """
        parametros = self.parametros or {}
        total = sum(self.pesos)
        self.pesos_ = [p / total for p in self.pesos]
        self.pipelines_ = [
            criar_pipeline(m, X, **parametros.get(m, {})).fit(X, y) for m in self.membros
        ]
        return self

    def predict(self, X: pd.DataFrame):
        """Média ponderada das previsões dos membros.

        Args:
            X: Tabela de features.

        Returns:
            ``log1p(SalePrice)`` previsto.
        """
        return sum(
            p * pipe.predict(X) for p, pipe in zip(self.pesos_, self.pipelines_, strict=True)
        )


def criar_modelo(nome: str, X: pd.DataFrame, parametros: dict | None = None):
    """Monta qualquer modelo da comparação: um candidato ou um blend.

    Nomes de blend têm o formato ``"Blend(Lasso+XGBoost)"``.

    Args:
        nome: Nome do candidato ou do blend.
        X: Tabela de features.
        parametros: ``{candidato: hiperparâmetros}`` encontrados no ajuste.

    Returns:
        Pipeline ou ``Blend`` não treinado.
    """
    parametros = parametros or {}
    if nome.startswith("Blend("):
        membros = tuple(nome[len("Blend(") : -1].split("+"))
        return Blend(membros, (1.0,) * len(membros), parametros)
    return criar_pipeline(nome, X, **parametros.get(nome, {}))
