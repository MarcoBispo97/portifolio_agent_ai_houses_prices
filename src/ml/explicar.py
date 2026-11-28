"""Explicação SHAP por feature original, para qualquer modelo da comparação.

O SHAP divide uma previsão em "base + uma contribuição por feature". O modelo trabalha com o
log do preço, então as contribuições estão em unidades de log; o ``ml.preditor`` as converte
em dólares e porcentagens para o usuário.

* modelos de árvore usam ``TreeExplainer`` (exato e rápido);
* modelos lineares usam ``LinearExplainer`` (exato: coeficiente x distância da média);
* um blend é a soma ponderada das explicações dos membros (também exata).

O one-hot transforma ``Neighborhood`` em ~25 colunas; as contribuições delas são somadas de
volta, então o usuário vê sempre um valor por feature original.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.modelos import Blend

MODELOS_LINEARES = (Ridge, Lasso, ElasticNet)


def colunas_de_saida(prep) -> list[str]:
    """Feature original por trás de cada coluna gerada pelo pré-processamento.

    Args:
        prep: ``ColumnTransformer`` treinado, de ``ml.modelos.criar_preprocessamento``.

    Returns:
        Um nome de coluna original por coluna de saída (one-hot repete o nome).
    """
    nomes: list[str] = []
    for nome, transformador, colunas in prep.transformers_:
        if nome == "remainder" or len(colunas) == 0:  # sem colunas, o sklearn não treina
            continue
        if isinstance(transformador, OneHotEncoder):
            for coluna, categorias in zip(colunas, transformador.categories_, strict=True):
                nomes.extend([coluna] * len(categorias))
        else:
            nomes.extend(colunas)
    return nomes


class ExplicadorShap:
    """Explica previsões de um pipeline ou blend treinado, por feature original.

    Args:
        modelo: ``Pipeline`` treinado (``prep`` -> ``modelo``) ou ``Blend``.
        fundo: Amostra de casas do treino; os lineares medem o efeito de cada feature como a
            distância da média dessa amostra (no máximo 100 linhas).
    """

    def __init__(self, modelo, fundo: pd.DataFrame):
        self.modelo = modelo
        if isinstance(modelo, Blend):
            self.membros = [
                (peso, ExplicadorShap(pipeline, fundo))
                for peso, pipeline in zip(modelo.pesos_, modelo.pipelines_, strict=True)
            ]
            return
        if not isinstance(modelo, Pipeline):
            raise TypeError(f"Modelo não suportado: {type(modelo).__name__}")
        self.membros = None
        self.prep = modelo.named_steps["prep"]
        estimador = modelo.named_steps["modelo"]
        self.colunas = colunas_de_saida(self.prep)
        if isinstance(estimador, MODELOS_LINEARES):
            self.explicador = shap.LinearExplainer(estimador, self.prep.transform(fundo))
        else:
            self.explicador = shap.TreeExplainer(estimador)

    def explicar(self, X: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """Valores SHAP de cada linha, uma coluna por feature original.

        ``base + linha.sum()`` é igual à previsão do modelo (log do preço) em cada linha.

        Args:
            X: Tabela de features com as mesmas colunas do treino.

        Returns:
            ``(base em log do preço, DataFrame de contribuições com o índice/colunas de X)``.
        """
        if self.membros is not None:
            base, total = 0.0, None
            for peso, membro in self.membros:
                base_membro, valores = membro.explicar(X)
                base += peso * base_membro
                total = peso * valores if total is None else total + peso * valores
            return base, total

        valores = np.asarray(self.explicador.shap_values(self.prep.transform(X)), dtype=float)
        por_saida = pd.DataFrame(valores, index=X.index, columns=self.colunas)
        por_feature = por_saida.T.groupby(level=0, sort=False).sum().T
        base = float(np.ravel(self.explicador.expected_value)[0])
        return base, por_feature.reindex(columns=X.columns, fill_value=0.0)
