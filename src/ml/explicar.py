"""Explicação SHAP por feature original do modelo de árvore.

O SHAP divide uma previsão em "base + uma contribuição por feature". O modelo trabalha com o
log do preço, então as contribuições estão em unidades de log; o ``ml.preditor`` as converte
em dólares e porcentagens para o usuário. O ``TreeExplainer`` é exato e rápido.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


class ExplicadorShap:
    """Explica previsões de um pipeline treinado, por feature original.

    Args:
        modelo: ``Pipeline`` treinado (``prep`` -> ``modelo``), de ``ml.modelos.criar_modelo``.
    """

    def __init__(self, modelo: Pipeline):
        self.modelo = modelo
        self.prep = modelo.named_steps["prep"]
        self.colunas = [
            coluna
            for nome, _, colunas in self.prep.transformers_
            if nome != "remainder"
            for coluna in colunas
        ]
        self.explicador = shap.TreeExplainer(modelo.named_steps["modelo"])

    def explicar(self, X: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """Valores SHAP de cada linha, uma coluna por feature original.

        ``base + linha.sum()`` é igual à previsão do modelo (log do preço) em cada linha.

        Args:
            X: Tabela de features com as mesmas colunas do treino.

        Returns:
            ``(base em log do preço, DataFrame de contribuições com o índice/colunas de X)``.
        """
        valores = np.asarray(self.explicador.shap_values(self.prep.transform(X)), dtype=float)
        contribuicoes = pd.DataFrame(valores, index=X.index, columns=self.colunas)
        base = float(np.ravel(self.explicador.expected_value)[0])
        return base, contribuicoes[X.columns]
