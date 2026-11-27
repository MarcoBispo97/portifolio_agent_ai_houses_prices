"""Padrão do bairro: os 25 bairros de Ames em 4 classes, com PCA + K-Means (silver -> silver).

O comprador não precisa saber o nome do bairro: basta dizer se é popular, médio, alto padrão
ou de luxo. A classe vem do perfil de cada bairro, calculado só com as casas de treino (a
mesma divisão do ``src/treinar.py``), para o preço das casas de teste não vazar para a feature:

1. **perfil**: 11 variáveis por bairro (preço, preço por pé², qualidade, ano, área, terreno,
   vagas, banheiros, conservação, cozinha e acabamento externo);
2. **PCA** do perfil padronizado: a 1ª componente (PC1) resume o "padrão" do bairro numa
   escala só (sobe com preço, qualidade e acabamento);
3. **K-Means** com 4 grupos sobre [PC1, preço mediano], os dois padronizados; os grupos são
   ordenados pelo preço mediano e recebem os nomes de ``CLASSES_BAIRRO``.

Usado pelo ``EDA/EDA_bairros.ipynb`` (que grava a classe na silver) e pela aba interativa da
página "Modelo e EDA", onde dá para mudar as variáveis, o espaço do cluster e o k.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ml.features import CLASSES_BAIRRO, COLUNA_CLASSE_BAIRRO, ESCALA_QUALIDADE

BAIRRO = "Neighborhood"
PRECO = "preco_mediano"

# Variável do perfil -> (coluna da casa, agregação por bairro, usar log no PCA?, rótulo)
VARIAVEIS_PERFIL = {
    "preco_mediano": ("SalePrice", "median", True, "Preço mediano"),
    "preco_pe2_mediano": ("preco_pe2", "median", True, "Preço por pé²"),
    "qualidade": ("OverallQual", "median", False, "Qualidade geral"),
    "ano_construcao": ("YearBuilt", "median", False, "Ano de construção"),
    "area_util": ("GrLivArea", "median", True, "Área útil"),
    "terreno": ("LotArea", "median", True, "Terreno"),
    "vagas": ("GarageCars", "mean", False, "Vagas na garagem"),
    "banheiros": ("TotalBath", "mean", False, "Banheiros"),
    "conservacao": ("OverallCond", "mean", False, "Estado de conservação"),
    "cozinha": ("nota_cozinha", "mean", False, "Nota da cozinha"),
    "acabamento_externo": ("nota_externa", "mean", False, "Acabamento externo"),
}

# Onde o K-Means agrupa os bairros.
ESPACOS = {
    "pc1_preco": "PC1 + preço mediano (usado no modelo)",
    "pc1_pc2": "PC1 + PC2 (só PCA)",
    "so_preco": "Preço + preço por pé² (sem PCA)",
}
ESPACO_PADRAO = "pc1_preco"


@dataclass
class Agrupamento:
    """Resultado de ``agrupar``: tudo o que o notebook e o app mostram.

    Attributes:
        perfil: Perfil dos bairros com as colunas ``pc1``, ``pc2`` e ``classe``.
        pca: PCA ajustado (todas as componentes) sobre as variáveis escolhidas.
        variaveis: Variáveis do perfil usadas no PCA.
        pontos: Matriz que entrou no K-Means (bairros x 2).
        inercia: Soma das distâncias ao quadrado de cada bairro ao centro do seu grupo.
        silhueta: Silhueta média (-1 a 1; maior = grupos mais separados).
    """

    perfil: pd.DataFrame
    pca: PCA
    variaveis: list[str]
    pontos: np.ndarray
    inercia: float
    silhueta: float


def perfil_dos_bairros(casas: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por bairro: número de vendas e as ``VARIAVEIS_PERFIL``.

    Args:
        casas: Casas da silver (de preferência só as de treino).

    Returns:
        Perfil na escala original (US$, pés², notas), com o bairro no índice.
    """
    casas = casas.assign(
        preco_pe2=casas["SalePrice"] / casas["GrLivArea"],
        nota_cozinha=casas["KitchenQual"].map(ESCALA_QUALIDADE),
        nota_externa=casas["ExterQual"].map(ESCALA_QUALIDADE),
    )
    agregacoes = {nome: (col, agg) for nome, (col, agg, _, _) in VARIAVEIS_PERFIL.items()}
    return casas.groupby(BAIRRO).agg(casas=("SalePrice", "size"), **agregacoes)


def padronizar_perfil(perfil: pd.DataFrame, variaveis: list[str] | None = None) -> pd.DataFrame:
    """Log nas variáveis assimétricas e média 0 / desvio 1 em todas (entrada do PCA).

    Args:
        perfil: Saída de ``perfil_dos_bairros``.
        variaveis: Quais variáveis do perfil usar (padrão: todas).

    Returns:
        As variáveis escolhidas, padronizadas.
    """
    valores = perfil[variaveis or list(VARIAVEIS_PERFIL)].copy()
    for nome in valores.columns:
        if VARIAVEIS_PERFIL[nome][2]:
            valores[nome] = np.log(valores[nome])
    return pd.DataFrame(
        StandardScaler().fit_transform(valores), index=valores.index, columns=valores.columns
    )


def _padronizar(valores) -> np.ndarray:
    """Média 0 e desvio 1 de um vetor (o desvio 0 vira 1, para não dividir por zero)."""
    valores = np.asarray(valores, dtype=float)
    return (valores - valores.mean()) / (valores.std() or 1.0)


def eixo_do_padrao(
    padronizado: pd.DataFrame, preco: pd.Series, semente: int = 42
) -> tuple[pd.DataFrame, PCA]:
    """PCA do perfil: PC1 e PC2, com a PC1 orientada para crescer com o preço.

    Args:
        padronizado: Saída de ``padronizar_perfil``.
        preco: Preço mediano de cada bairro (só orienta o sinal da PC1, que é arbitrário).
        semente: Semente do PCA.

    Returns:
        ``(DataFrame com pc1 e pc2 por bairro, PCA ajustado com todas as componentes)``.
    """
    pca = PCA(random_state=semente).fit(padronizado)
    componentes = pca.transform(padronizado)
    if componentes.shape[1] < 2:  # 1 variável: só existe a PC1
        componentes = np.column_stack([componentes, np.zeros(len(componentes))])
    if np.corrcoef(componentes[:, 0], np.log(preco))[0, 1] < 0:
        componentes[:, 0] *= -1
        pca.components_[0] *= -1
    return pd.DataFrame(componentes[:, :2], index=padronizado.index, columns=["pc1", "pc2"]), pca


def nomear_grupos(grupos: np.ndarray, preco: pd.Series) -> list[str]:
    """Nomeia os grupos do mais barato ao mais caro.

    Com 4 grupos, usa ``CLASSES_BAIRRO`` (Popular ... Luxo); com outro k, "Grupo 1" ... "Grupo k".

    Args:
        grupos: Rótulo do K-Means de cada bairro.
        preco: Preço mediano de cada bairro, na mesma ordem.

    Returns:
        O nome do grupo de cada bairro.
    """
    ordem = pd.Series(np.asarray(preco)).groupby(grupos).median().sort_values().index
    nomes = CLASSES_BAIRRO if len(ordem) == len(CLASSES_BAIRRO) else nomes_genericos(len(ordem))
    por_grupo = {grupo: nomes[i] for i, grupo in enumerate(ordem)}
    return [por_grupo[g] for g in grupos]


def nomes_genericos(k: int) -> list[str]:
    """``["Grupo 1", ..., "Grupo k"]``, do mais barato ao mais caro.

    Args:
        k: Número de grupos.

    Returns:
        Os nomes.
    """
    return [f"Grupo {i + 1}" for i in range(k)]


def agrupar(
    perfil: pd.DataFrame,
    variaveis: list[str] | None = None,
    espaco: str = ESPACO_PADRAO,
    k: int = len(CLASSES_BAIRRO),
    semente: int = 42,
) -> Agrupamento:
    """PCA do perfil + K-Means dos bairros no espaço escolhido.

    Args:
        perfil: Saída de ``perfil_dos_bairros``.
        variaveis: Variáveis do perfil que entram no PCA (padrão: todas).
        espaco: Uma chave de ``ESPACOS``.
        k: Número de grupos.
        semente: Semente do PCA e do K-Means.

    Returns:
        O agrupamento, com o perfil acrescido de ``pc1``, ``pc2`` e ``classe``.
    """
    variaveis = variaveis or list(VARIAVEIS_PERFIL)
    padronizado = padronizar_perfil(perfil, variaveis)
    componentes, pca = eixo_do_padrao(padronizado, perfil[PRECO], semente)
    if espaco == "pc1_preco":
        pontos = np.column_stack(
            [_padronizar(componentes["pc1"]), _padronizar(np.log(perfil[PRECO]))]
        )
    elif espaco == "pc1_pc2":
        pontos = np.column_stack([_padronizar(componentes["pc1"]), _padronizar(componentes["pc2"])])
    else:
        pontos = padronizar_perfil(perfil, [PRECO, "preco_pe2_mediano"]).to_numpy()
    kmeans = KMeans(k, n_init=20, random_state=semente).fit(pontos)
    resultado = perfil.assign(
        pc1=componentes["pc1"],
        pc2=componentes["pc2"],
        classe=nomear_grupos(kmeans.labels_, perfil[PRECO]),
    )
    return Agrupamento(
        perfil=resultado,
        pca=pca,
        variaveis=variaveis,
        pontos=pontos,
        inercia=float(kmeans.inertia_),
        silhueta=float(silhouette_score(pontos, kmeans.labels_)),
    )


def r2_da_classe(casas: pd.DataFrame, classes: pd.Series) -> float:
    """Quanto da variação do log do preço a classe do bairro explica sozinha.

    Args:
        casas: Casas com ``Neighborhood`` e ``SalePrice``.
        classes: Classe de cada bairro (índice = bairro).

    Returns:
        R² entre 0 e 1 (a média do log do preço dentro de cada classe como previsão).
    """
    log_preco = np.log1p(casas["SalePrice"])
    media = log_preco.groupby(casas[BAIRRO].map(classes)).transform("mean")
    return float(1 - ((log_preco - media) ** 2).sum() / ((log_preco - log_preco.mean()) ** 2).sum())


def classificar_bairros(casas: pd.DataFrame, semente: int = 42) -> pd.DataFrame:
    """Perfil + PCA + K-Means com a configuração do modelo: a classe de cada bairro.

    Args:
        casas: Casas de treino.
        semente: Semente do PCA e do K-Means.

    Returns:
        ``perfil_dos_bairros`` mais ``pc1``, ``pc2`` e ``classe``, do mais barato ao mais caro.
    """
    resultado = agrupar(perfil_dos_bairros(casas), semente=semente).perfil
    return resultado.sort_values(PRECO)


def aplicar_classes(casas: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta a coluna ``NeighborhoodClass`` às casas.

    Um bairro que não estava no treino recebe a classe mais comum.

    Args:
        casas: Tabela da silver.
        classes: Saída de ``classificar_bairros``.

    Returns:
        Cópia das casas com a coluna nova.
    """
    mais_comum = classes["classe"].mode()[0]
    return casas.assign(
        **{COLUNA_CLASSE_BAIRRO: casas[BAIRRO].map(classes["classe"]).fillna(mais_comum)}
    )
