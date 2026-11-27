"""Testes do padrão do bairro (src/ml/bairros.py): perfil, PCA e K-Means."""

import numpy as np
import pandas as pd

from ml.bairros import (
    agrupar,
    aplicar_classes,
    classificar_bairros,
    perfil_dos_bairros,
    r2_da_classe,
)
from ml.features import CLASSES_BAIRRO


def casas_de_8_bairros() -> pd.DataFrame:
    """8 bairros com padrão crescente: preço, qualidade e área sobem juntos."""
    gerador = np.random.default_rng(0)
    linhas = []
    for nivel in range(8):
        for _ in range(10):
            area = 1000 + 150 * nivel + gerador.normal(0, 30)
            linhas.append(
                {
                    "Neighborhood": f"B{nivel}",
                    "SalePrice": 100_000 * 1.25**nivel * gerador.uniform(0.95, 1.05),
                    "GrLivArea": area,
                    "OverallQual": 3 + nivel // 2,
                    "YearBuilt": 1940 + 8 * nivel,
                    "LotArea": 7000 + 500 * nivel,
                    "GarageCars": nivel // 3,
                    "TotalBath": 1 + nivel / 4,
                    "OverallCond": 5,
                    "KitchenQual": ["Fa", "TA", "Gd", "Ex"][nivel // 2],
                    "ExterQual": ["Fa", "TA", "Gd", "Ex"][nivel // 2],
                }
            )
    return pd.DataFrame(linhas)


def test_perfil_tem_uma_linha_por_bairro_e_as_11_variaveis():
    perfil = perfil_dos_bairros(casas_de_8_bairros())
    assert len(perfil) == 8
    assert perfil["casas"].eq(10).all()
    assert perfil.shape[1] == 1 + 11


def test_classes_seguem_a_ordem_do_preco():
    classes = classificar_bairros(casas_de_8_bairros())
    assert set(classes["classe"]) == set(CLASSES_BAIRRO)
    ordem = classes.sort_values("preco_mediano")["classe"].map(CLASSES_BAIRRO.index)
    assert ordem.is_monotonic_increasing  # bairro mais caro nunca fica numa classe mais baixa
    assert classes.loc["B0", "classe"] == "Popular" and classes.loc["B7", "classe"] == "Luxo"


def test_pc1_cresce_com_o_preco():
    classes = classificar_bairros(casas_de_8_bairros())
    assert np.corrcoef(classes["pc1"], classes["preco_mediano"])[0, 1] > 0.9


def test_bairro_fora_do_treino_recebe_a_classe_mais_comum():
    casas = casas_de_8_bairros()
    classes = classificar_bairros(casas)
    novas = aplicar_classes(pd.DataFrame({"Neighborhood": ["B7", "Atlântida"]}), classes)
    assert novas["NeighborhoodClass"].tolist() == ["Luxo", classes["classe"].mode()[0]]


def test_com_outro_k_os_grupos_tem_nomes_genericos_em_ordem_de_preco():
    perfil = perfil_dos_bairros(casas_de_8_bairros())
    resultado = agrupar(perfil, k=3).perfil.sort_values("preco_mediano")
    assert resultado["classe"].iloc[0] == "Grupo 1" and resultado["classe"].iloc[-1] == "Grupo 3"


def test_todos_os_espacos_e_um_subconjunto_de_variaveis_funcionam():
    perfil = perfil_dos_bairros(casas_de_8_bairros())
    for espaco in ["pc1_preco", "pc1_pc2", "so_preco"]:
        resultado = agrupar(perfil, ["preco_mediano", "qualidade", "area_util"], espaco=espaco)
        assert resultado.pontos.shape == (8, 2)
        assert -1 <= resultado.silhueta <= 1
    assert agrupar(perfil, ["qualidade"]).pca.n_components_ == 1  # 1 variável: só a PC1


def test_r2_da_classe_mede_quanto_do_preco_a_classe_explica():
    casas = casas_de_8_bairros()
    classes = classificar_bairros(casas)["classe"]
    assert 0.8 < r2_da_classe(casas, classes) <= 1  # bairros bem separados pelo preço
    assert r2_da_classe(casas, classes.map(lambda _: "igual")) == 0
