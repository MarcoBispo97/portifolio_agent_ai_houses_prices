"""Testes da engenharia de features e do leitor da silver."""

import pandas as pd

from ml.features import criar_features, entradas_brutas, features_das_entradas, ler_silver


def linha_silver(**mudancas) -> pd.DataFrame:
    linha = {
        "Id": 1,
        "SalePrice": 200_000,
        "TotalBsmtSF": 800,
        "1stFlrSF": 900,
        "2ndFlrSF": 700,
        "FullBath": 2,
        "HalfBath": 1,
        "BsmtFullBath": 1,
        "BsmtHalfBath": 0,
        "YrSold": 2010,
        "YearBuilt": 2000,
        "YearRemodAdd": 2005,
        "WoodDeckSF": 100,
        "OpenPorchSF": 50,
        "EnclosedPorch": 0,
        "3SsnPorch": 0,
        "ScreenPorch": 0,
        "OverallQual": 7,
        "GrLivArea": 1600,
        "KitchenQual": "Gd",
        "GarageFinish": "None",
        "Neighborhood": "NAmes",
    }
    return pd.DataFrame([{**linha, **mudancas}])


def test_features_criadas():
    X = criar_features(linha_silver()).iloc[0]
    assert X["TotalSF"] == 2400
    assert X["HouseAge"] == 10
    assert X["YearsSinceRemodel"] == 5
    assert X["TotalPorchSF"] == 150
    assert X["QualityLivingArea"] == 7 * 1600


def test_notas_mantem_a_ordem_e_o_alvo_sai():
    X = criar_features(linha_silver())
    assert X.loc[0, "KitchenQual"] == 4  # Gd
    assert X.loc[0, "GarageFinish"] == 0  # sem garagem
    assert X.loc[0, "Neighborhood"] == "NAmes"  # categoria sem ordem continua texto
    assert "SalePrice" not in X and "Id" not in X


def test_casa_vendida_antes_de_construida_tem_idade_zero():
    assert criar_features(linha_silver(YearBuilt=2011)).loc[0, "HouseAge"] == 0


def test_entradas_brutas_expandem_as_criadas_sem_repetir():
    assert entradas_brutas(["HouseAge", "YearsSinceRemodel", "Neighborhood"]) == [
        "YrSold",
        "YearBuilt",
        "YearRemodAdd",
        "Neighborhood",
    ]


def test_feature_criada_so_entra_com_todas_as_dependencias():
    assert features_das_entradas(["OverallQual", "GrLivArea"]) == [
        "OverallQual",
        "GrLivArea",
        "QualityLivingArea",
    ]
    comprador = ["GrLivArea", "BedroomAbvGr", "TotalBath", "GarageCars", "OverallCond", "Stories"]
    assert features_das_entradas(comprador) == comprador  # nenhuma criada: o modelo usa só elas


def test_banheiros_informados_nao_sao_recalculados():
    """``TotalBath`` vem da silver: o valor do usuário vale, mesmo com as partes típicas."""
    assert criar_features(linha_silver(TotalBath=1.5)).loc[0, "TotalBath"] == 1.5


def test_ler_silver_mantem_a_categoria_none(tmp_path):
    caminho = tmp_path / "silver.csv"
    pd.DataFrame({"GarageType": ["None", "Attchd"], "LotArea": [1, 2]}).to_csv(caminho, index=False)
    assert ler_silver(caminho)["GarageType"].tolist() == ["None", "Attchd"]
