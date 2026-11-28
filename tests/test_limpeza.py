"""Testes da limpeza bronze -> silver (EDA/util_etl)."""

import numpy as np
import pandas as pd
from util_etl import LimparCasas


def linhas_bronze() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "Neighborhood": ["A", "A", "B"],
            "LotFrontage": [60.0, np.nan, np.nan],
            "GarageType": ["Attchd", np.nan, "Detchd"],
            "GarageArea": [400.0, np.nan, 300.0],
            "GarageYrBlt": [2000.0, np.nan, 1990.0],
            "YearBuilt": [2000, 1975, 1990],
            "MSSubClass": [60, 20, 20],
            "GrLivArea": [1500, 4500, 1200],
            "SalePrice": [200_000, 180_000, 150_000],
        }
    )


def test_ausencia_vira_none_ou_zero():
    df = LimparCasas(linhas_bronze()).preencher_ausencias(["GarageType"], ["GarageArea"]).df
    assert df["GarageType"].tolist() == ["Attchd", "None", "Detchd"]
    assert df["GarageArea"].tolist() == [400.0, 0.0, 300.0]


def test_frente_do_terreno_usa_a_mediana_do_bairro_e_depois_a_geral():
    df = LimparCasas(linhas_bronze()).imputar_por_grupo("LotFrontage", "Neighborhood").df
    assert df["LotFrontage"].tolist() == [60.0, 60.0, 60.0]  # B não tem valor: mediana geral


def test_ano_da_garagem_vem_do_ano_de_construcao():
    df = LimparCasas(linhas_bronze()).preencher_com("GarageYrBlt", "YearBuilt").df
    assert df.loc[1, "GarageYrBlt"] == 1975


def test_venda_parcial_atipica_sai_e_fica_registrada():
    limpeza = LimparCasas(linhas_bronze()).remover_outliers()
    assert limpeza.df["Id"].tolist() == [1, 3]
    assert limpeza.relatorio().iloc[-1]["linhas"] == 1


def test_banheiros_contam_lavabo_como_meio_e_andares_vem_do_2o_andar():
    bronze = pd.DataFrame(
        {
            "FullBath": [2, 1],
            "HalfBath": [1, 0],
            "BsmtFullBath": [1, 0],
            "BsmtHalfBath": [0, 1],
            "2ndFlrSF": [700, 0],
        }
    )
    df = LimparCasas(bronze).colunas_do_comprador().df
    assert df["TotalBath"].tolist() == [3.5, 1.5]
    assert df["Stories"].tolist() == [2, 1]


def test_codigo_vira_categoria_e_a_bronze_nao_muda():
    bronze = linhas_bronze()
    df = LimparCasas(bronze).codigos_como_categoria(["MSSubClass"]).df
    assert df["MSSubClass"].tolist() == ["MS60", "MS20", "MS20"]
    assert bronze["MSSubClass"].tolist() == [60, 20, 20]


def test_areas_viram_metros_quadrados_e_a_frente_vira_metros():
    bronze = pd.DataFrame({"GrLivArea": [1500, 4500], "LotFrontage": [60.0, 80.0]})
    limpeza = LimparCasas(bronze).em_metros(["GrLivArea"], ["LotFrontage"])
    assert limpeza.df["GrLivArea"].tolist() == [139, 418]  # m² inteiros, como nos anúncios
    assert limpeza.df["LotFrontage"].tolist() == [18.3, 24.4]
    assert limpeza.relatorio()["etapa"].tolist() == ["pés² -> m²", "pés -> metros"]
