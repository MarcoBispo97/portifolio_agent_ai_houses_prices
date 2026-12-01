"""Engenharia de features (silver -> features do modelo), usada no treino e na previsão.

A mesma função roda no treino e quando o agente pede um preço, então a casa é sempre
descrita para o modelo do mesmo jeito.

Cada feature criada declara as colunas brutas de que depende (``DEPENDENCIAS``): uma delas só
entra no modelo final quando todas as suas colunas estão entre as entradas do usuário.

As 7 entradas do comprador (área, quartos, banheiros, vagas, estado, andares e padrão do
bairro) vêm prontas da silver: ``TotalBath`` e ``Stories`` são criadas na limpeza e
``NeighborhoodClass`` no EDA dos bairros (``EDA/util_etl``).
"""

from __future__ import annotations

import pandas as pd

from i18n import traducao

ALVO = "SalePrice"
ID = "Id"

# Notas de qualidade e conservação do data_description.txt, da pior para a melhor.
ESCALA_QUALIDADE = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
COLUNAS_QUALIDADE = [
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "PoolQC",
]
# Padrão do bairro (EDA/EDA_bairros.ipynb): do mais barato ao mais caro.
COLUNA_CLASSE_BAIRRO = "NeighborhoodClass"
CLASSES_BAIRRO = ["Popular", "Médio", "Alto padrão", "Luxo"]

ESCALAS_ORDINAIS = {
    COLUNA_CLASSE_BAIRRO: {classe: i + 1 for i, classe in enumerate(CLASSES_BAIRRO)},
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "CentralAir": {"N": 0, "Y": 1},
    **dict.fromkeys(COLUNAS_QUALIDADE, ESCALA_QUALIDADE),
}

COLUNAS_VARANDA = ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]

# Feature criada -> colunas brutas de que ela depende.
DEPENDENCIAS = {
    "TotalSF": ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"],
    "HouseAge": ["YrSold", "YearBuilt"],
    "YearsSinceRemodel": ["YrSold", "YearRemodAdd"],
    "TotalPorchSF": COLUNAS_VARANDA,
    "QualityLivingArea": ["OverallQual", "GrLivArea"],
}

# Nomes em português, usados no app, nos gráficos SHAP e pelo agente (o en.yaml traduz).
ROTULOS = {
    "OverallQual": "Qualidade geral (1-10)",
    "OverallCond": "Estado de conservação (1-10)",
    "GrLivArea": "Área útil (m²)",
    "TotalSF": "Área total com porão (m²)",
    "TotalBsmtSF": "Área do porão (m²)",
    "1stFlrSF": "Área do 1º andar (m²)",
    "2ndFlrSF": "Área do 2º andar (m²)",
    "BsmtFinSF1": "Área acabada do porão (m²)",
    "BsmtUnfSF": "Área inacabada do porão (m²)",
    "LotArea": "Área do terreno (m²)",
    "LotFrontage": "Frente do terreno (m)",
    "GarageCars": "Vagas na garagem",
    "GarageArea": "Área da garagem (m²)",
    "GarageFinish": "Acabamento da garagem",
    "GarageType": "Tipo de garagem",
    "GarageYrBlt": "Ano da garagem",
    "YearBuilt": "Ano de construção",
    "YearRemodAdd": "Ano da reforma",
    "YrSold": "Ano da venda",
    "HouseAge": "Idade da casa na venda (anos)",
    "YearsSinceRemodel": "Anos desde a reforma",
    "TotalBath": "Banheiros (lavabo = 0,5)",
    "Stories": "Andares",
    "FullBath": "Banheiros completos",
    "HalfBath": "Lavabos",
    "BsmtFullBath": "Banheiros completos no porão",
    "BsmtHalfBath": "Lavabos no porão",
    "Neighborhood": "Bairro",
    COLUNA_CLASSE_BAIRRO: "Padrão do bairro",
    "MSZoning": "Zoneamento",
    "MSSubClass": "Tipo de moradia",
    "KitchenQual": "Qualidade da cozinha",
    "ExterQual": "Qualidade do acabamento externo",
    "BsmtQual": "Altura/qualidade do porão",
    "BsmtExposure": "Exposição do porão",
    "HeatingQC": "Qualidade do aquecimento",
    "FireplaceQu": "Qualidade da lareira",
    "Fireplaces": "Lareiras",
    "CentralAir": "Ar central",
    "TotalPorchSF": "Área de varandas e deck (m²)",
    "QualityLivingArea": "Qualidade x área útil",
    "TotRmsAbvGrd": "Cômodos acima do solo",
    "BedroomAbvGr": "Quartos",
    "KitchenAbvGr": "Cozinhas acima do solo",
    "MasVnrArea": "Área de revestimento de alvenaria (m²)",
    "Foundation": "Fundação",
    "SaleCondition": "Condição da venda",
    "SaleType": "Tipo de venda",
    "Functional": "Funcionalidade da casa",
    "Condition1": "Proximidade de via/ferrovia",
    "BldgType": "Tipo de construção",
    "HouseStyle": "Estilo da casa",
    "Exterior1st": "Revestimento externo",
    "LotShape": "Formato do terreno",
    "WoodDeckSF": "Área do deck (m²)",
    "OpenPorchSF": "Área da varanda aberta (m²)",
    "PoolArea": "Área da piscina (m²)",
    "MoSold": "Mês da venda",
}

AJUDA_NOTAS = "Ex=Excelente, Gd=Boa, TA=Típica/média, Fa=Regular, Po=Ruim, None=não existe"
_NOTAS = {"Ex": "Excelente", "Gd": "Boa", "TA": "Típica", "Fa": "Regular", "Po": "Ruim"}

# Código -> significado das categorias (data_description.txt), para o usuário e o LLM
# poderem dizer "Northridge Heights" e a tool receber "NridgHt".
SIGNIFICADOS = {
    "Neighborhood": {
        "Blmngtn": "Bloomington Heights",
        "Blueste": "Bluestem",
        "BrDale": "Briardale",
        "BrkSide": "Brookside",
        "ClearCr": "Clear Creek",
        "CollgCr": "College Creek",
        "Crawfor": "Crawford",
        "Edwards": "Edwards",
        "Gilbert": "Gilbert",
        "IDOTRR": "Iowa DOT and Rail Road",
        "MeadowV": "Meadow Village",
        "Mitchel": "Mitchell",
        "NAmes": "North Ames",
        "NoRidge": "Northridge",
        "NPkVill": "Northpark Villa",
        "NridgHt": "Northridge Heights",
        "NWAmes": "Northwest Ames",
        "OldTown": "Old Town",
        "SWISU": "South & West of Iowa State University",
        "Sawyer": "Sawyer",
        "SawyerW": "Sawyer West",
        "Somerst": "Somerset",
        "StoneBr": "Stone Brook",
        "Timber": "Timberland",
        "Veenker": "Veenker",
    },
    "GarageType": {
        "Attchd": "Anexa",
        "Detchd": "Separada",
        "BuiltIn": "Embutida",
        "Basment": "No porão",
        "CarPort": "Cobertura",
        "2Types": "Mais de um tipo",
        "None": "Sem garagem",
    },
    "GarageFinish": {
        "Fin": "Acabada",
        "RFn": "Semiacabada",
        "Unf": "Sem acabamento",
        "None": "Sem garagem",
    },
    "CentralAir": {"Y": "Sim", "N": "Não"},
    "Foundation": {
        "PConc": "Concreto",
        "CBlock": "Bloco de concreto",
        "BrkTil": "Tijolo",
        "Slab": "Laje",
        "Stone": "Pedra",
        "Wood": "Madeira",
    },
    **{coluna: {**_NOTAS, "None": "Não existe"} for coluna in COLUNAS_QUALIDADE},
}


def ler_silver(caminho) -> pd.DataFrame:
    """Lê o CSV da silver mantendo a categoria ``"None"`` (o pandas a lê como NaN por padrão).

    Na silver, ``"None"`` significa "a casa não tem isso" (sem garagem, sem porão): é uma
    categoria de verdade, não um valor faltante.

    Args:
        caminho: CSV da camada silver.

    Returns:
        A tabela limpa.
    """
    return pd.read_csv(caminho, keep_default_na=False, na_values=[""])


def rotulo(feature: str) -> str:
    """Nome de uma feature no idioma da tela (a própria coluna quando não há rótulo).

    Args:
        feature: Nome da coluna, ex.: ``"GrLivArea"``.

    Returns:
        Ex.: ``"Área útil (m²)"``, ou ``"Living area (m²)"`` em inglês.
    """
    return traducao(f"rotulos.{feature}") or ROTULOS.get(feature, feature)


def nome_do_valor(feature: str, valor) -> str:
    """Valor de uma categoria como aparece na tela; o valor interno não muda.

    Args:
        feature: Nome da coluna, ex.: ``"NeighborhoodClass"``.
        valor: Valor como está nos dados, ex.: ``"Luxo"``.

    Returns:
        Ex.: ``"Luxo"``, ou ``"Luxury"`` em inglês.
    """
    return traducao(f"valores.{feature}.{valor}") or str(valor)


def significado(feature: str, codigo, extras: dict | None = None) -> str:
    """Significado de um código, ex.: ``("Neighborhood", "NridgHt")`` -> ``"Northridge Heights"``.

    Args:
        feature: Nome da coluna.
        codigo: Código da categoria, como está nos dados.
        extras: Significados calculados no treino (``esquema_entradas.json``), que valem mais
            que os fixos; ex.: os bairros de cada padrão de bairro.

    Returns:
        O significado, ou o próprio código quando não há.
    """
    if extras and codigo in extras:
        return extras[codigo]
    return SIGNIFICADOS.get(feature, {}).get(codigo, str(codigo))


def criar_features(silver: pd.DataFrame) -> pd.DataFrame:
    """Monta as features do modelo a partir de linhas da silver (sem alvo e sem id).

    Notas (``Ex``, ``Gd``...) viram números, para o modelo ver que "Excelente" está acima de
    "Boa"; as features criadas resumem o que o comprador olha.

    Args:
        silver: Uma ou mais casas com as colunas da silver (``SalePrice`` e ``Id`` são
            descartados se existirem).

    Returns:
        DataFrame com as features brutas + as criadas.
    """
    X = silver.drop(columns=[ALVO, ID], errors="ignore").copy()
    for coluna, escala in ESCALAS_ORDINAIS.items():
        if coluna in X:
            X[coluna] = X[coluna].map(escala).fillna(0).astype(float)

    X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
    X["HouseAge"] = (X["YrSold"] - X["YearBuilt"]).clip(lower=0)
    X["YearsSinceRemodel"] = (X["YrSold"] - X["YearRemodAdd"]).clip(lower=0)
    X["TotalPorchSF"] = X[COLUNAS_VARANDA].sum(axis=1)
    X["QualityLivingArea"] = X["OverallQual"] * X["GrLivArea"]
    return X


def entradas_brutas(features: list[str]) -> list[str]:
    """Colunas brutas da silver necessárias para calcular as features do modelo.

    Args:
        features: Features do modelo (brutas ou criadas).

    Returns:
        Colunas brutas, em ordem estável e sem repetição.
    """
    brutas: list[str] = []
    for feature in features:
        for coluna in DEPENDENCIAS.get(feature, [feature]):
            if coluna not in brutas:
                brutas.append(coluna)
    return brutas


def features_das_entradas(entradas: list[str]) -> list[str]:
    """Features do modelo que dá para calcular só com as entradas escolhidas.

    As entradas entram como estão, e cada feature criada entra se todas as suas
    dependências estiverem entre as entradas (ex.: qualidade + área útil -> ``QualityLivingArea``).

    Args:
        entradas: Colunas brutas que o usuário informa.

    Returns:
        Features do modelo.
    """
    criadas = [f for f, deps in DEPENDENCIAS.items() if set(deps) <= set(entradas)]
    return [*entradas, *criadas]


def colunas_categoricas(X: pd.DataFrame) -> list[str]:
    """Colunas que continuam texto depois de ``criar_features`` (categorias sem ordem).

    Args:
        X: Saída de ``criar_features``.

    Returns:
        Nomes das colunas de texto.
    """
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
