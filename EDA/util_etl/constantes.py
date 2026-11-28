"""Constantes da limpeza bronze -> silver dos preços de casas de Ames.

O significado de cada coluna vem do ``data_description.txt`` da competição do Kaggle
"House Prices - Advanced Regression Techniques" (Dean De Cock, Ames, Iowa, 2006-2010).
"""

# Nestas colunas, NA NÃO é "desconhecido": significa que a casa não tem aquilo (sem acesso
# por viela, sem porão, sem garagem, sem piscina...). Viram a categoria "None".
AUSENCIA_CATEGORICA = [
    "Alley",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
    "MasVnrType",
]

# Áreas e contagens que são NA porque a parte da casa não existe: o valor certo é 0.
AUSENCIA_NUMERICA = [
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "GarageArea",
]

# Códigos numéricos que são categorias (MSSubClass 60 é "2 andares, 1946 ou depois", não
# "o dobro" do código 30).
CODIGOS_CATEGORICOS = ["MSSubClass"]

# De Cock (autor da base) recomenda tirar casas com mais de 4000 pés² (~372 m²) de área útil:
# 2 delas são vendas parciais de casas enormes a preço de fazenda, que ensinam ao modelo que
# mais área diminui o preço. O limite fica em pés² porque o corte roda antes da conversão.
OUTLIER_AREA_MINIMA = 4000
OUTLIER_PRECO_MAXIMO = 300_000

# A base mede em pés e pés²; a silver guarda em metros e m², como se anuncia no Brasil.
M2_POR_PE2 = 0.09290304
M_POR_PE = 0.3048
AREAS_PES2 = [
    "LotArea",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
]
COMPRIMENTOS_PES = ["LotFrontage"]

ALVO = "SalePrice"
ID = "Id"
