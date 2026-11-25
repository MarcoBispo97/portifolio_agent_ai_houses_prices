# EDA e ETL: bronze → silver

Esta pasta faz a análise exploratória (EDA) dos preços de casas de Ames e a limpeza que leva
os dados da camada **bronze** (CSV bruto) para a **silver** (CSV limpo).

```
data/0_bronze  ->  EDA_casas.ipynb + util_etl  ->  data/1_silver
 (CSV bruto)        (análise e limpeza)            (CSV limpo)
```

A bronze nunca é alterada: toda correção acontece no caminho para a silver e está descrita
abaixo. Features, seleção das 5 características, modelo e SHAP (silver → gold) estão no
[README principal](../README.md).

## Os dados

[House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
(Kaggle): 1.460 vendas de casas em Ames, Iowa, de 2006 a 2010, com 79 características e o
`SalePrice` (US$). O arquivo `data/0_bronze/casas.csv` é o `train.csv` da competição (baixado
do espelho no OpenML, id 42165, que não exige login no Kaggle). O `test.csv` do Kaggle não tem
preços, então não é usado: a avaliação usa uma parte separada do `train.csv`.

## Estrutura da pasta

| Arquivo | Para que serve |
| --- | --- |
| `EDA_casas.ipynb` | Análise e limpeza, executado com as saídas (salva `data/1_silver/casas.csv`) |
| `util_etl/limpeza.py` | `LimparCasas`: métodos de limpeza encadeáveis, cada mudança registrada |
| `util_etl/constantes.py` | Quais NA significam "não tem", limites dos outliers |

Ordem do notebook: visão geral, alvo, nulos, o que move o preço, outliers, qualidade e
localização, limpeza, silver, features criadas e conclusões para o modelo.

## util_etl: a base da limpeza

Mesmo padrão das classes de limpeza do projeto: trabalha numa cópia, todo método devolve
`self` para encadear, e toda mudança vai para um registro.

```python
limpeza = (
    LimparCasas(bronze)
    .preencher_ausencias()
    .imputar_por_grupo("LotFrontage", "Neighborhood")
    .preencher_com("GarageYrBlt", "YearBuilt")
    .preencher_moda("Electrical")
    .codigos_como_categoria()
    .remover_outliers()
)
silver, registro = limpeza.df, limpeza.relatorio()
```

## Bronze → silver: 1.460 → 1.458 linhas

| Problema | Colunas | Correção | Linhas |
| --- | --- | --- | --- |
| NA quer dizer "não tem" | `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`, `Garage*`, `Bsmt*`, `MasVnrType` | categoria `"None"` | até 1.453 por coluna |
| Área/contagem NA porque a parte não existe | `MasVnrArea`, áreas e banheiros do porão, vagas/área da garagem | `0` | 8 |
| Frente do terreno desconhecida | `LotFrontage` | mediana do bairro | 259 |
| Sem garagem, sem ano de garagem | `GarageYrBlt` | copiado de `YearBuilt` | 81 |
| Um sistema elétrico desconhecido | `Electrical` | moda | 1 |
| Código numérico que é categoria | `MSSubClass` (60 = "2 andares, 1946 ou depois") | texto `MS60` | todas |
| Vendas parciais de casas enormes a preço de fazenda | `GrLivArea > 4000` e `SalePrice < 300 mil` | removidas (recomendação do autor da base) | 2 |

Princípio: **marcar, não inventar**. Só as 2 vendas atípicas documentadas saem.

> [!NOTE]
> `"None"` é uma categoria de verdade na silver, mas o `pandas.read_csv` transforma o texto
> `None` em NaN por padrão. Leia a silver sempre com `ml.features.ler_silver`.

## Principais achados

- `SalePrice` é assimétrico à direita (assimetria 1,88); o `log1p` leva a 0,12. O modelo aprende
  o log do preço, que também é a métrica do Kaggle (RMSLE).
- Qualidade e tamanho dominam: `OverallQual` (r = 0,82 com o log do preço), área útil, garagem,
  porão e o quão nova é a casa.
- As principais características são muito correlacionadas entre si (vagas x área da garagem,
  porão x 1º andar). Por isso as 5 características do modelo são escolhidas por seleção
  forward, que não deixa entrar duas que repetem a mesma informação.
- O bairro pesa: a mediana do mais caro é cerca de 3x a do mais barato.
