# EDA e ETL: bronze → silver

Esta pasta faz a análise exploratória (EDA) dos preços de casas de Ames, a limpeza que leva
os dados da camada **bronze** (CSV bruto) para a **silver** (CSV limpo) e o **padrão do
bairro**, criado com PCA + K-Means.

```
data/0_bronze  ->  EDA_casas.ipynb + util_etl  ->  data/1_silver  ->  EDA_bairros.ipynb  ->  data/1_silver
 (CSV bruto)        (análise e limpeza)            (CSV limpo)        (PCA + K-Means)         (+ padrão do bairro)
```

A bronze nunca é alterada: toda correção acontece no caminho para a silver e está descrita
abaixo. Modelo, ablação e SHAP (silver → gold) estão no [README principal](../README.md).

## Os dados

[House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
(Kaggle, download gratuito): 1.460 vendas de casas em Ames, Iowa, de 2006 a 2010, com 79
características e o `SalePrice` (US$). O arquivo `data/0_bronze/casas.csv` é o `train.csv` da
competição (baixado do espelho no OpenML, id 42165, que não exige login no Kaggle). O
`test.csv` do Kaggle não tem preços, então não é usado: a avaliação usa uma parte separada do
`train.csv`.

## Estrutura da pasta

| Arquivo | Para que serve |
| --- | --- |
| `EDA_casas.ipynb` | Análise e limpeza, executado com as saídas (salva `data/1_silver/casas.csv`) |
| `EDA_bairros.ipynb` | Padrão do bairro: perfil dos 25 bairros, PCA, cotovelo e silhueta, K-Means, comparação com as alternativas (acrescenta `NeighborhoodClass` à silver e salva `classes_bairro.csv`) |
| `util_etl/limpeza.py` | `LimparCasas`: métodos de limpeza encadeáveis, cada mudança registrada |
| `util_etl/constantes.py` | Quais NA significam "não tem", limites dos outliers, colunas em pés e pés² |

O código do PCA + K-Means fica em `src/ml/bairros.py`, porque o app usa o mesmo na aba
interativa da página "Modelo e EDA". Rode os notebooks nesta ordem: `EDA_casas` recria a
silver, `EDA_bairros` acrescenta o padrão do bairro.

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
    .colunas_do_comprador()
    .em_metros()
    .inteiros()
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
| Vendas parciais de casas enormes a preço de fazenda | `GrLivArea > 4000` pés² (~372 m²) e `SalePrice < 300 mil` | removidas (recomendação do autor da base; o corte roda antes da conversão) | 2 |
| O comprador conta banheiros e andares; a base só traz as partes | `TotalBath` (lavabo = 0,5), `Stories` (2 se há 2º andar) | colunas criadas | todas |
| A base mede em pés e pés²; no Brasil se fala em m² | 17 áreas (`GrLivArea`, `LotArea`, `GarageArea`...) e `LotFrontage` | m² inteiros (× 0,0929) e metros com 1 casa decimal (× 0,3048) | todas |
| O usuário não conhece os 25 bairros | `NeighborhoodClass` (Popular, Médio, Alto padrão, Luxo) | PCA + K-Means no `EDA_bairros.ipynb` | todas |

Princípio: **marcar, não inventar**. Só as 2 vendas atípicas documentadas saem.

> [!NOTE]
> `"None"` é uma categoria de verdade na silver, mas o `pandas.read_csv` transforma o texto
> `None` em NaN por padrão. Leia a silver sempre com `ml.features.ler_silver`.

## Principais achados

- `SalePrice` é assimétrico à direita (assimetria 1,88); o `log1p` leva a 0,12. O modelo aprende
  o log do preço, que também é a métrica do Kaggle (RMSLE).
- Qualidade e tamanho dominam: `OverallQual` (r = 0,82 com o log do preço), área útil, garagem,
  porão e o quão nova é a casa.
- Das características do comprador, área útil (r = 0,73), vagas (0,68) e banheiros (0,68)
  sobem o preço quase em linha reta; quartos pesam pouco sozinhos (0,21), porque repetem a área.
- O estado de conservação tem r ≈ 0, mas não é inútil: casas novas recebem a nota 5 ("média")
  e casas antigas bem cuidadas 6-9; abaixo de 5 o preço despenca. As árvores aprendem isso.
- O bairro pesa: a mediana do mais caro é cerca de 3x a do mais barato. As 4 classes do padrão
  do bairro explicam 51% da variação do log do preço (os 25 nomes, 57%).
