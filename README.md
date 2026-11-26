# Valora: avaliação de imóveis com IA explicável

[![Abrir no Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://valora-ia.streamlit.app/)

**App no ar:** https://valora-ia.streamlit.app/ (se estiver hibernando, clique em "Wake up" e aguarde ~30 s)

Projeto de portfólio de ponta a ponta que junta **IA clássica** e **agente de IA**:

- um modelo de regressão treinado com a base **House Prices** do Kaggle (Ames, Iowa) prevê o
  preço a partir de **apenas 5 características da casa**;
- um agente de exemplo com LLM (Groq, tool calling) obtém esse preço **por uma ferramenta**,
  nunca chutando;
- a mesma ferramenta devolve os **valores SHAP** da previsão, e o agente explica no chat o que
  aumenta e o que diminui o preço, em dólares e em %.

## Demonstração

[![Valora rodando: o agente compara dois cenários e mostra as cascatas SHAP de antes e depois na própria conversa](docs/capa_demo.jpg)](docs/valora_demo.mp4)

**[▶ Assistir ao vídeo (2 min, MP4)](docs/valora_demo.mp4)**: gravação real do app, com o LLM
respondendo de verdade. O usuário pergunta o preço de uma casa, o agente chama o modelo de ML e
a cascata SHAP aparece na conversa; depois o simulador muda as 5 características, a página do
modelo mostra a seleção e a comparação, e o "e se a qualidade fosse 5?" compara os dois
cenários com a diferença calculada pelo código.

```
data/0_bronze ──notebook EDA + util_etl──> data/1_silver ──src/treinar.py──> data/2_gold
 (CSV Kaggle)    (análise, limpeza)          (CSV limpo)    (8 modelos,      (modelo + SHAP
                                                 │           blends, SHAP,     + relatórios)
                                                 │           seleção forward)      │
                                                 ▼                                 ▼
                                  consultar_dados (SQL, DuckDB)      prever_preco (ML + SHAP)
                                                 └───────────────┬─────────────────┘
                                                                 ▼          explicar_modelo
                                         Agente (Groq, gpt-oss-120b, tool calling) ◄──┘
                                                                 ▼
                                  App Streamlit "glass": Assistente · Simulador de preço · Modelo e EDA
```

## Sumário

1. [Como rodar](#como-rodar)
2. [Estrutura do repositório](#estrutura-do-repositório)
3. [Dados e EDA](#1-dados-e-eda)
4. [As 5 características e o melhor modelo](#2-as-5-características-e-o-melhor-modelo)
5. [Explicando um preço com SHAP](#3-explicando-um-preço-com-shap)
6. [O agente de IA](#4-o-agente-de-ia)
7. [O app](#5-o-app)
8. [Testes](#6-testes)
9. [Limitações e próximos passos](#7-limitações-e-próximos-passos)

---

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt   # app + notebook, testes e lint
```

O `requirements.txt` tem só o que o app usa (é o que o deploy instala); o
`requirements-dev.txt` acrescenta notebook, testes e lint.

Crie um arquivo `.env` na raiz (veja o `.env.example`) com uma chave gratuita do Groq. Ele
fica fora do git:

```
GROQ_API_KEY=...        # https://console.groq.com/keys
```

| Passo | Comando |
| --- | --- |
| Limpar os dados (bronze → silver) | rodar `EDA/EDA_casas.ipynb` |
| Treinar, selecionar e comparar (silver → gold, ~5 min na CPU) | `python src/treinar.py` |
| Rodar os testes (sem LLM, sem tokens, ~10 s) | `pytest` |
| Lint | `ruff check .` |
| Abrir o app | `streamlit run src/app.py` |

As três camadas de dados estão versionadas, então o app funciona logo depois do
`pip install`, sem rodar o notebook nem o treino. Só a página **Assistente** precisa da chave
do Groq; o **Simulador de preço** e **Modelo e EDA** rodam só com o modelo de ML.

### Deploy gratuito (Streamlit Community Cloud)

O repositório é público, mas a chave **nunca** vai para ele: `.env` e
`.streamlit/secrets.toml` estão no `.gitignore`, e no deploy a chave fica no cofre de
segredos da plataforma. O `src/app.py` lê de `st.secrets` quando não há `.env`.

1. Em [share.streamlit.io](https://share.streamlit.io), entre com o GitHub e clique em
   **Create app → Deploy a public app from GitHub**.
2. Repositório `MarcoBispo97/portifolio_agent_ai_houses_prices`, branch `main`, arquivo
   principal `src/app.py`.
3. Em **Advanced settings**: Python **3.12** e, em **Secrets**, cole
   (modelo em `.streamlit/secrets.toml.example`):
   ```toml
   GROQ_API_KEY = "sua-chave-do-groq"
   ```
4. **Deploy**. Cada `git push` no `main` atualiza o app.

Use uma chave só para o app publicado: os visitantes consomem a cota gratuita do Groq, e o
app avisa "tente de novo em X s" quando o limite por minuto estoura. O deploy foi simulado
antes numa cópia limpa (venv novo só com o `requirements.txt`, sem `.env`, chave pelo
`secrets.toml`): chat, simulador e página do modelo abriram sem erro.

## Estrutura do repositório

```
├── data/
│   ├── 0_bronze/casas.csv            train.csv do Kaggle, sem alteração
│   ├── 1_silver/casas.csv            dados limpos (1.458 vendas)
│   └── 2_gold/                       modelo.joblib + relatórios (seleção, comparação, SHAP, teste)
├── docs/                             vídeo de demonstração e capa
├── EDA/
│   ├── EDA_casas.ipynb               análise exploratória + bronze → silver
│   ├── util_etl/                     LimparCasas (limpeza encadeável e registrada)
│   └── README.md                     cada decisão de limpeza, com contagem de linhas
├── src/
│   ├── app.py                        roteador do Streamlit (estilo glass, .env)
│   ├── paginas/                      assistente.py · simulador.py · modelo.py
│   ├── agente.py                     loop de tool calling (Groq)
│   ├── prompt.md                     prompt do sistema do agente
│   ├── config.yaml / config.py       LLM, treino e explicação (validados)
│   ├── treinar.py                    silver → gold: seleção das 5, comparação, teste
│   ├── ml/
│   │   ├── features.py               engenharia de features (treino e previsão)
│   │   ├── modelos.py                8 candidatos + Blend
│   │   ├── explicar.py               SHAP por feature original (árvore, linear, blend)
│   │   └── preditor.py               preço + faixa + SHAP em dólares de uma casa
│   ├── tools/                        uma pasta por tool: tool.py + test_tool.py
│   │   ├── prever_preco/             modelo de ML + SHAP (schema gerado da gold)
│   │   ├── comparar_cenarios/        "e se...?": diferença e variações calculadas no código
│   │   ├── consultar_dados/          SQL somente leitura sobre as vendas reais (DuckDB)
│   │   └── explicar_modelo/          seleção, comparação, métricas, importância global
│   ├── graficos.py                   gráficos Plotly (cascata SHAP, comparação...)
│   ├── componentes.py                cartão de preço, explicação SHAP
│   └── assets/estilo.css             visual glass, paleta do Kaggle
└── tests/                            loop do agente (Groq falso), preditor, features, limpeza, páginas
```

---

## 1. Dados e EDA

[House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques):
1.460 vendas em Ames, Iowa (2006-2010), 79 características, preço em US$. Análise completa em
[`EDA/EDA_casas.ipynb`](EDA/EDA_casas.ipynb) e cada decisão de limpeza em
[`EDA/README.md`](EDA/README.md). O que orientou o modelo:

| Achado | Consequência |
| --- | --- |
| `SalePrice` é assimétrico à direita (assimetria 1,88 → 0,12 com `log1p`) | o modelo aprende `log1p(preço)`, que também é a métrica do Kaggle (RMSLE) |
| Em 15 colunas, NA quer dizer "sem piscina / sem garagem / sem porão" | NA vira a categoria `"None"` (ou `0` nas áreas), não é imputado como desconhecido |
| 2 casas enormes (> 4.000 pés²) vendidas parcialmente a preço de fazenda | removidas, como recomenda o autor da base; nada mais sai |
| `OverallQual` (r = 0,82 com o log do preço) e área útil dominam | qualidade e área são as primeiras a entrar na seleção |
| Multicolinearidade forte entre as principais características | seleção **forward**, que não deixa entrar duas que repetem a mesma informação |

## 2. As 5 características e o melhor modelo

O `src/treinar.py` separa **20% das casas (292) antes de qualquer decisão**. Tudo abaixo usa só
os outros 80% (1.166), com os mesmos 5 folds de validação cruzada. A métrica é o RMSE do log
do preço (RMSLE do Kaggle).

### Passo 1: ranking pelo SHAP

Primeiro, 8 modelos + blends são comparados com **todas as 85 features**. O vencedor,
Blend(XGBoost + Lasso) com RMSLE de 0,1086 na CV, é usado para ranquear as características
da casa pelo |SHAP| médio. Features criadas (ex.: área total) dividem a importância entre as
colunas de que dependem. Dados da venda (tipo, condição, data) ficam de fora, porque não são
características da casa.

Candidatas, da mais para a menos importante: área útil, qualidade geral, área do porão,
estado de conservação, ano de construção, área do terreno, área acabada do porão e bairro.

### Passo 2: seleção forward das 5

A cada passo entra a candidata que **mais reduz o erro junto com as já escolhidas**:

| Passo | Característica adicionada | RMSLE na CV |
| --- | --- | --- |
| 1 | Qualidade geral (1-10) | 0,2307 |
| 2 | Área útil acima do solo (pés²) | 0,1927 |
| 3 | Bairro | 0,1648 |
| 4 | Área acabada do porão (pés²) | 0,1534 |
| 5 | Estado de conservação (1-10) | 0,1456 |

O bairro era só a 8ª no ranking SHAP, mas entrou em 3º: ele traz uma informação (localização)
que nenhuma outra candidata tinha. A área do porão era a 3ª no ranking e ficou de fora, porque
repete o que a área útil e a área acabada do porão já dizem. É por isso que vale a seleção
forward em vez de simplesmente pegar o top 5 do SHAP. Com qualidade + área útil, o modelo
também ganha a feature criada qualidade × área útil.

### Passo 3: o melhor modelo para as 5 características

Com as 5 escolhidas, os 8 modelos + blends são comparados de novo:

| Modelo | Tipo | RMSLE na CV | ± desvio |
| --- | --- | --- | --- |
| **Blend (Ridge + XGBoost)** | **blend** | **0,1449** | 0,0050 |
| Ridge (alpha 1) | linear | 0,1483 | 0,0067 |
| ElasticNet | linear | 0,1484 | 0,0066 |
| Lasso | linear | 0,1484 | 0,0064 |
| XGBoost | árvore | 0,1518 | 0,0037 |
| GradientBoosting | árvore | 0,1531 | 0,0042 |
| CatBoost | árvore | 0,1551 | 0,0071 |
| LightGBM | árvore | 0,1553 | 0,0032 |
| RandomForest | árvore | 0,1591 | 0,0031 |

**Por que o blend linear + árvore vence:** o Ridge extrapola o tamanho de forma linear (uma
árvore não prevê acima do maior preço que viu), e o XGBoost captura limiares e interações
(qualidade × área, bairro). Os erros dos dois são pouco correlacionados, e a média cancela
parte dos dois. Blends só de lineares não ganham nada (0,1483), porque os lineares erram igual.

### Erro final nas 292 casas de teste (nunca vistas em nenhuma escolha)

| Métrica | 5 características | Referência: todas as 85 features |
| --- | --- | --- |
| RMSLE (métrica do Kaggle) | **0,1376** | 0,1081 |
| RMSE | US$ 23.988 | US$ 17.662 |
| MAE | US$ 17.309 | US$ 12.618 |
| MAPE | 10,3% | 7,7% |
| R² | **0,896** | 0,944 |

**A troca:** com 5 características o modelo explica ~90% da variação dos preços e erra em
média ~10%. Usar as 85 features baixaria o erro para ~7,7%, mas o agente teria que pedir dezenas
de informações ao usuário. Para um agente de exemplo, 5 perguntas simples valem mais do que
2,6 pontos de MAPE. Depois do teste, o modelo é retreinado com as 1.458 casas e salvo em
`data/2_gold/modelo.joblib`. A "faixa provável" mostrada ao usuário vem dos quantis de 10% e
90% dos erros no teste.

## 3. Explicando um preço com SHAP

Para uma casa, o SHAP divide a previsão em **base + uma contribuição por feature**
(`src/ml/explicar.py`):

- `TreeExplainer` para o XGBoost (exato para árvores), `LinearExplainer` para o Ridge
  (coeficiente × distância da casa média) e soma ponderada para o blend: os valores SHAP de uma
  média ponderada são a média ponderada dos SHAP dos membros;
- as colunas do one-hot (ex.: 25 colunas de bairro) são somadas de volta numa só, então o
  usuário lê "Bairro", e não `Neighborhood_NridgHt`.

**Do log para dólares** (`src/ml/preditor.py`). O modelo trabalha no log do preço, então cada
valor SHAP é um efeito em log. Cada contribuição aparece de dois jeitos exatos:

- `efeito_pct = exp(shap) − 1`: a característica multiplica o preço por `1 + efeito_pct`;
- `efeito_usd = shap × inclinação`, em que a inclinação é a secante de `exp` entre a base e a
  previsão. Os efeitos em dólares somam `preço − base`, então a cascata fecha no preço previsto.
  O XGBoost calcula em float32, então o fechamento é de ~1e-5 do log do preço: centavos, no
  máximo cerca de um dólar.

**Campos que o usuário não informa.** Se o usuário disser só a qualidade e a área, os outros
campos recebem o valor típico das **25 vendas reais mais parecidas** (distância em
desvios-padrão sobre o que foi informado), e não a mediana geral, que descreveria casas
incoerentes. A resposta lista tudo o que foi assumido.

## 4. O agente de IA

Mesma arquitetura de um agente de tool calling de produção (`src/agente.py`): o LLM escolhe
uma ferramenta, a ferramenta roda em Python, o resultado volta para o LLM, até ele responder.

| Tool | O que faz | Por quê |
| --- | --- | --- |
| `prever_preco` | modelo de ML + SHAP: preço, faixa provável, base, contribuições em US$ e % | o preço sempre vem do modelo, nunca do LLM |
| `comparar_cenarios` | "e se...?": os dois preços, a diferença e a variação de cada contribuição SHAP, já calculadas | a conta também vem do código, nunca do LLM |
| `consultar_dados` | um `SELECT` somente leitura (DuckDB) sobre as 1.458 vendas reais | comparáveis e fatos ("mediana de preço em Old Town?") |
| `explicar_modelo` | seleção forward, vencedor da comparação, erro no teste, SHAP global | "por que só essas 5 características?" |

Decisões de projeto:

- **O schema da tool é gerado da camada gold** (`data/2_gold/esquema_entradas.json`): 5
  parâmetros opcionais com tipo, faixa, valor típico e o significado de cada código
  (`NridgHt = Northridge Heights`). Retreinar com outras características atualiza a tool sozinho.
- **Erros voltam para o LLM como texto** (campo desconhecido, categoria inválida com a lista das
  válidas, SQL errado), para ele corrigir a chamada em vez de quebrar o app. Se o Groq recusar
  os argumentos (`tool_use_failed`), a chamada é repetida uma vez com o motivo.
- **Somente leitura por construção:** só `SELECT`, um comando por vez, DuckDB sem acesso a
  arquivos e tabela como view sobre um DataFrame.
- **Prompt enxuto:** a tabela do SQL expõe só as 5 características, o preço e as datas (9
  colunas). Com as 81, cada chamada gastava ~4.800 tokens e estourava o limite gratuito do Groq
  (8.000 tokens por minuto).
- **Limitado:** no máximo 5 chamadas de ferramenta por pergunta; quando acabam, o modelo é
  obrigado a responder com o que tem (`tool_choice="none"`).
- **Comparações calculadas no código:** ao comparar dois cenários de cabeça, o LLM confundia
  o efeito de uma característica (em relação à casa típica) com a diferença entre os
  cenários, e dizia que contribuições diferentes "ficaram iguais". A `comparar_cenarios`
  devolve a diferença e as variações prontas (somam exatamente a diferença) e mantém fixo
  tudo o que não mudou, inclusive os valores assumidos; o LLM só narra.
- **O prompt** ([`src/prompt.md`](src/prompt.md)) fixa como explicar um preço: preço e faixa
  primeiro, depois a casa típica (base), depois as contribuições na ordem da ferramenta, e o
  aviso de que o SHAP explica o modelo, não causalidade.

Exemplo (execução real, `openai/gpt-oss-120b` no Groq):

> **Quanto vale uma casa de qualidade 8, com 2.000 pés² de área útil, em Northridge Heights?**
>
> *Ferramenta:* `prever_preco(GrLivArea=2000, Neighborhood=NridgHt, OverallQual=8)`
>
> Estimo **US$ 306.391** (provavelmente entre **US$ 264.655** e **US$ 361.523**).
>
> Uma casa típica em Ames vale **US$ 164.170**; a partir daí:
>
> - Qualidade geral 8/10: **+US$ 53.119** (+26,2%)
> - Área útil acima do solo 2.000 pés²: **+US$ 43.202** (+20,9%)
> - Bairro NridgHt (Northridge Heights): **+US$ 38.100** (+18,2%)
> - Área acabada do porão 866 pés² (valor assumido): **+US$ 13.628** (+6,2%)
> - Estado de conservação 5 (valor assumido): **−US$ 3.885** (−1,7%)
> - Interação qualidade × área útil (16.000): **−US$ 1.944** (−0,8%)
>
> O preço base mais essas contribuições somam o valor previsto. Os dois maiores impulsionadores
> foram a alta qualidade geral (8) e a grande área útil (2.000 pés²). Os valores de **área
> acabada do porão** e **estado de conservação** foram assumidos a partir das 25 casas mais
> parecidas; se você souber esses números, informe-os para uma estimativa mais precisa.

> **E se a qualidade fosse 5?**
>
> *Ferramenta:* `comparar_cenarios(antes={OverallQual=8, GrLivArea=2000, Neighborhood=NridgHt}, mudancas={OverallQual=5})`
>
> Com qualidade 5, o preço cai **US$ 97.758** (−31,9%): de US$ 306.391 para US$ 208.633.
>
> - Qualidade geral: de +US$ 53.119 para −US$ 24.235 (**−US$ 77.354**)
> - Bairro (Northridge Heights): de +US$ 38.100 para +US$ 30.120 (**−US$ 7.980**)
> - Área útil acima do solo (2.000 pés²): de +US$ 43.202 para +US$ 35.811 (**−US$ 7.391**)
> - Qualidade × área útil: de −US$ 1.944 para −US$ 5.803 (**−US$ 3.858**)
> - Área acabada do porão (866 pés², assumida): de +US$ 13.628 para +US$ 12.349 (**−US$ 1.278**)
> - Estado de conservação (5, assumido): de −US$ 3.885 para −US$ 3.782 (**+US$ 104**)
>
> Essas variações somam a diferença de preço. A maior queda vem da qualidade geral; e como o
> modelo tem interações, a área útil e o bairro também passam a pesar menos.

## 5. O app

`streamlit run src/app.py`: tema escuro "glass" (vidro fosco) com a paleta do Kaggle
(`src/assets/estilo.css`, `.streamlit/config.toml`).

| Página | O que mostra | Precisa da chave do Groq |
| --- | --- | --- |
| **Assistente** | chat; quando o agente precifica uma casa, a **cascata SHAP aparece na própria mensagem**, logo abaixo da explicação; ao comparar cenários, as cascatas de antes e depois ficam lado a lado. O painel "Ferramentas usadas" traz a tabela de contribuições, as variações, as entradas (informadas x assumidas) e o SQL | sim |
| **Simulador de preço** | as 5 características (com a conversão para m²); o cartão de preço e a cascata SHAP mudam a cada alteração | não |
| **Modelo e EDA** | indicadores, distribuição de preços, preço por bairro, ranking SHAP das candidatas, curva da seleção forward, comparação de modelos, previsto x real no teste | não |

Uma regra de cor em todos os gráficos: no SHAP, **azul aumenta o preço e vermelho diminui**;
gráficos de uma série usam o azul do Kaggle, e quando há destaque (modelo vencedor,
características escolhidas) só ele fica azul. Todo gráfico tem tooltip e uma tabela ao lado.

## 6. Testes

`pytest` roda **60 testes em ~10 segundos**, sem rede e sem tokens:

- **Loop do agente** com um Groq falso que segue um roteiro: o resultado da tool volta para o
  LLM, campos inválidos são corrigidos, `DROP TABLE` é bloqueado e os dados ficam intactos, o
  limite de passos força a resposta final, `tool_use_failed` é repetido uma vez.
- **Preditor** com o modelo treinado de verdade: exatamente 5 características da casa, os
  dólares do SHAP somam o preço, as porcentagens multiplicam até ele, mais qualidade e área
  aumentam o preço, campos faltantes vêm de casas parecidas, categorias inválidas listam as
  opções.
- **Tools** (cada teste fica na pasta da sua tool): schema gerado da gold, SQL somente leitura,
  relatório do modelo, comparação de cenários (variações somam a diferença, campos que não
  mudam ficam fixos, inclusive os assumidos).
- **Features e limpeza**: features criadas, ordem das notas, `"None"` mantido como categoria,
  remoção dos outliers, bronze nunca alterada.
- **Páginas do Streamlit**, sem navegador (`AppTest`): o simulador mostra 5 campos e recalcula
  ao mudar, a página do modelo abre todas as abas, o chat mostra uma cascata SHAP por cenário
  na própria mensagem, o assistente pede a chave quando ela falta.

## 7. Limitações e próximos passos

- **Só Ames, Iowa, 2006-2010.** O modelo não sabe nada de outras cidades (nem do Brasil) ou do
  mercado de hoje; o agente avisa. Os preços são em dólares da época.
- **5 características custam precisão:** MAPE de 10,3% contra 7,7% com todas as features. É
  uma escolha consciente para um agente de exemplo; `n_entradas` no `config.yaml` muda isso.
- **SHAP não é causalidade.** "Qualidade geral +US$ 53 mil" é o que o modelo aprendeu dos
  dados, não o retorno garantido de uma reforma. O prompt faz o agente dizer isso quando
  perguntam sobre investimento.
- **Campos assumidos aumentam a incerteza**, e a faixa provável ainda não se alarga por isso.
  Próximo passo: alargar a faixa conforme o número de campos assumidos (ou regressão quantílica
  / predição conformal).
- **Base pequena:** 1.458 vendas; o desvio da CV (~0,005) é próximo das diferenças entre os
  lineares, então a ordem entre eles não é significativa. A vantagem do blend (0,1449 contra
  0,1483) é maior que esse desvio.
- Com mais tempo: Optuna para as árvores, um conjunto de perguntas de avaliação do agente
  (LLM como juiz) e uma API (FastAPI) para o modelo, chamada pelo agente e pelo app.
