# Valora: avaliação de imóveis com IA explicável

[![Abrir no Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://valora-ia.streamlit.app/)

**App no ar:** https://valora-ia.streamlit.app/ (se estiver hibernando, clique em "Wake up" e aguarde ~30 s)

Projeto de portfólio de ponta a ponta que junta **IA clássica** e **agente de IA**:

- um modelo de regressão treinado com a base
  [**House Prices** do Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
  (vendas reais de Ames, Iowa) prevê o preço a partir de **7 características que qualquer
  comprador sabe responder**: área útil, quartos, banheiros, vagas na garagem, estado de
  conservação, andares e **padrão do bairro**;
- o padrão do bairro (Popular, Médio, Alto padrão, Luxo) é criado com **PCA + K-Means** sobre
  o perfil dos 25 bairros, em vez de pedir ao usuário nomes que ele não conhece;
- um agente com LLM (Groq, tool calling) obtém o preço **por uma ferramenta**, nunca chutando;
- a mesma ferramenta devolve os **valores SHAP** da previsão, e o agente explica no chat o que
  aumenta e o que diminui o preço, em dólares e em %.

## Demonstração

[![Valora rodando: o agente compara dois cenários e mostra as cascatas SHAP de antes e depois na própria conversa](docs/capa_demo.jpg)](docs/valora_demo.mp4)

**[▶ Assistir ao vídeo (2 min, MP4)](docs/valora_demo.mp4)**: gravação real do app, com o LLM
respondendo de verdade: o agente precifica uma casa, a cascata SHAP aparece na conversa e o
"e se...?" compara dois cenários com a diferença calculada pelo código. *O vídeo foi gravado
na versão anterior, com outras características; o fluxo do app é o mesmo.*

```
data/0_bronze ─EDA_casas.ipynb─> data/1_silver ─EDA_bairros.ipynb─> data/1_silver ─src/treinar.py─> data/2_gold
 (CSV Kaggle)   (análise,          (CSV limpo +     (perfil dos bairros  (+ padrão do    (CatBoost do    (modelo + SHAP
                 limpeza)           banheiros,        → PCA → K-Means)    bairro)         config.yaml,    + relatórios)
                                    andares)                                   │          ablação)             │
                                                                               ▼                               ▼
                                                              consultar_dados (SQL, DuckDB)    prever_preco (ML + SHAP)
                                                                               └──────────────┬────────────────┘
                                                                                              ▼          explicar_modelo
                                                                   Agente (Groq, gpt-oss-120b, tool calling) ◄──┘
                                                                                              ▼
                                               App Streamlit "glass": Assistente · Simulador de preço · Modelo e EDA
                                                                         (com PCA + K-Means interativo)
```

## Sumário

1. [Como rodar](#como-rodar)
2. [Estrutura do repositório](#estrutura-do-repositório)
3. [Dados e EDA](#1-dados-e-eda)
4. [O padrão do bairro: PCA + K-Means](#2-o-padrão-do-bairro-pca--k-means)
5. [As 7 características e o modelo](#3-as-7-características-e-o-modelo)
6. [Explicando um preço com SHAP](#4-explicando-um-preço-com-shap)
7. [O agente de IA](#5-o-agente-de-ia)
8. [O app](#6-o-app)
9. [Testes](#7-testes)
10. [Limitações e próximos passos](#8-limitações-e-próximos-passos)

---

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt   # app + notebooks, testes e lint
```

O `requirements.txt` tem só o que o app usa (é o que o deploy instala); o
`requirements-dev.txt` acrescenta notebooks, testes e lint.

Crie um arquivo `.env` na raiz (veja o `.env.example`) com uma chave gratuita do Groq. Ele
fica fora do git:

```
GROQ_API_KEY=...        # https://console.groq.com/keys
```

| Passo | Comando |
| --- | --- |
| Limpar os dados (bronze → silver) | rodar `EDA/EDA_casas.ipynb` |
| Criar o padrão do bairro (PCA + K-Means, grava na silver) | rodar `EDA/EDA_bairros.ipynb` |
| Treinar e comparar (silver → gold, ~3 min na CPU) | `python src/treinar.py` |
| Rodar os testes (sem LLM, sem tokens) | `pytest` |
| Lint | `ruff check .` |
| Abrir o app | `streamlit run src/app.py` |

As três camadas de dados estão versionadas, então o app funciona logo depois do
`pip install`, sem rodar os notebooks nem o treino. Só a página **Assistente** precisa da
chave do Groq; o **Simulador de preço** e **Modelo e EDA** rodam só com o modelo de ML.

### Deploy gratuito (Streamlit Community Cloud)

O repositório é público, mas a chave **nunca** vai para ele: `.env` e
`.streamlit/secrets.toml` estão no `.gitignore`, e no deploy a chave fica no cofre de
segredos da plataforma. O `src/app.py` lê de `st.secrets` quando não há `.env`, e relê a cada
execução: trocar a chave nos Secrets vale sem reiniciar o app.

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
app avisa "tente de novo em X s" quando o limite por minuto estoura.

## Estrutura do repositório

```
├── data/
│   ├── 0_bronze/casas.csv            train.csv do Kaggle, sem alteração
│   ├── 1_silver/casas.csv            dados limpos (1.458 vendas) + banheiros, andares e padrão do bairro
│   ├── 1_silver/classes_bairro.csv   perfil, PC1 e padrão de cada um dos 25 bairros
│   └── 2_gold/                       modelo.joblib + relatórios (métricas, ablação, SHAP, teste)
├── docs/                             vídeo de demonstração e capa
├── EDA/
│   ├── EDA_casas.ipynb               análise exploratória + bronze → silver
│   ├── EDA_bairros.ipynb             padrão do bairro: perfil, PCA, cotovelo, silhueta, K-Means
│   ├── util_etl/                     LimparCasas (limpeza encadeável e registrada)
│   └── README.md                     cada decisão de limpeza, com contagem de linhas
├── src/
│   ├── app.py                        roteador do Streamlit (estilo glass, .env / Secrets, PT | EN)
│   ├── i18n.py / textos/             idioma da tela: pt.yaml e en.yaml, números e dólares
│   ├── paginas/                      assistente.py · simulador.py · modelo.py
│   ├── agente.py                     loop de tool calling (Groq)
│   ├── prompt.md                     prompt do sistema do agente
│   ├── config.yaml / config.py       LLM, as 7 entradas, o modelo, treino e explicação (validados)
│   ├── treinar.py                    silver → gold: CV do modelo, ablação, teste
│   ├── ml/
│   │   ├── features.py               engenharia de features (treino e previsão)
│   │   ├── bairros.py                perfil dos bairros + PCA + K-Means (notebook e app)
│   │   ├── modelos.py                o CatBoost com os parâmetros do config.yaml
│   │   ├── explicar.py               SHAP por feature original (TreeExplainer)
│   │   └── preditor.py               preço + faixa + SHAP em dólares de uma casa
│   ├── tools/                        uma pasta por tool: tool.py + test_tool.py
│   │   ├── prever_preco/             modelo de ML + SHAP (schema gerado da gold)
│   │   ├── comparar_cenarios/        "e se...?": diferença e variações calculadas no código
│   │   ├── consultar_dados/          SQL somente leitura sobre as vendas reais (DuckDB)
│   │   └── explicar_modelo/          modelo do config, ablação, padrão do bairro, métricas, SHAP global
│   ├── graficos.py                   gráficos Plotly (cascata SHAP, PCA, clusters, ablação...)
│   ├── componentes.py                cartão de preço, explicação SHAP
│   └── assets/estilo.css             visual glass, paleta do Kaggle
└── tests/                            agente (Groq falso), preditor, bairros, features, limpeza, páginas
```

---

## 1. Dados e EDA

[House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
(Kaggle, download gratuito do `train.csv`; o projeto baixa a mesma tabela do espelho no
OpenML, id 42165, que não exige login): 1.460 vendas em Ames, Iowa (2006-2010), 79
características, preço em US$. Análise completa em [`EDA/EDA_casas.ipynb`](EDA/EDA_casas.ipynb)
e cada decisão de limpeza em [`EDA/README.md`](EDA/README.md). O que orientou o modelo:

| Achado | Consequência |
| --- | --- |
| `SalePrice` é assimétrico à direita (assimetria 1,88 → 0,12 com `log1p`) | o modelo aprende `log1p(preço)`, que também é a métrica do Kaggle (RMSLE) |
| Em 15 colunas, NA quer dizer "sem piscina / sem garagem / sem porão" | NA vira a categoria `"None"` (ou `0` nas áreas), não é imputado como desconhecido |
| 2 casas enormes (> 4.000 pés², ~372 m²) vendidas parcialmente a preço de fazenda | removidas, como recomenda o autor da base; nada mais sai |
| A base mede tudo em pés e pés² | a limpeza converte para **m²** (inteiros, como nos anúncios) e metros: o app, o SQL, o SHAP e o agente falam em m² |
| A base traz banheiros e lavabos separados por andar, e não o número de andares | a limpeza cria **Banheiros** (lavabo = 0,5) e **Andares** (2 se há 2º andar) |
| Área útil (r = 0,73), vagas (0,68) e banheiros (0,68) sobem o preço quase em linha reta | entram como estão; quartos (r = 0,21) pesam pouco sozinhos, porque repetem a área |
| Estado de conservação tem r ≈ 0, mas não é inútil: casas novas recebem a nota 5 ("média") e casas antigas bem cuidadas 6-9; abaixo de 5 o preço despenca | relação não linear: as árvores do modelo aprendem, uma correlação não mostra |
| O bairro pesa muito no preço, mas são 25 nomes que o usuário não conhece | vira o **padrão do bairro**, com PCA + K-Means (seção 2) |

## 2. O padrão do bairro: PCA + K-Means

Notebook: [`EDA/EDA_bairros.ipynb`](EDA/EDA_bairros.ipynb). Código: [`src/ml/bairros.py`](src/ml/bairros.py)
(o mesmo da aba interativa do app).

1. **Perfil.** Cada bairro vira 11 variáveis, calculadas **só com as casas de treino** (a
   mesma divisão do treino, para o preço das casas de teste não vazar para a feature): preço
   mediano, preço por m², qualidade, ano de construção, área útil, terreno, vagas,
   banheiros, conservação, nota da cozinha e do acabamento externo.
2. **PCA.** As variáveis se repetem (bairro caro também tem casas melhores e mais novas), então
   o perfil padronizado passa por um PCA. A **PC1 explica 70% da variância** e tem correlação
   de **0,956** com o preço mediano: é um índice de padrão do bairro.
3. **K-Means** com 4 grupos sobre [PC1, preço mediano], os dois padronizados. O cotovelo fica
   entre 3 e 4 grupos; a silhueta é maior com 3 (0,61) e ainda razoável com 4 (0,49). A
   escolha de 4 separa o "Médio" do "Alto padrão", que com 3 grupos ficariam juntos (de
   US$ 156 mil a US$ 224 mil de mediana), e é a escala que as pessoas usam sem pensar.

| Padrão | Bairros | Preço mediano (treino) |
| --- | --- | --- |
| Popular | Bluestem, Briardale, Brookside, Edwards, Iowa DOT and Rail Road, Meadow Village, Old Town, Sawyer, South & West of Iowa State University | US$ 120.500 |
| Médio | Crawford, Mitchell, North Ames, Northpark Villa, Northwest Ames | US$ 156.000 |
| Alto padrão | Bloomington Heights, Clear Creek, College Creek, Gilbert, Sawyer West, Somerset, Timberland, Veenker | US$ 200.875 |
| Luxo | Northridge, Northridge Heights, Stone Brook | US$ 290.000 |

**O PCA ajudou?** Comparação nas casas de treino (XGBoost com as outras 6 características +
o bairro, 5 folds):

| Agrupamento | Opções para o usuário | R² da classe | RMSLE do modelo (CV) |
| --- | --- | --- | --- |
| sem bairro | 0 | 0,000 | 0,1689 |
| K-Means em preço e preço/m² (sem PCA) | 4 | 0,461 | 0,1485 |
| **K-Means em PC1 + preço (escolhido)** | **4** | **0,513** | **0,1480** |
| nome do bairro | 25 | 0,573 | 0,1439 |

Com o PCA, as 4 classes explicam mais do preço do que agrupando só pelas variáveis de preço,
e ficam perto dos 25 nomes, com uma pergunta que qualquer pessoa responde. Nas casas de teste
(fora do agrupamento), o preço mediano também sobe classe a classe: US$ 120.000, US$ 154.650,
US$ 193.879 e US$ 312.500.

## 3. As 7 características e o modelo

As entradas são fixas no `config.yaml` (`treino.entradas`): o que um comprador olha primeiro
e sabe responder. O `src/treinar.py` separa **20% das casas (292) antes de qualquer decisão**.
Tudo abaixo usa só os outros 80% (1.166), com os mesmos 5 folds de validação cruzada. A
métrica é o RMSE do log do preço (RMSLE do Kaggle).

### Passo 1: o modelo, definido no `config.yaml`

Um modelo só: um **CatBoost** com três parâmetros simples em
`treino.modelo`. Para trocar um valor, edite o config e rode `python src/treinar.py`.

```yaml
modelo:
  nome: CatBoost
  parametros:
    iterations: 1000       # número de árvores
    learning_rate: 0.05    # quanto cada árvore corrige das anteriores
    depth: 5               # profundidade de cada árvore
```

RMSLE na validação cruzada: **0,1493** (± 0,0117 entre os folds).

**Por que árvores:** o estado de conservação e o padrão do bairro têm efeitos não lineares e
interagem com a área (o mesmo m² vale mais num bairro de luxo). Um modelo linear não captura
isso; as árvores aprendem sozinhas.

### Passo 2: ablação, o que cada característica acrescenta

O erro de CV do modelo **sem** cada característica (as outras ficam):

| Sem... | RMSLE na CV | Aumento do erro |
| --- | --- | --- |
| Área útil | 0,1934 | +0,0441 |
| Padrão do bairro | 0,1666 | +0,0173 |
| Estado de conservação | 0,1612 | +0,0119 |
| Banheiros | 0,1597 | +0,0104 |
| Andares | 0,1572 | +0,0079 |
| Quartos | 0,1560 | +0,0067 |
| Vagas na garagem | 0,1551 | +0,0058 |

Todas ajudam. O padrão do bairro é a segunda que mais faz falta, depois da área. Os quartos
acrescentam pouco, porque boa parte da informação já está na área útil.

### Erro final nas 292 casas de teste (nunca vistas em nenhuma escolha)

| Métrica | 7 características | Referência: todas as 87 features |
| --- | --- | --- |
| RMSLE (métrica do Kaggle) | **0,1582** | 0,1116 |
| RMSE | US$ 28.319 | US$ 18.101 |
| MAE | US$ 19.519 | US$ 13.175 |
| MAPE | 11,5% | 8,0% |
| R² | **0,855** | 0,941 |

**A troca:** com 7 perguntas simples o modelo explica ~85% da variação dos preços e erra em
média ~12%. Com as 87 features (referência: o mesmo CatBoost) o erro cai para ~8%, mas
o agente teria que pedir dezenas de informações técnicas, como a qualidade do acabamento ou a
área acabada do porão. Depois do teste, o modelo é retreinado com as 1.458 casas e salvo em
`data/2_gold/modelo.joblib`. A "faixa provável" mostrada ao usuário vem dos quantis de 10% e
90% dos erros no teste.

## 4. Explicando um preço com SHAP

Para uma casa, o SHAP divide a previsão em **base + uma contribuição por feature**
(`src/ml/explicar.py`):

- `TreeExplainer` do CatBoost, exato e rápido;
- cada coluna do modelo é uma característica original (as categorias viram códigos
  inteiros, sem one-hot), então o usuário lê o nome da característica, e não uma coluna técnica.

**Do log para dólares** (`src/ml/preditor.py`). O modelo trabalha no log do preço, então cada
valor SHAP é um efeito em log. Cada contribuição aparece de dois jeitos exatos:

- `efeito_pct = exp(shap) − 1`: a característica multiplica o preço por `1 + efeito_pct`;
- `efeito_usd = shap × inclinação`, em que a inclinação é a secante de `exp` entre a base e a
  previsão. Os efeitos em dólares somam `preço − base`, então a cascata fecha no preço previsto.
  O fechamento é de ~1e-5 do log do preço: centavos, no máximo cerca de um dólar.

**Campos que o usuário não informa.** Se o usuário disser só a área e o padrão do bairro, os
outros campos recebem o valor típico das **25 vendas reais mais parecidas** (distância em
desvios-padrão sobre o que foi informado), e não a mediana geral, que descreveria casas
incoerentes. A resposta lista tudo o que foi assumido.

## 5. O agente de IA

Mesma arquitetura de um agente de tool calling de produção (`src/agente.py`): o LLM escolhe
uma ferramenta, a ferramenta roda em Python, o resultado volta para o LLM, até ele responder.

| Tool | O que faz | Por quê |
| --- | --- | --- |
| `prever_preco` | modelo de ML + SHAP: preço, faixa provável, base, contribuições em US$ e % | o preço sempre vem do modelo, nunca do LLM |
| `comparar_cenarios` | "e se...?": os dois preços, a diferença e a variação de cada contribuição SHAP, já calculadas | a conta também vem do código, nunca do LLM |
| `consultar_dados` | um `SELECT` somente leitura (DuckDB) sobre as 1.458 vendas reais | comparáveis e fatos ("preço mediano em cada padrão de bairro?") |
| `explicar_modelo` | por **assunto** (`bairros`, `caracteristicas`, `modelos`, `precisao`): o modelo e os parâmetros (só o `config.yaml`), ablação, como o padrão do bairro foi criado, erro no teste, SHAP global; o assunto escolhe o gráfico do chat | "como você classificou os bairros?" |

Decisões de projeto:

- **O schema da tool é gerado da camada gold** (`data/2_gold/esquema_entradas.json`): 7
  parâmetros opcionais com tipo, faixa e valor típico. O padrão do bairro lista os bairros de
  cada opção, então o usuário pode dizer "Northridge Heights" e o agente usa "Luxo".
  Retreinar com outras características atualiza a tool sozinho.
- **O prompt traduz a linguagem do comprador:** "2 banheiros e 1
  lavabo" → 2,5, "sobrado" → 2 andares, "ótimo estado" → 8-9, "bairro nobre" → Luxo.
- **Erros voltam para o LLM como texto** (campo desconhecido, categoria inválida com a lista das
  válidas, SQL errado), para ele corrigir a chamada em vez de quebrar o app. Se o Groq recusar
  os argumentos (`tool_use_failed`), a chamada é repetida uma vez com o motivo.
- **Somente leitura por construção:** só `SELECT`, um comando por vez, DuckDB sem acesso a
  arquivos e tabela como view sobre um DataFrame.
- **Prompt enxuto:** a tabela do SQL expõe só as 7 características, o bairro, o preço e as
  datas. Com as 84 colunas, cada chamada estouraria o limite gratuito do Groq (8.000 tokens
  por minuto).
- **Limitado:** no máximo 5 chamadas de ferramenta por pergunta; quando acabam, o modelo é
  obrigado a responder com o que tem (`tool_choice="none"`).
- **Números prontos para o LLM narrar:** a posição do padrão do bairro no SHAP global
  ("2ª característica que mais pesa") e as classes em ordem de preço vêm calculadas da
  ferramenta; lendo a lista sozinho, o LLM chegou a dizer "terceira".
- **Comparações calculadas no código:** a `comparar_cenarios` devolve a diferença e as
  variações prontas (somam exatamente a diferença) e mantém fixo tudo o que não mudou,
  inclusive os valores assumidos; o LLM só narra.

Exemplo (execução real, `openai/gpt-oss-120b` no Groq):

> **Um sobrado de 2 andares com 180 m², 4 quartos, 2 banheiros e 1 lavabo, 2 vagas, em ótimo estado, em Northridge Heights. Quanto vale?**
>
> *Ferramenta:* `prever_preco(BedroomAbvGr=4, GarageCars=2, GrLivArea=180, NeighborhoodClass=Luxo, OverallCond=8, Stories=2, TotalBath=2.5)`
>
> Estimo **US$ 271.558** (provavelmente entre US$ 226.040 e US$ 328.539).
>
> Uma casa típica em Ames vale **US$ 163.830**; a partir daí:
>
> - Área útil (180 m²): **+US$ 48.029** (+25,3%)
> - Padrão do bairro (Luxo): **+US$ 47.948** (+25,2%)
> - Estado de conservação (8/10): **+US$ 26.703** (+13,3%)
> - Andares (2): **−US$ 12.917** (−5,9%)
> - Quartos (4): **−US$ 11.044** (−5,0%)
> - Banheiros (2,5): **+US$ 6.119** (+2,9%)
> - Vagas na garagem (2): **+US$ 2.891** (+1,4%)
>
> O preço base mais essas contribuições somam o valor previsto. Os dois maiores impulsionadores
> são a área ampla e o padrão de bairro "Luxo", que elevam bastante o preço.

> **E se o bairro fosse popular?**
>
> *Ferramenta:* `comparar_cenarios(antes={... NeighborhoodClass=Luxo ...}, mudancas={NeighborhoodClass=Popular})`
>
> Num bairro popular, o preço cai **US$ 80.702** (−29,7%): de US$ 271.558 para US$ 190.857.
>
> - Padrão do bairro: de +US$ 47.948 para −US$ 29.314 (**−US$ 77.262**)
> - Área útil (180 m²): de +US$ 48.029 para +US$ 41.426 (**−US$ 6.603**)
> - Quartos (4): de −US$ 11.044 para −US$ 7.676 (**+US$ 3.368**)
> - ...
>
> Essas variações somam a diferença de preço; a maior queda vem da mudança do padrão do bairro,
> que perde o forte impulso positivo de "Luxo" e passa a reduzir o valor.

Repare que 4 quartos *tiram* valor: com a área fixa, mais quartos significam cômodos menores.
É o que o modelo aprendeu dos dados, e o SHAP deixa isso visível.

## 6. O app

`streamlit run src/app.py`: tema escuro "glass" (vidro fosco) com a paleta do Kaggle
(`src/assets/estilo.css`, `.streamlit/config.toml`).

**Português ou inglês.** O seletor **PT | EN** no topo da barra lateral troca a interface
inteira: textos, nomes das características, padrões de bairro (Budget, Mid-range, Upscale,
Luxury), gráficos e números (`US$ 28.319` / `$28,319`). O idioma vai para a URL
(`?lang=en`), então dá para mandar o link já em inglês. Os textos ficam em
`src/textos/pt.yaml` e `src/textos/en.yaml`, lidos por `src/i18n.py`. Só a tela muda: o
modelo continua recebendo os valores internos ("Luxo"), e o agente recebe uma instrução para
responder em inglês. Código, notebooks e este README seguem em português.

| Página | O que mostra | Precisa da chave do Groq |
| --- | --- | --- |
| **Assistente** | chat em que **toda resposta com dados traz gráfico na própria mensagem**: a cascata SHAP de uma casa; as cascatas de antes e depois num "e se...?"; os clusters dos bairros + o SHAP global em "como você classificou os bairros?"; o SHAP global + a ablação, ou o trecho do `config.yaml` + o previsto x real nas perguntas sobre o modelo; barras para resultados de SQL. O painel "Ferramentas usadas" traz as tabelas, as entradas (informadas x assumidas) e o SQL | sim |
| **Simulador de preço** | as 7 características (área em m² e os bairros de cada padrão); o cartão de preço e a cascata SHAP mudam a cada alteração | não |
| **Modelo e EDA** | indicadores, distribuição de preços, preço por bairro, ablação, SHAP global, **PCA + K-Means interativo dos bairros**, os parâmetros do modelo, previsto x real no teste | não |

**PCA + K-Means interativo** (aba "Padrão do bairro"): escolha as variáveis do perfil que
entram no PCA, onde o K-Means agrupa (PC1 + preço, PC1 + PC2 ou só preço) e o número de grupos
k. Na hora, o app recalcula a variância explicada, os pesos da PC1, os clusters, a silhueta e
o R² da classe, comparando com a configuração usada pelo modelo. A aba é um `st.fragment`
(mexer num controle não redesenha o resto da página) e cada agrupamento fica em cache.

Uma regra de cor em todos os gráficos: no SHAP, **azul aumenta o preço e vermelho diminui**;
gráficos de uma série usam o azul do Kaggle; os grupos de bairro são uma escala ordenada de
azuis, do mais claro (mais barato) ao mais forte (mais caro). Todo gráfico tem tooltip.

## 7. Testes

`pytest` roda **101 testes**, sem rede e sem tokens:

- **Loop do agente** com um Groq falso que segue um roteiro: o resultado da tool volta para o
  LLM, campos inválidos são corrigidos, `DROP TABLE` é bloqueado e os dados ficam intactos, o
  limite de passos força a resposta final, `tool_use_failed` é repetido uma vez.
- **Preditor** com o modelo treinado de verdade: as 7 características do comprador, os dólares
  do SHAP somam o preço, as porcentagens multiplicam até ele, mais área e bairro melhor
  aumentam o preço (cada padrão de bairro vale mais que o anterior), campos faltantes vêm de
  casas parecidas, categorias inválidas listam as opções.
- **Padrão do bairro**: perfil com as 11 variáveis, classes na ordem do preço, PC1 crescendo
  com o preço, outros k e espaços do K-Means, R² da classe, bairro desconhecido.
- **Tools** (cada teste fica na pasta da sua tool): schema gerado da gold (com os bairros de
  cada padrão), SQL somente leitura, relatório do modelo, comparação de cenários.
- **Features e limpeza**: banheiros e andares criados, features criadas, ordem das notas,
  `"None"` mantido como categoria, remoção dos outliers, bronze nunca alterada.
- **Páginas do Streamlit**, sem navegador (`AppTest`): o simulador mostra 7 campos e recalcula
  ao mudar, cada ferramenta traz seu gráfico na mensagem do chat (clusters + SHAP para os
  bairros, barras para o SQL), o PCA + K-Means interativo recalcula ao mudar k, espaço e variáveis (e só usa os nomes Popular…Luxo na configuração do modelo), o chat mostra
  uma cascata SHAP por cenário na própria mensagem, a chave vem dos Secrets no deploy.
- **Idioma**: toda chave do `pt.yaml` existe no `en.yaml` com os mesmos campos, números e
  dólares no formato de cada idioma, a previsão em inglês muda os textos e não o preço, o
  agente recebe a instrução de idioma, e as três páginas abrem em inglês.

## 8. Limitações e próximos passos

- **Só Ames, Iowa, 2006-2010.** O modelo não sabe nada de outras cidades (nem do Brasil) ou do
  mercado de hoje; o agente avisa. Os preços são em dólares da época.
- **7 perguntas simples custam precisão:** MAPE de 11,5% contra 8,0% com todas as features. A
  maior perda é a qualidade do acabamento, que o comprador não sabe dar numa nota de 1 a 10.
  É uma escolha consciente de experiência do usuário; `treino.entradas` no `config.yaml` muda isso.
- **SHAP não é causalidade.** "Padrão do bairro +US$ 48 mil" é o que o modelo aprendeu dos
  dados, não uma garantia. O prompt faz o agente dizer isso quando perguntam sobre investimento.
- **Campos assumidos aumentam a incerteza**, e a faixa provável ainda não se alarga por isso.
  Próximo passo: alargar a faixa conforme o número de campos assumidos (ou regressão quantílica
  / predição conformal).
- **Base pequena:** 1.458 vendas e 25 bairros; o desvio da CV (~0,012) é maior que a diferença
  entre modelos de árvore parecidos, por isso o projeto fica com um CatBoost só.
- Com mais tempo: Optuna para as árvores, um conjunto de perguntas de avaliação do agente
  (LLM como juiz) e uma API (FastAPI) para o modelo, chamada pelo agente e pelo app.
