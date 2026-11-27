"""Página "Modelo e EDA": dados, características, padrão do bairro, modelos e teste.

O padrão do bairro tem PCA + K-Means interativo. Tudo vem dos relatórios da gold gravados
pelo ``src/treinar.py`` e da tabela da silver; não precisa de LLM.
"""

import pandas as pd
import streamlit as st

import graficos
from componentes import titulo
from config import ARQUIVO_SILVER, PASTA_GOLD
from graficos import dolar
from ml.bairros import (
    ESPACO_PADRAO,
    ESPACOS,
    VARIAVEIS_PERFIL,
    nomes_genericos,
    r2_da_classe,
)
from ml.features import CLASSES_BAIRRO, rotulo
from recursos import (
    obter_agrupamento,
    obter_bairros_de_treino,
    obter_banco,
    obter_relatorios,
    versao_da_gold,
)

URL_KAGGLE = "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data"
K_DO_MODELO = len(CLASSES_BAIRRO)


def numero(valor: float, casas: int = 4) -> str:
    """Número com vírgula decimal.

    Args:
        valor: Número.
        casas: Casas decimais.

    Returns:
        Ex.: ``"0,1077"``.
    """
    return f"{valor:.{casas}f}".replace(".", ",")


@st.fragment
def aba_padrao_do_bairro() -> None:
    """PCA + K-Means dos bairros com os controles do usuário, comparado com o do modelo.

    É um fragmento: mudar um controle reroda só esta aba, e não os gráficos das outras.
    """
    versao = ARQUIVO_SILVER.stat().st_mtime
    _, vendas = obter_bairros_de_treino(versao)
    st.markdown(
        "O usuário diz só o **padrão do bairro** (Popular, Médio, Alto padrão ou Luxo), e não "
        "um dos 25 nomes. Cada bairro vira um perfil de 11 variáveis das casas de treino; o "
        "**PCA** resume o perfil num eixo de padrão (PC1) e o **K-Means** agrupa os bairros. "
        "Mude os controles e compare com a configuração usada pelo modelo."
    )
    controles = st.columns([5, 3, 2])
    variaveis = controles[0].multiselect(
        "Variáveis do perfil no PCA",
        list(VARIAVEIS_PERFIL),
        default=list(VARIAVEIS_PERFIL),
        format_func=lambda v: VARIAVEIS_PERFIL[v][3],
        key="pca_variaveis",
    )
    espaco = controles[1].radio(
        "Onde o K-Means agrupa",
        list(ESPACOS),
        format_func=ESPACOS.get,
        index=list(ESPACOS).index(ESPACO_PADRAO),
        key="pca_espaco",
    )
    k = controles[2].slider("Grupos (k)", 2, 8, K_DO_MODELO, key="pca_k")
    if espaco != "so_preco" and len(variaveis) < 2:
        st.warning("Escolha pelo menos 2 variáveis para o PCA.")
        return

    modelo = obter_agrupamento(versao, (), ESPACO_PADRAO, K_DO_MODELO)  # referência
    atual = obter_agrupamento(versao, tuple(variaveis), espaco, k)  # cópia: pode mudar
    r2_modelo = r2_da_classe(vendas, modelo.perfil["classe"])
    r2_atual = r2_da_classe(vendas, atual.perfil["classe"])
    e_o_do_modelo = (
        sorted(atual.variaveis) == sorted(VARIAVEIS_PERFIL)
        and espaco == ESPACO_PADRAO
        and k == K_DO_MODELO
    )
    if e_o_do_modelo:
        st.success("Esta é a configuração usada pelo modelo (11 variáveis, PC1 + preço, k = 4).")

    blocos = st.columns(4)
    blocos[0].metric(
        "Variância na PC1",
        f"{atual.pca.explained_variance_ratio_[0]:.0%}",
        help="Quanto do perfil dos bairros a 1ª componente do PCA resume sozinha.",
    )
    blocos[1].metric(
        "Silhueta",
        numero(atual.silhueta, 2),
        f"{atual.silhueta - modelo.silhueta:+.2f}".replace(".", ",") + " vs. modelo",
        delta_color="normal",
        help="De -1 a 1: quão separados os grupos ficam (maior = mais separados).",
    )
    blocos[2].metric(
        "R² da classe",
        numero(r2_atual, 3),
        f"{r2_atual - r2_modelo:+.3f}".replace(".", ",") + " vs. modelo",
        delta_color="normal",
        help="Quanto da variação do log do preço, nas casas de treino, o grupo explica sozinho.",
    )
    blocos[3].metric("Inércia", numero(atual.inercia, 2), help="Menor = grupos mais compactos.")

    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.variancia_pca(atual.pca), width="stretch", key="pca_variancia")
    with direita, st.container(border=True):
        rotulos = [VARIAVEIS_PERFIL[v][3] for v in atual.variaveis]
        st.plotly_chart(graficos.pesos_pc1(atual.pca, rotulos), width="stretch", key="pca_pesos")

    eixos = {
        "pc1_preco": ("pc1", "preco_mediano", "PC1: padrão do bairro", "preço mediano"),
        "pc1_pc2": ("pc1", "pc2", "PC1: padrão do bairro", "PC2"),
        "so_preco": ("preco_mediano", "preco_pe2_mediano", "preço mediano", "preço por pé²"),
    }[espaco]
    ordem = CLASSES_BAIRRO if e_o_do_modelo else nomes_genericos(k)
    if not e_o_do_modelo and k == K_DO_MODELO:  # 4 grupos de outro jeito não são os do modelo
        genericos = dict(zip(CLASSES_BAIRRO, ordem, strict=True))
        atual.perfil["classe"] = atual.perfil["classe"].map(genericos)
    with st.container(border=True):
        st.plotly_chart(
            graficos.clusters_de_bairros(atual.perfil, *eixos, ordem),
            width="stretch",
            key="pca_clusters",
        )
        resumo = (
            atual.perfil.groupby("classe")
            .agg(
                bairros=("nome", "size"),
                vendas=("casas", "sum"),
                preco=("preco_mediano", "median"),
                quais=("nome", lambda nomes: ", ".join(sorted(nomes))),
            )
            .reindex(ordem)
        )
        resumo["preco"] = resumo["preco"].map(dolar)
        resumo.index.name = "Padrão" if e_o_do_modelo else "Grupo"
        st.dataframe(
            resumo.rename(
                columns={
                    "bairros": "Bairros",
                    "vendas": "Vendas",
                    "preco": "Preço mediano",
                    "quais": "Quais",
                }
            ),
            width="stretch",
        )
        st.caption(
            "Só as casas de treino (a mesma divisão do treino do modelo). Tamanho do ponto = "
            "vendas no bairro. O modelo usa a configuração padrão; os controles servem para "
            "explorar, e não mudam o modelo. Passo a passo em `EDA/EDA_bairros.ipynb`."
        )


titulo(
    "Modelo e EDA",
    "Como o modelo de preço foi construído: os dados do Kaggle, as 7 características do "
    "comprador, o padrão do bairro com PCA + K-Means, 8 modelos + blends comparados e o erro "
    "em casas nunca vistas.",
)

try:
    relatorios = obter_relatorios(versao_da_gold())
except FileNotFoundError:
    st.error("Relatórios não encontrados: rode `python src/treinar.py`.")
    st.stop()

metricas = relatorios["metricas"]
teste, teste_todas = metricas["teste"], metricas["teste_todas_features"]
casas = obter_banco().casas
n_entradas = len(metricas["entradas"])

blocos = st.columns(5)
nome = metricas["nome_modelo"]
if nome.startswith("Blend("):  # "Blend(Ridge+XGBoost)" não cabe no bloco: membros vão no delta
    membros = nome.removeprefix("Blend(").removesuffix(")").replace("+", " + ")
    blocos[0].metric("Melhor modelo", "Blend", membros, delta_color="off", delta_arrow="off")
else:
    blocos[0].metric("Melhor modelo", nome)
blocos[1].metric("RMSLE no teste", numero(teste["rmsle"]), help="Métrica do Kaggle; menor é melhor")
blocos[2].metric(
    "Erro típico (MAE)",
    dolar(teste["mae_usd"]),
    f"MAPE {numero(teste['mape'] * 100, 1)}%",
    delta_color="off",
    delta_arrow="off",
)
blocos[3].metric("R² em casas novas", numero(teste["r2"], 3))
blocos[4].metric(
    "Características usadas",
    f"{n_entradas} de {metricas['n_features_disponiveis']}",
    f"RMSLE {numero(teste_todas['rmsle'])} com todas",
    delta_color="off",
    delta_arrow="off",
)

aba_eda, aba_caracteristicas, aba_bairros, aba_modelos, aba_teste = st.tabs(
    [
        "Análise exploratória",
        f"As {n_entradas} características",
        "Padrão do bairro (PCA + K-Means)",
        "Comparação de modelos",
        "Teste",
    ]
)

with aba_eda:
    st.markdown(
        f"Dados: [House Prices - Advanced Regression Techniques]({URL_KAGGLE}) (Kaggle), "
        "vendas de casas em Ames, Iowa, de 2006 a 2010. Análise completa em "
        "`EDA/EDA_casas.ipynb` e `EDA/EDA_bairros.ipynb`."
    )
    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.distribuicao_precos(casas), width="stretch")
        total = f"{len(casas):,}".replace(",", ".")
        st.caption(
            f"{total} vendas em Ames, Iowa, 2006-2010 (2 vendas parciais atípicas "
            f"removidas). Mediana {dolar(casas['SalePrice'].median())}; assimetria "
            f"{numero(casas['SalePrice'].skew(), 2)}, por isso o modelo aprende o log do preço."
        )
    with direita, st.container(border=True):
        st.plotly_chart(graficos.preco_por_bairro(casas), width="stretch")

with aba_caracteristicas:
    st.markdown(
        "O agente pede só o que um comprador sabe responder sobre a casa: "
        + " ".join(f"<span class='pill'>{rotulo(f)}</span>" for f in metricas["entradas"]),
        unsafe_allow_html=True,
    )
    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.ablacao(relatorios["ablacao"]), width="stretch")
        st.caption(
            "Ablação: o erro de validação cruzada do modelo final sem cada característica (as "
            "outras ficam). Mostra o que cada uma acrescenta além das outras: quartos, por "
            "exemplo, repetem parte da informação da área útil."
        )
    with direita, st.container(border=True):
        st.plotly_chart(graficos.importancia_global(relatorios["importancia"]), width="stretch")
        st.caption("|SHAP| médio de cada característica no modelo final, em todas as casas.")

with aba_bairros:
    aba_padrao_do_bairro()

with aba_modelos:
    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(
            graficos.comparacao_modelos(
                relatorios["comparacao"],
                f"Com as {n_entradas} características: RMSLE na CV (menor = melhor)",
            ),
            width="stretch",
        )
    with direita, st.container(border=True):
        st.plotly_chart(
            graficos.comparacao_modelos(
                relatorios["comparacao_todas"], "Referência com todas as features"
            ),
            width="stretch",
        )
    st.caption(
        "Mesmos 5 folds para todos os modelos, só na parte de treino. A regularização dos "
        "lineares foi ajustada por grid search; os blends fazem a média das previsões dos "
        "melhores no espaço do log. Barras de erro = desvio-padrão entre os folds."
    )

with aba_teste:
    esquerda, direita = st.columns([3, 2])
    previsoes = pd.read_csv(PASTA_GOLD / "previsoes_teste.csv")
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.previsto_vs_real(previsoes), width="stretch")
    with direita, st.container(border=True):
        st.markdown("**Erro nas casas de teste**")
        linhas = [
            ("RMSLE (métrica do Kaggle)", numero(teste["rmsle"]), numero(teste_todas["rmsle"])),
            ("RMSE", dolar(teste["rmse_usd"]), dolar(teste_todas["rmse_usd"])),
            ("MAE", dolar(teste["mae_usd"]), dolar(teste_todas["mae_usd"])),
            (
                "MAPE",
                f"{numero(teste['mape'] * 100, 1)}%",
                f"{numero(teste_todas['mape'] * 100, 1)}%",
            ),
            ("R²", numero(teste["r2"], 3), numero(teste_todas["r2"], 3)),
        ]
        st.dataframe(
            pd.DataFrame(
                linhas, columns=["Métrica", f"{n_entradas} características", "Todas as features"]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{metricas['n_teste']} casas separadas antes de qualquer escolha. Depois o "
            f"modelo final foi retreinado com todas as {metricas['n_casas']} casas."
        )
