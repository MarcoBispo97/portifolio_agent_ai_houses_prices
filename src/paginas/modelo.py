"""Página "Modelo e EDA": os dados, a escolha das 5 características, o modelo e o teste.

Tudo vem dos relatórios da gold gravados pelo ``src/treinar.py`` e da tabela da silver;
não precisa de LLM.
"""

import pandas as pd
import streamlit as st

import graficos
from componentes import titulo
from config import CONFIG, PASTA_GOLD
from graficos import dolar
from ml.features import rotulo
from recursos import obter_banco, obter_relatorios, versao_da_gold


def numero(valor: float, casas: int = 4) -> str:
    """Número com vírgula decimal.

    Args:
        valor: Número.
        casas: Casas decimais.

    Returns:
        Ex.: ``"0,1077"``.
    """
    return f"{valor:.{casas}f}".replace(".", ",")


titulo(
    "Modelo e EDA",
    "Como o modelo de preço foi construído: os dados, a escolha das 5 características pelo "
    "SHAP + seleção forward, 8 modelos + blends comparados e o erro em casas nunca vistas.",
)

try:
    relatorios = obter_relatorios(versao_da_gold())
except FileNotFoundError:
    st.error("Relatórios não encontrados: rode `python src/treinar.py`.")
    st.stop()

metricas = relatorios["metricas"]
teste, teste_todas = metricas["teste"], metricas["teste_todas_features"]
casas = obter_banco().casas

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
    f"{len(metricas['entradas'])} de {metricas['n_features_disponiveis']}",
    f"RMSLE {numero(teste_todas['rmsle'])} com todas",
    delta_color="off",
    delta_arrow="off",
)

aba_eda, aba_caracteristicas, aba_modelos, aba_teste = st.tabs(
    ["Análise exploratória", "As 5 características", "Comparação de modelos", "Teste"]
)

with aba_eda:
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
    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(
            graficos.ranking_caracteristicas(
                relatorios["ranking"], metricas["entradas"], CONFIG["treino"]["candidatas"]
            ),
            width="stretch",
        )
        st.caption(
            "|SHAP| médio do melhor modelo com todas as features "
            f"({metricas['melhor_com_todas']}). "
            "Features criadas dividem a importância entre as colunas de que dependem; dados da "
            "venda (tipo e condição da venda, data) ficam de fora: não são características da casa."
        )
    with direita, st.container(border=True):
        st.plotly_chart(
            graficos.selecao_forward(relatorios["selecao"], metricas["cv_rmse_todas"]),
            width="stretch",
        )
        st.caption(
            "A cada passo entra a candidata que mais reduz o erro junto com as já escolhidas. "
            "Por isso uma candidata importante pode ficar de fora: ela repete informação que "
            "outra já trouxe (ex.: área do porão e área acabada do porão)."
        )
    with st.container(border=True):
        st.plotly_chart(graficos.importancia_global(relatorios["importancia"]), width="stretch")
        st.markdown(
            "Features do modelo final: "
            + " ".join(f"<span class='pill'>{rotulo(f)}</span>" for f in metricas["features"]),
            unsafe_allow_html=True,
        )

with aba_modelos:
    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(
            graficos.comparacao_modelos(
                relatorios["comparacao"], "Com as 5 características: RMSLE na CV (menor = melhor)"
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
            pd.DataFrame(linhas, columns=["Métrica", "5 características", "Todas as features"]),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{metricas['n_teste']} casas separadas antes de qualquer escolha. Depois o "
            f"modelo final foi retreinado com todas as {metricas['n_casas']} casas."
        )
