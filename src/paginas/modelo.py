"""Página "Modelo e EDA": dados, características, padrão do bairro, o modelo e o teste.

O padrão do bairro tem PCA + K-Means interativo. Tudo vem dos relatórios da gold gravados
pelo ``src/treinar.py`` e da tabela da silver; não precisa de LLM.
"""

import pandas as pd
import streamlit as st

import graficos
import i18n
from componentes import titulo
from config import ARQUIVO_SILVER, CONFIG, PASTA_GOLD
from graficos import dolar
from i18n import t, traducao
from ml.bairros import (
    ESPACO_PADRAO,
    ESPACOS,
    VARIAVEIS_PERFIL,
    nomes_genericos,
    r2_da_classe,
)
from ml.features import CLASSES_BAIRRO, COLUNA_CLASSE_BAIRRO, nome_do_valor, rotulo
from recursos import (
    obter_agrupamento,
    obter_bairros_de_treino,
    obter_banco,
    obter_relatorios,
    versao_da_gold,
)

URL_KAGGLE = "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data"
LINK_KAGGLE = f"[House Prices - Advanced Regression Techniques]({URL_KAGGLE})"
K_DO_MODELO = len(CLASSES_BAIRRO)


def numero(valor: float, casas: int = 4) -> str:
    """Número no formato do idioma da tela, com 4 casas por padrão.

    Args:
        valor: Número.
        casas: Casas decimais.

    Returns:
        Ex.: ``"0,1077"`` (ou ``"0.1077"`` em inglês).
    """
    return i18n.numero(valor, casas)


def com_sinal(valor: float, casas: int) -> str:
    """Diferença com sinal, ex.: ``"+0,012"``.

    Args:
        valor: Diferença.
        casas: Casas decimais.

    Returns:
        Texto com ``+`` ou ``-``.
    """
    return ("+" if valor >= 0 else "-") + numero(abs(valor), casas)


def nome_da_variavel(variavel: str) -> str:
    """Nome de uma variável do perfil dos bairros no idioma da tela.

    Args:
        variavel: Chave de ``VARIAVEIS_PERFIL``, ex.: ``"preco_mediano"``.

    Returns:
        Ex.: ``"Preço mediano"`` (ou ``"Median price"``).
    """
    return traducao(f"perfil.{variavel}") or VARIAVEIS_PERFIL[variavel][3]


@st.fragment
def aba_padrao_do_bairro() -> None:
    """PCA + K-Means dos bairros com os controles do usuário, comparado com o do modelo.

    É um fragmento: mudar um controle reroda só esta aba, e não os gráficos das outras.
    """
    versao = ARQUIVO_SILVER.stat().st_mtime
    _, vendas = obter_bairros_de_treino(versao)
    st.markdown(t("modelo.bairros_intro"))
    controles = st.columns([5, 3, 2])
    variaveis = controles[0].multiselect(
        t("modelo.variaveis_pca"),
        list(VARIAVEIS_PERFIL),
        default=list(VARIAVEIS_PERFIL),
        format_func=nome_da_variavel,
        key="pca_variaveis",
    )
    espaco = controles[1].radio(
        t("modelo.onde_agrupa"),
        list(ESPACOS),
        format_func=lambda e: traducao(f"espacos.{e}") or ESPACOS[e],
        index=list(ESPACOS).index(ESPACO_PADRAO),
        key="pca_espaco",
    )
    k = controles[2].slider(t("modelo.grupos_k"), 2, 8, K_DO_MODELO, key="pca_k")
    if espaco != "so_preco" and len(variaveis) < 2:
        st.warning(t("modelo.minimo_variaveis"))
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
        st.success(t("modelo.configuracao_do_modelo"))

    blocos = st.columns(4)
    blocos[0].metric(
        t("modelo.variancia_pc1"),
        f"{atual.pca.explained_variance_ratio_[0]:.0%}",
        help=t("modelo.variancia_pc1_ajuda"),
    )
    blocos[1].metric(
        t("modelo.silhueta"),
        numero(atual.silhueta, 2),
        t("modelo.vs_modelo", delta=com_sinal(atual.silhueta - modelo.silhueta, 2)),
        delta_color="normal",
        help=t("modelo.silhueta_ajuda"),
    )
    blocos[2].metric(
        t("modelo.r2_classe"),
        numero(r2_atual, 3),
        t("modelo.vs_modelo", delta=com_sinal(r2_atual - r2_modelo, 3)),
        delta_color="normal",
        help=t("modelo.r2_classe_ajuda"),
    )
    blocos[3].metric(t("modelo.inercia"), numero(atual.inercia, 2), help=t("modelo.inercia_ajuda"))

    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.variancia_pca(atual.pca), width="stretch", key="pca_variancia")
    with direita, st.container(border=True):
        rotulos = [nome_da_variavel(v) for v in atual.variaveis]
        st.plotly_chart(graficos.pesos_pc1(atual.pca, rotulos), width="stretch", key="pca_pesos")

    pc1, preco = t("graficos.eixo_pc1"), t("graficos.preco_mediano")
    eixos = {
        "pc1_preco": ("pc1", "preco_mediano", pc1, preco),
        "pc1_pc2": ("pc1", "pc2", pc1, t("graficos.eixo_pc2")),
        "so_preco": ("preco_mediano", "preco_m2_mediano", preco, t("graficos.eixo_preco_m2")),
    }[espaco]
    if e_o_do_modelo:
        ordem = CLASSES_BAIRRO  # o gráfico mostra "Luxury" em inglês; o valor não muda
    else:  # outra configuração: grupos numerados, mesmo com 4 (não são os do modelo)
        ordem = [f"{t('graficos.grupo')} {i + 1}" for i in range(k)]
        origem = CLASSES_BAIRRO if k == K_DO_MODELO else nomes_genericos(k)
        atual.perfil["classe"] = atual.perfil["classe"].map(dict(zip(origem, ordem, strict=True)))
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
        resumo.index = [nome_do_valor(COLUNA_CLASSE_BAIRRO, c) for c in resumo.index]
        resumo.index.name = t("modelo.padrao") if e_o_do_modelo else t("modelo.grupo")
        st.dataframe(
            resumo.rename(
                columns={
                    "bairros": t("modelo.bairros"),
                    "vendas": t("modelo.vendas"),
                    "preco": t("modelo.preco_mediano"),
                    "quais": t("modelo.quais"),
                }
            ),
            width="stretch",
        )
        st.caption(t("modelo.bairros_legenda"))


titulo(t("modelo.titulo"), t("modelo.subtitulo"))

try:
    relatorios = obter_relatorios(versao_da_gold())
except FileNotFoundError:
    st.error(t("modelo.sem_relatorios"))
    st.stop()

metricas = relatorios["metricas"]
teste, teste_todas = metricas["teste"], metricas["teste_todas_features"]
casas = obter_banco().casas
n_entradas = len(metricas["entradas"])

blocos = st.columns(5)
blocos[0].metric(
    t("modelo.metrica_modelo"), metricas["nome_modelo"], help=t("modelo.metrica_modelo_ajuda")
)
blocos[1].metric(
    t("modelo.metrica_rmsle"), numero(teste["rmsle"]), help=t("modelo.metrica_rmsle_ajuda")
)
blocos[2].metric(
    t("modelo.metrica_mae"),
    dolar(teste["mae_usd"]),
    f"MAPE {numero(teste['mape'] * 100, 1)}%",
    delta_color="off",
    delta_arrow="off",
)
blocos[3].metric(t("modelo.metrica_r2"), numero(teste["r2"], 3))
blocos[4].metric(
    t("modelo.metrica_usadas"),
    t("modelo.usadas_valor", n=n_entradas, total=metricas["n_features_disponiveis"]),
    t("modelo.com_todas", valor=numero(teste_todas["rmsle"])),
    delta_color="off",
    delta_arrow="off",
)

aba_eda, aba_caracteristicas, aba_bairros, aba_modelos, aba_teste = st.tabs(
    [
        t("modelo.aba_eda"),
        t("modelo.aba_caracteristicas", n=n_entradas),
        t("modelo.aba_bairros"),
        t("modelo.aba_modelo"),
        t("modelo.aba_teste"),
    ]
)

with aba_eda:
    st.markdown(t("modelo.dados", link=LINK_KAGGLE))
    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.distribuicao_precos(casas), width="stretch")
        st.caption(
            t(
                "modelo.distribuicao_legenda",
                total=numero(len(casas), 0),
                mediana=dolar(casas["SalePrice"].median()),
                assimetria=numero(casas["SalePrice"].skew(), 2),
            )
        )
    with direita, st.container(border=True):
        st.plotly_chart(graficos.preco_por_bairro(casas), width="stretch")

with aba_caracteristicas:
    st.markdown(
        t("modelo.agente_pede")
        + " "
        + " ".join(f"<span class='pill'>{rotulo(f)}</span>" for f in metricas["entradas"]),
        unsafe_allow_html=True,
    )
    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.ablacao(relatorios["ablacao"]), width="stretch")
        st.caption(t("modelo.ablacao_legenda"))
    with direita, st.container(border=True):
        st.plotly_chart(graficos.importancia_global(relatorios["importancia"]), width="stretch")
        st.caption(t("modelo.importancia_legenda"))

with aba_bairros:
    aba_padrao_do_bairro()

with aba_modelos:
    st.markdown(t("modelo.um_modelo", modelo=metricas["nome_modelo"]))
    parametros = pd.DataFrame(
        {
            t("modelo.parametro"): list(metricas["parametros"]),
            t("modelo.valor"): map(str, metricas["parametros"].values()),
        }
    )
    esquerda, direita = st.columns([2, 3])
    esquerda.dataframe(parametros, hide_index=True, width="stretch")
    direita.metric(
        t("modelo.rmsle_cv"),
        numero(metricas["cv_rmse"]),
        t(
            "modelo.rmsle_cv_desvio",
            desvio=numero(metricas["cv_desvio"]),
            folds=CONFIG["treino"]["folds_cv"],
        ),
        delta_color="off",
        delta_arrow="off",
        help=t("modelo.rmsle_cv_ajuda"),
    )

with aba_teste:
    esquerda, direita = st.columns([3, 2])
    previsoes = pd.read_csv(PASTA_GOLD / "previsoes_teste.csv")
    with esquerda, st.container(border=True):
        st.plotly_chart(graficos.previsto_vs_real(previsoes), width="stretch")
    with direita, st.container(border=True):
        st.markdown(t("modelo.erro_no_teste"))
        linhas = [
            (t("modelo.rmsle_kaggle"), numero(teste["rmsle"]), numero(teste_todas["rmsle"])),
            ("RMSE", dolar(teste["rmse_usd"]), dolar(teste_todas["rmse_usd"])),
            ("MAE", dolar(teste["mae_usd"]), dolar(teste_todas["mae_usd"])),
            (
                "MAPE",
                f"{numero(teste['mape'] * 100, 1)}%",
                f"{numero(teste_todas['mape'] * 100, 1)}%",
            ),
            ("R²", numero(teste["r2"], 3), numero(teste_todas["r2"], 3)),
        ]
        colunas = [
            t("modelo.metrica"),
            t("modelo.n_caracteristicas", n=n_entradas),
            t("modelo.todas_features"),
        ]
        st.dataframe(pd.DataFrame(linhas, columns=colunas), hide_index=True, width="stretch")
        st.caption(
            t("modelo.teste_legenda", n_teste=metricas["n_teste"], n_casas=metricas["n_casas"])
        )
