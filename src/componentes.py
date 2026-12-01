"""Peças de interface compartilhadas pelas páginas: título, cartão de preço e explicação SHAP."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from graficos import cascata_shap, dolar, pct
from i18n import t
from ml.preditor import Previsao


def titulo(texto: str, subtitulo: str) -> None:
    """Título centralizado com degradê e um subtítulo curto.

    Args:
        texto: Título principal.
        subtitulo: Uma frase sobre a página.
    """
    st.markdown(
        f"<div class='hero'><h1>{texto}</h1><p>{subtitulo}</p></div>", unsafe_allow_html=True
    )


def cartao_de_preco(previsao: Previsao) -> None:
    """Cartão de vidro com o preço previsto, a faixa provável e a comparação com a base.

    Args:
        previsao: Saída de ``PreditorDePreco.prever``.
    """
    diferenca = previsao.preco - previsao.preco_base
    faixa = t("cartao.faixa", minimo=dolar(previsao.minimo), maximo=dolar(previsao.maximo))
    base = t("cartao.base", diferenca=dolar(diferenca, sinal=True), base=dolar(previsao.preco_base))
    st.markdown(
        f"""
        <div class="price-card">
          <div class="label">{t("cartao.rotulo")}</div>
          <div class="price">{dolar(previsao.preco)}</div>
          <div class="range">{faixa}</div>
          <div class="range">{base}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tabela_contribuicoes(previsao: Previsao) -> pd.DataFrame:
    """Contribuições SHAP em tabela (a versão acessível da cascata).

    Args:
        previsao: Saída de ``PreditorDePreco.prever``.

    Returns:
        Uma linha por contribuição.
    """
    return pd.DataFrame(
        {
            t("previsao.caracteristica"): [c["rotulo"] for c in previsao.contribuicoes],
            t("previsao.valor"): [c["valor"] for c in previsao.contribuicoes],
            t("previsao.efeito_usd"): [
                dolar(c["efeito_usd"], sinal=True) for c in previsao.contribuicoes
            ],
            t("previsao.efeito_pct"): [pct(c["efeito_pct"]) for c in previsao.contribuicoes],
        }
    )


def mostrar_previsao(previsao: Previsao, chave: str, com_grafico: bool = True) -> None:
    """Cascata + tabela + entradas de uma previsão.

    Args:
        previsao: Saída de ``PreditorDePreco.prever``.
        chave: Chave única do gráfico (o Streamlit exige quando o gráfico se repete).
        com_grafico: ``False`` mostra só a tabela e as entradas (no chat, a cascata já
            aparece na própria mensagem).
    """
    for aviso in previsao.avisos:
        st.warning(aviso)
    if com_grafico:
        st.plotly_chart(cascata_shap(previsao), width="stretch", key=chave)
    aba_tabela, aba_entradas = st.tabs([t("previsao.aba_tabela"), t("previsao.aba_entradas")])
    with aba_tabela:
        st.dataframe(tabela_contribuicoes(previsao), hide_index=True, width="stretch")
        st.caption(t("previsao.legenda"))
    with aba_entradas:
        linhas = [(k, v, t("previsao.informado")) for k, v in previsao.informados.items()]
        linhas += [(k, v, t("previsao.assumido")) for k, v in previsao.assumidos.items()]
        colunas = [t("previsao.campo"), t("previsao.valor"), t("previsao.origem")]
        st.dataframe(
            pd.DataFrame(linhas, columns=colunas),
            hide_index=True,
            width="stretch",
        )
