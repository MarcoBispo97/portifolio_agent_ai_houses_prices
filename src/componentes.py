"""Peças de interface compartilhadas pelas páginas: título, cartão de preço e explicação SHAP."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from graficos import cascata_shap, dolar, pct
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
    st.markdown(
        f"""
        <div class="price-card">
          <div class="label">Preço de venda estimado</div>
          <div class="price">{dolar(previsao.preco)}</div>
          <div class="range">Provavelmente entre {dolar(previsao.minimo)} e
            {dolar(previsao.maximo)}</div>
          <div class="range">{dolar(diferenca, sinal=True)} em relação a uma casa típica
            de Ames ({dolar(previsao.preco_base)})</div>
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
            "Característica": [c["rotulo"] for c in previsao.contribuicoes],
            "Valor": [c["valor"] for c in previsao.contribuicoes],
            "Efeito (US$)": [dolar(c["efeito_usd"], sinal=True) for c in previsao.contribuicoes],
            "Efeito (%)": [pct(c["efeito_pct"]) for c in previsao.contribuicoes],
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
    aba_tabela, aba_entradas = st.tabs(["Tabela de contribuições", "Entradas usadas"])
    with aba_tabela:
        st.dataframe(tabela_contribuicoes(previsao), hide_index=True, width="stretch")
        st.caption(
            "Os valores SHAP somam: casa típica + contribuições = preço previsto. "
            "Azul aumenta o preço, vermelho diminui."
        )
    with aba_entradas:
        linhas = [(k, v, "informado") for k, v in previsao.informados.items()]
        linhas += [(k, v, "assumido (casas parecidas)") for k, v in previsao.assumidos.items()]
        st.dataframe(
            pd.DataFrame(linhas, columns=["Campo", "Valor", "Origem"]),
            hide_index=True,
            width="stretch",
        )
