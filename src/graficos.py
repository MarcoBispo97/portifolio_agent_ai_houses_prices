"""Gráficos Plotly do app, todos com o mesmo visual "glass" escuro.

Cor pela função que ela cumpre:

* o SHAP é divergente: azul AUMENTA o preço, vermelho DIMINUI, cinza para os totais;
* gráficos de uma série usam o azul do Kaggle; quando há destaque (modelo vencedor,
  características escolhidas), só o destaque é azul e o resto fica cinza.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ml.preditor import Previsao

AZUL_KAGGLE = "#20BEFF"
SOBE = "#3987e5"  # polo divergente: aumenta o preço
DESCE = "#e66767"  # polo divergente: diminui o preço
NEUTRO = "#8a8a85"
TEXTO = "#f0efec"
TEXTO_SUAVE = "#c3c2b7"
GRADE = "rgba(255, 255, 255, 0.08)"


def dolar(valor: float, sinal: bool = False) -> str:
    """Formata dólares no padrão brasileiro: ``US$ 215.000`` ou ``+US$ 32.400``.

    Args:
        valor: Valor em dólares.
        sinal: ``True`` para mostrar ``+``/``-``.

    Returns:
        Texto formatado.
    """
    texto = f"US$ {abs(valor):,.0f}".replace(",", ".")
    if sinal:
        return ("+" if valor >= 0 else "−") + texto
    return texto if valor >= 0 else "−" + texto


def pct(valor: float) -> str:
    """Formata porcentagem com sinal e vírgula: ``+18,2%``.

    Args:
        valor: Porcentagem (18.2 = 18,2%).

    Returns:
        Texto formatado.
    """
    return f"{valor:+.1f}%".replace(".", ",")


def _visual(fig: go.Figure, titulo: str, altura: int = 380, **kwargs) -> go.Figure:
    """Aplica o visual comum: fundo transparente, grade discreta e texto legível.

    Args:
        fig: Figura.
        titulo: Título (nomeia a série única, então não precisa de legenda).
        altura: Altura em pixels.
        **kwargs: Argumentos extras do ``update_layout``.

    Returns:
        A mesma figura.
    """
    fig.update_layout(
        title={"text": titulo, "font": {"size": 16, "color": TEXTO}, "x": 0, "xanchor": "left"},
        height=altura,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXTO_SUAVE, "size": 13},
        margin={"l": 10, "r": 20, "t": 50, "b": 10},
        hoverlabel={"bgcolor": "#111a2e", "bordercolor": AZUL_KAGGLE, "font": {"color": TEXTO}},
        showlegend=False,
        separators=",.",
        **kwargs,
    )
    fig.update_xaxes(gridcolor=GRADE, zeroline=False, linecolor=GRADE)
    fig.update_yaxes(gridcolor=GRADE, zeroline=False, linecolor=GRADE)
    return fig


def cascata_shap(previsao: Previsao) -> go.Figure:
    """Cascata da casa típica até esta casa, uma barra por contribuição SHAP.

    Args:
        previsao: Saída de ``PreditorDePreco.prever``.

    Returns:
        Cascata horizontal que fecha no preço previsto.
    """
    passos = list(reversed(previsao.contribuicoes))  # maior efeito logo acima do total
    nomes = [
        "Casa típica (base)",
        *[f"{c['rotulo']} = {c['valor']}" if c["valor"] else c["rotulo"] for c in passos],
        "Preço previsto",
    ]
    valores = [previsao.preco_base, *[c["efeito_usd"] for c in passos], 0]
    textos = [
        dolar(previsao.preco_base),
        *[dolar(c["efeito_usd"], sinal=True) for c in passos],
        dolar(previsao.preco),
    ]
    dicas = [
        "Previsão média do modelo",
        *[f"{dolar(c['efeito_usd'], True)} ({pct(c['efeito_pct'])})" for c in passos],
        f"Faixa provável: {dolar(previsao.minimo)} a {dolar(previsao.maximo)}",
    ]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute", *["relative"] * len(passos), "total"],
            y=nomes,
            x=valores,
            text=textos,
            textposition="outside",
            textfont={"color": TEXTO},
            customdata=dicas,
            hovertemplate="<b>%{y}</b><br>%{customdata}<extra></extra>",
            increasing={"marker": {"color": SOBE}},
            decreasing={"marker": {"color": DESCE}},
            totals={"marker": {"color": NEUTRO}},
            connector={"line": {"color": GRADE, "width": 1}},
        )
    )
    menor = min(previsao.preco_base, previsao.preco) * 0.55
    fig.update_xaxes(
        range=[menor, max(previsao.preco_base, previsao.preco) * 1.3],
        tickprefix="US$ ",
        tickformat=",.0f",
    )
    return _visual(fig, "Por que esse preço: contribuições SHAP", altura=110 + 42 * len(nomes))


def comparacao_modelos(comparacao: pd.DataFrame, titulo: str) -> go.Figure:
    """Erro de validação cruzada de cada modelo, com o vencedor em destaque.

    Args:
        comparacao: ``comparacao_modelos.csv`` (ou a versão com todas as features).
        titulo: Título do gráfico.

    Returns:
        Barras horizontais, melhor no topo.
    """
    dados = comparacao.sort_values("cv_rmse", ascending=False)
    melhor = comparacao["cv_rmse"].idxmin()
    cores = [AZUL_KAGGLE if i == melhor else NEUTRO for i in dados.index]
    fig = go.Figure(
        go.Bar(
            x=dados["cv_rmse"],
            y=dados["modelo"],
            orientation="h",
            marker={"color": cores, "cornerradius": 4},
            error_x={"type": "data", "array": dados["cv_desvio"], "color": TEXTO_SUAVE, "width": 3},
            text=dados["cv_rmse"].map(lambda v: f"{v:.4f}".replace(".", ",")),
            textposition="outside",
            textfont={"color": TEXTO},
            hovertemplate="<b>%{y}</b><br>RMSLE na CV %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(range=[dados["cv_rmse"].min() * 0.9, dados["cv_rmse"].max() * 1.12])
    return _visual(fig, titulo, altura=460)


def ranking_caracteristicas(ranking: pd.DataFrame, escolhidas: list[str], n: int) -> go.Figure:
    """Importância SHAP das características candidatas, com as escolhidas em destaque.

    Args:
        ranking: ``ranking_caracteristicas.csv``.
        escolhidas: As características que a seleção forward escolheu.
        n: Quantas candidatas mostrar.

    Returns:
        Barras horizontais, mais importante no topo.
    """
    dados = ranking.head(n).iloc[::-1]
    cores = [AZUL_KAGGLE if c in escolhidas else NEUTRO for c in dados["caracteristica"]]
    fig = go.Figure(
        go.Bar(
            x=dados["importancia"],
            y=dados["rotulo"],
            orientation="h",
            marker={"color": cores, "cornerradius": 4},
            hovertemplate="<b>%{y}</b><br>|SHAP| médio %{x:.4f}<extra></extra>",
        )
    )
    return _visual(fig, f"As {n} candidatas pelo SHAP (azul = escolhidas)", altura=420)


def selecao_forward(selecao: pd.DataFrame, cv_todas: float) -> go.Figure:
    """Erro de CV a cada característica adicionada, contra o modelo com todas as features.

    Args:
        selecao: ``selecao_forward.csv``.
        cv_todas: RMSLE de CV do melhor modelo com todas as features.

    Returns:
        Gráfico de linha com a referência tracejada.
    """
    rotulos = [f"{p}. + {r}" for p, r in zip(selecao["passo"], selecao["rotulo"], strict=True)]
    fig = go.Figure(
        go.Scatter(
            x=rotulos,
            y=selecao["cv_rmse"],
            mode="lines+markers+text",
            line={"color": AZUL_KAGGLE, "width": 2},
            marker={"size": 10},
            text=selecao["cv_rmse"].map(lambda v: f"{v:.3f}".replace(".", ",")),
            textposition="top center",
            textfont={"color": TEXTO},
            hovertemplate="%{x}<br>RMSLE na CV %{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=cv_todas,
        line={"color": TEXTO_SUAVE, "dash": "dot", "width": 1},
        annotation_text=f"todas as features: {cv_todas:.3f}".replace(".", ","),
        annotation_font_color=TEXTO_SUAVE,
        annotation_position="top right",
    )
    fig.update_yaxes(title="RMSLE na CV (menor = melhor)")
    return _visual(fig, "Seleção forward: uma característica por vez", altura=420)


def importancia_global(importancia: pd.DataFrame) -> go.Figure:
    """|SHAP| médio das features do modelo final, como % típico de efeito no preço.

    Args:
        importancia: ``importancia_global.csv``.

    Returns:
        Barras horizontais, mais importante no topo.
    """
    dados = importancia.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=dados["efeito_tipico_pct"],
            y=dados["rotulo"],
            orientation="h",
            marker={"color": AZUL_KAGGLE, "cornerradius": 4},
            text=dados["efeito_tipico_pct"].map(lambda v: f"{v:.1f}%".replace(".", ",")),
            textposition="outside",
            textfont={"color": TEXTO},
            hovertemplate="<b>%{y}</b><br>move o preço em %{x:.1f}% em média<extra></extra>",
        )
    )
    fig.update_xaxes(ticksuffix="%", range=[0, dados["efeito_tipico_pct"].max() * 1.25])
    return _visual(fig, "O que pesa no preço: |SHAP| médio em % do preço", altura=360)


def previsto_vs_real(previsoes: pd.DataFrame) -> go.Figure:
    """Previsões nas casas de teste contra os preços reais.

    Args:
        previsoes: ``previsoes_teste.csv``.

    Returns:
        Dispersão com a diagonal da previsão perfeita.
    """
    topo = max(previsoes["real"].max(), previsoes["previsto"].max()) * 1.05
    fig = go.Figure(
        [
            go.Scatter(
                x=[0, topo],
                y=[0, topo],
                mode="lines",
                line={"color": TEXTO_SUAVE, "dash": "dot", "width": 1},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=previsoes["real"],
                y=previsoes["previsto"],
                mode="markers",
                marker={
                    "size": 8,
                    "color": AZUL_KAGGLE,
                    "opacity": 0.75,
                    "line": {"color": "#0a0f1e", "width": 1},
                },
                hovertemplate="Real US$ %{x:,.0f}<br>Previsto US$ %{y:,.0f}<extra></extra>",
            ),
        ]
    )
    fig.update_xaxes(title="preço real", tickprefix="US$ ", tickformat="~s", range=[0, topo])
    fig.update_yaxes(title="preço previsto", tickprefix="US$ ", tickformat="~s", range=[0, topo])
    return _visual(fig, "Casas de teste (nunca vistas no treino): previsto vs real")


def distribuicao_precos(casas: pd.DataFrame) -> go.Figure:
    """Histograma dos preços de venda.

    Args:
        casas: Tabela da silver.

    Returns:
        Histograma.
    """
    fig = go.Figure(
        go.Histogram(
            x=casas["SalePrice"],
            nbinsx=60,
            marker={"color": AZUL_KAGGLE, "line": {"color": "#0a0f1e", "width": 1}},
            hovertemplate="US$ %{x}<br>%{y} casas<extra></extra>",
        )
    )
    fig.update_xaxes(tickprefix="US$ ", tickformat="~s")
    return _visual(fig, "Preços de venda: cauda longa à direita (o modelo aprende o log)")


def preco_por_bairro(casas: pd.DataFrame) -> go.Figure:
    """Preço mediano por bairro.

    Args:
        casas: Tabela da silver.

    Returns:
        Barras horizontais, mais caro no topo.
    """
    dados = (
        casas.groupby("Neighborhood")["SalePrice"]
        .agg(["median", "size"])
        .sort_values("median")
        .reset_index()
    )
    fig = go.Figure(
        go.Bar(
            x=dados["median"],
            y=dados["Neighborhood"],
            orientation="h",
            marker={"color": AZUL_KAGGLE, "cornerradius": 4},
            customdata=dados["size"],
            hovertemplate="<b>%{y}</b><br>mediana US$ %{x:,.0f}<br>%{customdata} vendas"
            "<extra></extra>",
        )
    )
    fig.update_xaxes(tickprefix="US$ ", tickformat="~s")
    return _visual(fig, "Preço mediano por bairro", altura=620)
