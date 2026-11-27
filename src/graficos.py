"""Gráficos Plotly do app, todos com o mesmo visual "glass" escuro.

Cor pela função que ela cumpre:

* o SHAP é divergente: azul AUMENTA o preço, vermelho DIMINUI, cinza para os totais;
* gráficos de uma série usam o azul do Kaggle; quando há destaque (modelo vencedor), só o
  destaque é azul e o resto fica cinza;
* o padrão do bairro é uma escala ordenada: tons de azul do mais claro (Popular) ao mais
  forte (Luxo).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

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


def ablacao(tabela: pd.DataFrame) -> go.Figure:
    """Quanto o erro de CV sobe sem cada característica do comprador.

    Args:
        tabela: ``ablacao_entradas.csv``.

    Returns:
        Barras horizontais, a que mais faz falta no topo.
    """
    dados = tabela.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=dados["aumento_do_erro"],
            y=dados["rotulo"],
            orientation="h",
            marker={"color": AZUL_KAGGLE, "cornerradius": 4},
            text=dados["aumento_do_erro"].map(lambda v: f"+{v:.3f}".replace(".", ",")),
            textposition="outside",
            textfont={"color": TEXTO},
            hovertemplate="<b>Sem %{y}</b><br>o RMSLE sobe %{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(
        title="aumento do RMSLE na CV ao tirar a característica",
        range=[min(0, dados["aumento_do_erro"].min()), dados["aumento_do_erro"].max() * 1.2],
    )
    return _visual(fig, "Quanto cada característica faz falta", altura=420)


def tons_ordenados(n: int) -> list[str]:
    """``n`` tons de azul, do mais claro (mais barato) ao azul Kaggle (mais caro).

    Args:
        n: Quantos grupos.

    Returns:
        Cores em hexadecimal.
    """
    escala = [[0, "#e6f6ff"], [0.5, "#4cb5f2"], [1, "#2353d6"]]
    return sample_colorscale(escala, np.linspace(0, 1, n), colortype="rgb")


def variancia_pca(pca) -> go.Figure:
    """Variância explicada por componente, com a acumulada em linha.

    Args:
        pca: ``sklearn.decomposition.PCA`` ajustado.

    Returns:
        Barras (PC1 em destaque) + linha acumulada.
    """
    variancia = pca.explained_variance_ratio_ * 100
    nomes = [f"PC{i + 1}" for i in range(len(variancia))]
    fig = go.Figure(
        go.Bar(
            x=nomes,
            y=variancia,
            marker={"color": [AZUL_KAGGLE] + [NEUTRO] * (len(nomes) - 1), "cornerradius": 4},
            text=[f"{v:.0f}%" for v in variancia],
            textposition="outside",
            textfont={"color": TEXTO},
            hovertemplate="<b>%{x}</b><br>%{y:.1f}% da variância<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=nomes,
            y=variancia.cumsum(),
            mode="lines+markers",
            line={"color": TEXTO_SUAVE, "width": 2},
            marker={"size": 8},
            hovertemplate="até %{x}: %{y:.1f}% acumulado<extra></extra>",
        )
    )
    fig.update_yaxes(title="% da variância (linha = acumulada)", range=[0, 108])
    return _visual(fig, "PCA: variância explicada por componente", altura=380)


def pesos_pc1(pca, rotulos: list[str]) -> go.Figure:
    """Peso de cada variável do perfil na PC1 (o "padrão do bairro").

    Args:
        pca: PCA ajustado, com a PC1 já orientada para crescer com o preço.
        rotulos: Nome de cada variável, na ordem das colunas do PCA.

    Returns:
        Barras divergentes: azul sobe o padrão, vermelho desce.
    """
    pesos = pd.Series(pca.components_[0], index=rotulos).sort_values()
    fig = go.Figure(
        go.Bar(
            x=pesos.values,
            y=pesos.index,
            orientation="h",
            marker={"color": [SOBE if v >= 0 else DESCE for v in pesos], "cornerradius": 4},
            hovertemplate="<b>%{y}</b><br>peso na PC1 %{x:.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="peso na PC1")
    return _visual(fig, "O que forma a PC1 (padrão do bairro)", altura=380)


def clusters_de_bairros(
    perfil: pd.DataFrame, x: str, y: str, titulo_x: str, titulo_y: str, ordem: list[str]
) -> go.Figure:
    """Os bairros num plano, uma série por grupo do K-Means, do mais barato ao mais caro.

    Args:
        perfil: Perfil dos bairros com ``classe``, ``nome`` e ``casas``.
        x: Coluna do eixo x.
        y: Coluna do eixo y.
        titulo_x: Título do eixo x.
        titulo_y: Título do eixo y.
        ordem: Nomes dos grupos, do mais barato ao mais caro.

    Returns:
        Dispersão com legenda (um grupo por cor) e o nome do bairro no hover.
    """
    fig = go.Figure()
    for classe, cor in zip(ordem, tons_ordenados(len(ordem)), strict=True):
        grupo = perfil[perfil["classe"] == classe]
        fig.add_trace(
            go.Scatter(
                x=grupo[x],
                y=grupo[y],
                mode="markers",
                name=classe,
                marker={
                    "color": cor,
                    "size": 8 + 10 * np.sqrt(grupo["casas"] / perfil["casas"].max()),
                    "line": {"color": "rgba(255, 255, 255, 0.55)", "width": 1.5},
                },
                customdata=grupo[["nome", "casas", "preco_mediano"]].to_numpy(dtype=object),
                hovertemplate="<b>%{customdata[0]}</b><br>preço mediano US$ %{customdata[2]:,.0f}"
                "<br>%{customdata[1]} vendas no treino<extra>" + classe + "</extra>",
            )
        )
    fig.update_xaxes(title=titulo_x)
    fig.update_yaxes(title=titulo_y)
    for eixo, coluna in ((fig.update_xaxes, x), (fig.update_yaxes, y)):
        if coluna.startswith("preco"):  # eixo em dólares: US$ 300.000
            eixo(tickprefix="US$ ", tickformat=",.0f")
    figura = _visual(fig, "Os 25 bairros agrupados pelo K-Means", altura=460)
    figura.update_layout(
        showlegend=True,
        legend={"orientation": "h", "y": -0.2, "title": {"text": "Grupo "}},
        margin={"l": 10, "r": 20, "t": 50, "b": 70},
    )
    return figura


def resultado_sql(tabela: pd.DataFrame) -> go.Figure | None:
    """Barras de um resultado de SQL com uma coluna de rótulo e uma de valor, se fizer sentido.

    Ex.: "preço mediano por padrão de bairro" vira uma barra por padrão. Tabelas de uma linha,
    sem coluna numérica ou com mais de 30 linhas ficam só na tabela.

    Args:
        tabela: Resultado da ``consultar_dados``.

    Returns:
        Barras horizontais (a maior no topo; padrões de bairro na ordem Popular -> Luxo), ou
        ``None`` quando o resultado não dá um gráfico útil.
    """
    if tabela is None or not 2 <= len(tabela) <= 30:
        return None
    rotulos = [c for c in tabela.columns if not pd.api.types.is_numeric_dtype(tabela[c])]
    valores = [
        c
        for c in tabela.columns
        if pd.api.types.is_numeric_dtype(tabela[c]) and c.lower() not in ("id", "yrsold")
    ]
    if not rotulos or not valores:
        return None
    rotulo, valor = rotulos[0], valores[0]
    dados = tabela[[rotulo, valor]].dropna()
    ordem_bairro = ["Popular", "Médio", "Alto padrão", "Luxo"]
    if set(dados[rotulo]) <= set(ordem_bairro):
        dados = dados.set_index(rotulo).reindex(
            [c for c in ordem_bairro if c in set(dados[rotulo])]
        )
        dados = dados.reset_index().iloc[::-1]
    else:
        dados = dados.sort_values(valor)
    em_dolar = dados[valor].abs().max() >= 1000
    fig = go.Figure(
        go.Bar(
            x=dados[valor],
            y=dados[rotulo].astype(str),
            orientation="h",
            marker={"color": AZUL_KAGGLE, "cornerradius": 4},
            text=[dolar(v) if em_dolar else f"{v:.1f}".replace(".", ",") for v in dados[valor]],
            textposition="outside",
            textfont={"color": TEXTO},
            hovertemplate="<b>%{y}</b><br>%{x:,.0f}<extra></extra>",
        )
    )
    if em_dolar:
        fig.update_xaxes(tickprefix="US$ ", tickformat=",.0f")
    fig.update_xaxes(range=[0, dados[valor].max() * 1.25], title=valor)
    return _visual(fig, f"{valor} por {rotulo}", altura=max(260, 40 * len(dados) + 100))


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
