"""Página "Simulador de preço": mude as características e veja o preço e o SHAP na hora.

Usa só o modelo de ML (sem LLM e sem chave de API). Os campos são as 7 características do
comprador que o modelo usa, na ordem do ``config.yaml``.
"""

import streamlit as st

from componentes import cartao_de_preco, mostrar_previsao, titulo
from ml.features import significado
from ml.preditor import ModeloNaoTreinado
from recursos import obter_preditor, versao_da_gold

PES2_POR_M2 = 10.764

titulo(
    "Simulador de preço",
    "Mude qualquer característica: o modelo de ML recalcula o preço na hora e o SHAP mostra "
    "quanto cada uma soma ou tira. Os campos começam na casa típica de Ames.",
)

try:
    preditor = obter_preditor(versao_da_gold())
except ModeloNaoTreinado as erro:
    st.error(str(erro))
    st.stop()

coluna_form, coluna_resultado = st.columns([4, 7], gap="large")

casa = {}
with coluna_form, st.container(border=True):
    st.subheader("A casa")
    st.caption(f"Modelo: {preditor.nome_modelo} · {len(preditor.esquema)} características")
    if st.button("Voltar para a casa típica"):
        for coluna in preditor.esquema:
            st.session_state.pop(f"sim_{coluna}", None)
    for coluna, spec in preditor.esquema.items():
        chave = f"sim_{coluna}"
        if spec["tipo"] == "numero":
            inteiro = spec["inteiro"]
            ajuda = f"Faixa nos dados: {spec['min']:g} a {spec['max']:g}"
            if "pés²" in spec["rotulo"]:
                ajuda += f" (1 m² = {PES2_POR_M2} pés²)"
            casa[coluna] = st.number_input(
                spec["rotulo"],
                min_value=0 if inteiro else 0.0,
                value=int(spec["padrao"]) if inteiro else float(spec["padrao"]),
                step=1 if inteiro else 0.5,
                format=None if inteiro else "%.1f",
                help=ajuda,
                key=chave,
            )
            if "pés²" in spec["rotulo"]:
                st.caption(f"≈ {casa[coluna] / PES2_POR_M2:,.0f} m²".replace(",", "."))
        else:
            opcoes, extras = spec["opcoes"], spec.get("significados")
            casa[coluna] = st.selectbox(
                spec["rotulo"],
                opcoes,
                index=opcoes.index(spec["padrao"]),
                format_func=lambda codigo, c=coluna, e=extras: (
                    codigo
                    if e or significado(c, codigo) == codigo
                    else f"{significado(c, codigo)} ({codigo})"
                ),
                key=chave,
            )
            if extras:  # ex.: quais bairros formam o padrão escolhido
                st.caption(extras[casa[coluna]].capitalize())

previsao = preditor.prever(casa)
with coluna_resultado:
    cartao_de_preco(previsao)
    st.write("")
    mostrar_previsao(previsao, chave="simulador_shap")
