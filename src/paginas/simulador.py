"""Página "Simulador de preço": mude as características e veja o preço e o SHAP na hora.

Usa só o modelo de ML (sem LLM e sem chave de API). Os campos são as 7 características do
comprador que o modelo usa, na ordem do ``config.yaml``.
"""

import streamlit as st

from componentes import cartao_de_preco, mostrar_previsao, titulo
from i18n import t
from ml.features import nome_do_valor, rotulo, significado
from ml.preditor import ModeloNaoTreinado
from recursos import obter_preditor, versao_da_gold

titulo(t("simulador.titulo"), t("simulador.subtitulo"))

try:
    preditor = obter_preditor(versao_da_gold())
except ModeloNaoTreinado as erro:
    st.error(str(erro))
    st.stop()

coluna_form, coluna_resultado = st.columns([4, 7], gap="large")

casa = {}
with coluna_form, st.container(border=True):
    st.subheader(t("simulador.a_casa"))
    st.caption(t("simulador.modelo_info", modelo=preditor.nome_modelo, n=len(preditor.esquema)))
    if st.button(t("simulador.voltar")):
        for coluna in preditor.esquema:
            st.session_state.pop(f"sim_{coluna}", None)
    for coluna, spec in preditor.esquema.items():
        chave = f"sim_{coluna}"
        if spec["tipo"] == "numero":
            inteiro = spec["inteiro"]
            ajuda = t("simulador.faixa", minimo=f"{spec['min']:g}", maximo=f"{spec['max']:g}")
            casa[coluna] = st.number_input(
                rotulo(coluna),
                min_value=0 if inteiro else 0.0,
                value=int(spec["padrao"]) if inteiro else float(spec["padrao"]),
                step=1 if inteiro else 0.5,
                format=None if inteiro else "%.1f",
                help=ajuda,
                key=chave,
            )
        else:
            opcoes, extras = spec["opcoes"], spec.get("significados")
            casa[coluna] = st.selectbox(
                rotulo(coluna),
                opcoes,
                index=opcoes.index(spec["padrao"]),
                format_func=lambda codigo, c=coluna, e=extras: (
                    nome_do_valor(c, codigo)  # o valor interno não muda: "Luxo" -> "Luxury"
                    if e or significado(c, codigo) == codigo
                    else f"{significado(c, codigo)} ({codigo})"
                ),
                key=chave,
            )
            if extras:  # ex.: quais bairros formam o padrão escolhido ("bairros A, B, C")
                lista = extras[casa[coluna]].removeprefix("bairros ")
                st.caption(t("simulador.bairros_do_padrao", lista=lista))

previsao = preditor.prever(casa)
with coluna_resultado:
    cartao_de_preco(previsao)
    st.write("")
    mostrar_previsao(previsao, chave="simulador_shap")
