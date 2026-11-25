"""Página "Assistente": chat com o agente (LLM + modelo de ML + SHAP).

A configuração da página, o estilo e o ``.env`` ficam no roteador (``src/app.py``).
"""

import os

import streamlit as st
from groq import BadRequestError, Groq, RateLimitError

from agente import AgenteCasas, explicar_limite
from componentes import mostrar_previsao, titulo
from config import carregar_config
from ml.features import rotulo
from ml.preditor import ModeloNaoTreinado, Previsao
from recursos import obter_banco, obter_preditor, versao_da_gold
from tools import Recursos

AVATARES = {"assistant": "🏠", "user": "🧑"}
EXEMPLOS = [
    "Quanto vale uma casa de qualidade 8, com 2.000 pés² de área útil, em Northridge Heights?",
    "E se a qualidade fosse 5?",
    "Uma casa simples de 100 m² em Old Town, qualidade 5. Quanto custa?",
    "Por que o modelo usa só essas 5 características?",
    "Qual modelo você usa e qual é a precisão dele?",
    "Quais são os 5 bairros com a maior mediana de preço?",
]


@st.cache_resource(max_entries=1)
def criar_agente(versao: float, llm: tuple) -> AgenteCasas:
    """Cria o agente uma vez por versão do modelo e configuração do LLM.

    Args:
        versao: ``versao_da_gold()``; retreinar cria um agente novo com o schema novo.
        llm: ``(modelo, temperatura, max_passos)`` do ``config.yaml``.

    Returns:
        Agente pronto.
    """
    recursos = Recursos(obter_preditor(versao), obter_banco())
    modelo, temperatura, max_passos = llm
    cliente = Groq(api_key=os.environ["GROQ_API_KEY"])
    return AgenteCasas(recursos, cliente, modelo, temperatura, max_passos)


def mostrar_consultas(consultas: list[dict], indice: int) -> None:
    """Mostra cada ferramenta usada, para o usuário conferir de onde veio a resposta.

    Args:
        consultas: Ferramentas usadas numa resposta (``Resposta.consultas``).
        indice: Posição da mensagem no chat (para chaves únicas dos gráficos).
    """
    if not consultas:
        return
    with st.expander(f"Ferramentas usadas ({len(consultas)})"):
        for i, consulta in enumerate(consultas):
            if consulta["tool"] == "prever_preco":
                st.markdown(f"**Modelo de ML + SHAP** · `{consulta['entrada']}`")
            elif consulta["tool"] == "consultar_dados":
                st.markdown("**SQL nas vendas reais**")
                st.code(consulta["entrada"] or "(sem SQL)", language="sql")
            else:
                st.markdown(f"**Relatório do modelo** · {consulta['entrada']}")

            if consulta["erro"]:
                st.warning(consulta["erro"])
            elif isinstance(consulta["resultado"], Previsao):
                mostrar_previsao(consulta["resultado"], chave=f"shap_{indice}_{i}")
            elif consulta["tool"] == "consultar_dados":
                st.dataframe(consulta["resultado"], hide_index=True)
            else:
                st.json(consulta["retorno"], expanded=False)


titulo(
    "Valora",
    "Avaliação de imóveis com IA explicável. Pergunte o preço de uma casa em Ames, Iowa: o "
    "agente chama o modelo de ML por uma ferramenta e mostra, com SHAP, o que aumenta e o que "
    "diminui o valor.",
)

if not os.getenv("GROQ_API_KEY"):  # só esta página precisa da chave
    st.error(
        "Defina a GROQ_API_KEY no arquivo `.env` (veja o README). As outras páginas funcionam."
    )
    st.stop()

config = carregar_config()
llm = config["modelo"]
try:
    with st.spinner("Carregando o modelo..."):
        agente = criar_agente(
            versao_da_gold(), (llm["nome"], llm["temperatura"], llm["max_passos"])
        )
except ModeloNaoTreinado as erro:
    st.error(str(erro))
    st.stop()

with st.sidebar:
    preditor = agente.recursos.preditor
    st.subheader("Por dentro")
    st.markdown(
        f"<span class='pill'>LLM: {agente.modelo}</span>"
        f"<span class='pill'>ML: {preditor.nome_modelo}</span>",
        unsafe_allow_html=True,
    )
    st.markdown("**As 5 características que o modelo usa**")
    st.markdown("\n".join(f"- {rotulo(c)}" for c in preditor.esquema))
    st.subheader("Experimente perguntar")
    for exemplo in EXEMPLOS:
        if st.button(exemplo, width="stretch"):
            st.session_state.exemplo = exemplo
    if st.button("Limpar conversa", type="primary", width="stretch"):
        st.session_state.mensagens = []

if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

for indice, mensagem in enumerate(st.session_state.mensagens):
    with st.chat_message(mensagem["role"], avatar=AVATARES[mensagem["role"]]):
        st.markdown(mensagem["content"])
        mostrar_consultas(mensagem.get("consultas", []), indice)

pergunta = st.chat_input("Descreva uma casa ou pergunte sobre preços...")
pergunta = pergunta or st.session_state.pop("exemplo", None)
if pergunta:
    with st.chat_message("user", avatar=AVATARES["user"]):
        st.markdown(pergunta)

    n_historico = llm["mensagens_historico"]
    historico = [
        {"role": m["role"], "content": m["content"]}
        for m in (st.session_state.mensagens[-n_historico:] if n_historico else [])
    ]
    with st.chat_message("assistant", avatar=AVATARES["assistant"]):
        with st.spinner("Consultando o modelo..."):
            try:
                resposta = agente.responder(pergunta, historico)
                texto, consultas = resposta.texto, resposta.consultas
            except RateLimitError as erro:  # plano gratuito: limite por minuto ou por dia
                texto, consultas = explicar_limite(erro), []
            except BadRequestError:  # o modelo errou os argumentos de uma ferramenta 2 vezes
                texto = "Não consegui montar a chamada da ferramenta. Pode reformular?"
                consultas = []
            except Exception as erro:  # falha de rede ou da API do Groq
                texto, consultas = f"Não foi possível falar com o modelo: {erro}", []
        st.markdown(texto)
        mostrar_consultas(consultas, len(st.session_state.mensagens) + 1)

    st.session_state.mensagens += [
        {"role": "user", "content": pergunta},
        {"role": "assistant", "content": texto, "consultas": consultas},
    ]
