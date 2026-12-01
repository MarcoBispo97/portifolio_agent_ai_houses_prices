"""Página "Assistente": chat com o agente (LLM + modelo de ML + SHAP).

A configuração da página, o estilo e o ``.env`` ficam no roteador (``src/app.py``).
"""

import hashlib
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from groq import AuthenticationError, BadRequestError, Groq, RateLimitError

import graficos
from agente import AgenteCasas, explicar_chave_recusada, explicar_limite
from componentes import mostrar_previsao, titulo
from config import PASTA_GOLD, carregar_config
from graficos import cascata_shap, dolar
from ml.features import CLASSES_BAIRRO, rotulo
from ml.preditor import Comparacao, ModeloNaoTreinado, Previsao
from recursos import obter_banco, obter_preditor, versao_da_gold
from tools import Recursos

AVATARES = {"assistant": "🏠", "user": "🧑"}
MAX_GRAFICOS_LADO_A_LADO = 2  # até 2 gráficos por linha na mensagem
URL_KAGGLE = "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data"
EXEMPLOS = [
    "Quanto vale uma casa de 180 m², 3 quartos, 2 banheiros e 2 vagas num bairro de alto padrão?",
    "E se o bairro fosse popular?",
    "Um sobrado de 2 andares, 4 quartos, 3,5 banheiros, em ótimo estado, em Northridge Heights.",
    "Como você classificou os bairros em popular, médio, alto padrão e luxo?",
    "Qual modelo você usa e qual é a precisão dele?",
    "Qual é o preço mediano em cada padrão de bairro?",
]


def id_da_chave(chave: str) -> str:
    """Identifica a chave sem guardá-la: o hash entra na chave do cache do agente.

    Args:
        chave: ``GROQ_API_KEY``.

    Returns:
        12 primeiros caracteres do SHA-256 da chave.
    """
    return hashlib.sha256(chave.encode()).hexdigest()[:12]


@st.cache_resource(max_entries=1)
def criar_agente(versao: float, llm: tuple, chave: str) -> AgenteCasas:
    """Cria o agente uma vez por versão do modelo, configuração do LLM e chave.

    Args:
        versao: ``versao_da_gold()``; retreinar cria um agente novo com o schema novo.
        llm: ``(modelo, temperatura, max_passos)`` do ``config.yaml``.
        chave: ``id_da_chave(GROQ_API_KEY)``; trocar a chave nos Secrets cria outro cliente.

    Returns:
        Agente pronto.
    """
    recursos = Recursos(obter_preditor(versao), obter_banco())
    modelo, temperatura, max_passos = llm
    cliente = Groq(api_key=os.environ["GROQ_API_KEY"])
    return AgenteCasas(recursos, cliente, modelo, temperatura, max_passos)


def graficos_da_consulta(consulta: dict) -> list[tuple[str | None, go.Figure]]:
    """Os gráficos que acompanham o resultado de uma ferramenta na mensagem do chat.

    * ``prever_preco``: a cascata SHAP da casa;
    * ``comparar_cenarios``: as cascatas de antes e de depois;
    * ``explicar_modelo``: conforme o assunto: clusters dos bairros + SHAP global, SHAP global
      + ablação ou previsto x real (em ``modelos``, junto do trecho do config.yaml);
    * ``consultar_dados``: barras do resultado, quando ele tem rótulo e valor.

    Args:
        consulta: Um item de ``Resposta.consultas``.

    Returns:
        ``[(título ou None, figura)]``; vazio quando não há gráfico.
    """
    resultado = consulta["resultado"]
    if consulta["erro"] or resultado is None:
        return []
    if isinstance(resultado, Previsao):
        return [(None, cascata_shap(resultado))]
    if isinstance(resultado, Comparacao):
        return [
            (f"Antes: {dolar(resultado.antes.preco)}", cascata_shap(resultado.antes)),
            (f"Depois: {dolar(resultado.depois.preco)}", cascata_shap(resultado.depois)),
        ]
    if consulta["tool"] == "consultar_dados":
        grafico = graficos.resultado_sql(resultado)
        return [(None, grafico)] if grafico is not None else []
    if consulta["tool"] == "explicar_modelo":
        assunto = resultado.get("assunto")
        shap_global = (None, graficos.importancia_global(resultado["importancia"]))
        if assunto == "bairros":
            bairros = resultado["bairros"]
            eixos = ("pc1", "preco_mediano", "PC1: padrão do bairro", "preço mediano")
            return [
                (None, graficos.clusters_de_bairros(bairros, *eixos, CLASSES_BAIRRO)),
                shap_global,
            ]
        if assunto in ("modelos", "precisao"):  # modelos também mostra o config.yaml
            previsoes = pd.read_csv(PASTA_GOLD / "previsoes_teste.csv")
            return [(None, graficos.previsto_vs_real(previsoes))]
        return [shap_global, (None, graficos.ablacao(resultado["ablacao"]))]
    return []


def mostrar_graficos(consultas: list[dict], indice: int) -> None:
    """Mostra os gráficos de todas as ferramentas usadas direto na mensagem do chat.

    O SHAP e os gráficos são o centro da conversa: ficam na própria mensagem, logo abaixo do
    texto, e não escondidos em "Ferramentas usadas". Dois ou mais ficam lado a lado.

    Args:
        consultas: Ferramentas usadas numa resposta (``Resposta.consultas``).
        indice: Posição da mensagem no chat (para chaves únicas dos gráficos).
    """
    for consulta in consultas:  # pergunta sobre o modelo: o trecho do config.yaml
        resultado = consulta["resultado"]
        if consulta["tool"] == "explicar_modelo" and isinstance(resultado, dict):
            if "config_modelo" in resultado:
                st.code(resultado["config_modelo"], language="yaml")
    previsoes = sum(isinstance(c["resultado"], Previsao) and not c["erro"] for c in consultas)
    figuras, cenario, titulos_do_modelo = [], 0, set()
    for consulta in consultas:
        itens = graficos_da_consulta(consulta)
        if consulta["tool"] == "explicar_modelo":  # modelos + precisao: previsto x real uma vez
            itens = [i for i in itens if i[1].layout.title.text not in titulos_do_modelo]
            titulos_do_modelo |= {figura.layout.title.text for _, figura in itens}
        if itens and isinstance(consulta["resultado"], Previsao) and previsoes > 1:
            cenario += 1  # várias previsões na mesma resposta: numera os cenários
            titulo_cenario = f"Cenário {cenario}: {dolar(consulta['resultado'].preco)}"
            itens = [(titulo_cenario, itens[0][1])]
        figuras += itens
    if not figuras:
        return
    colunas = st.columns(min(len(figuras), MAX_GRAFICOS_LADO_A_LADO))
    for i, (titulo_grafico, figura) in enumerate(figuras):
        with colunas[i % len(colunas)]:
            if titulo_grafico:
                figura.update_layout(title_text=titulo_grafico)
            st.plotly_chart(figura, width="stretch", key=f"grafico_chat_{indice}_{i}")


def tabela_variacoes(comparacao: Comparacao) -> pd.DataFrame:
    """Variação de cada contribuição SHAP entre os dois cenários, em tabela.

    Args:
        comparacao: Saída de ``PreditorDePreco.comparar``.

    Returns:
        Uma linha por característica, maior variação primeiro.
    """
    return pd.DataFrame(
        {
            "Característica": [v["rotulo"] for v in comparacao.variacoes],
            "Antes": [dolar(v["antes_usd"], sinal=True) for v in comparacao.variacoes],
            "Depois": [dolar(v["depois_usd"], sinal=True) for v in comparacao.variacoes],
            "Variação": [dolar(v["variacao_usd"], sinal=True) for v in comparacao.variacoes],
        }
    )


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
            elif consulta["tool"] == "comparar_cenarios":
                st.markdown(f"**Comparação de cenários** · `{consulta['entrada']}`")
            elif consulta["tool"] == "consultar_dados":
                st.markdown("**SQL nas vendas reais**")
                st.code(consulta["entrada"] or "(sem SQL)", language="sql")
            else:
                st.markdown(f"**Relatório do modelo** · {consulta['entrada']}")

            if consulta["erro"]:
                st.warning(consulta["erro"])
            elif isinstance(consulta["resultado"], Previsao):  # a cascata já está na mensagem
                mostrar_previsao(consulta["resultado"], f"shap_{indice}_{i}", com_grafico=False)
            elif isinstance(consulta["resultado"], Comparacao):
                comparacao = consulta["resultado"]
                st.markdown(
                    f"Diferença: **{dolar(comparacao.diferenca_usd, sinal=True)}** · mudou: "
                    + "; ".join(f"{k}: {v}" for k, v in comparacao.mudancas.items())
                )
                st.dataframe(tabela_variacoes(comparacao), hide_index=True, width="stretch")
                st.caption("As variações somam a diferença de preço. O resto ficou fixo.")
            elif consulta["tool"] == "consultar_dados":
                st.dataframe(consulta["resultado"], hide_index=True)
            else:
                st.json(consulta["retorno"], expanded=False)


titulo(
    "Valora",
    "Avaliação de imóveis com IA explicável. Descreva a casa como um comprador (área, quartos, "
    "banheiros, vagas, estado, andares e padrão do bairro): o agente chama um modelo de ML "
    "treinado com vendas reais e mostra, com SHAP, o que aumenta e o que diminui o preço.",
)
st.markdown(
    "<p style='text-align:center; font-size:0.85rem; opacity:0.75; margin-top:-0.5rem'>"
    f"Base de dados: <a href='{URL_KAGGLE}' target='_blank'>House Prices - Advanced Regression "
    "Techniques</a> (Kaggle, download gratuito): 1.460 vendas de casas em Ames, Iowa (EUA), de "
    "2006 a 2010, em US$.</p>",
    unsafe_allow_html=True,
)

if not os.getenv("GROQ_API_KEY"):  # só esta página precisa da chave
    st.error(
        "O chat precisa da `GROQ_API_KEY`. Rodando local: coloque no arquivo `.env`. No "
        'Streamlit Cloud: Settings → Secrets → `GROQ_API_KEY = "gsk_..."`. '
        "O simulador e a página do modelo funcionam sem ela."
    )
    nomes = st.session_state.get("_nomes_dos_segredos", [])  # só nomes, nunca os valores
    if nomes:
        st.caption(f"Segredos encontrados no deploy: {', '.join(nomes)}. Nenhum é a GROQ_API_KEY.")
    else:
        st.caption("Nenhum segredo no deploy: o campo Secrets está vazio ou não foi salvo.")
    st.stop()

config = carregar_config()
llm = config["modelo"]
try:
    with st.spinner("Carregando o modelo..."):
        agente = criar_agente(
            versao_da_gold(),
            (llm["nome"], llm["temperatura"], llm["max_passos"]),
            id_da_chave(os.environ["GROQ_API_KEY"]),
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
    st.markdown(f"**As {len(preditor.esquema)} características que o modelo usa**")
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
        mostrar_graficos(mensagem.get("consultas", []), indice)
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
            except AuthenticationError:  # chave inválida, incompleta ou revogada
                texto, consultas = explicar_chave_recusada(os.getenv("GROQ_API_KEY", "")), []
            except BadRequestError:  # o modelo errou os argumentos de uma ferramenta 2 vezes
                texto = "Não consegui montar a chamada da ferramenta. Pode reformular?"
                consultas = []
            except Exception as erro:  # falha de rede ou da API do Groq
                texto, consultas = f"Não foi possível falar com o modelo: {erro}", []
        st.markdown(texto)
        indice = len(st.session_state.mensagens) + 1
        mostrar_graficos(consultas, indice)
        mostrar_consultas(consultas, indice)

    st.session_state.mensagens += [
        {"role": "user", "content": pergunta},
        {"role": "assistant", "content": texto, "consultas": consultas},
    ]
