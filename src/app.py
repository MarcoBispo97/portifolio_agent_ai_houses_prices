"""Interface Streamlit da Valora: roteador das páginas.

Aqui fica só o que vale para todas as páginas (configuração, estilo glass, ``.env`` e o
seletor de idioma PT | EN, com os textos em ``src/textos/``).
Cada página é um script em ``src/paginas/``:

* ``assistente.py``: chat com o agente de IA (LLM + modelo de ML + SHAP);
* ``simulador.py``: as 7 características do comprador num formulário, sem LLM;
* ``modelo.py``: EDA, ablação, PCA + K-Means dos bairros, o modelo e o teste.

Rodar a partir da raiz do projeto:
    streamlit run src/app.py

A ``GROQ_API_KEY`` nunca fica no repositório: localmente vem do ``.env``; no deploy, do
cofre de segredos da plataforma (Streamlit Cloud: Settings > Secrets).
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from i18n import CHAVE_SESSAO, IDIOMAS, PADRAO, t

PASTA_SRC = Path(__file__).parent
ESTILO = PASTA_SRC / "assets" / "estilo.css"
SEGREDOS = ["GROQ_API_KEY"]


def ler_segredos() -> dict:
    """Todos os segredos do deploy num dicionário plano (seções viram ``seção.nome``).

    Returns:
        ``{nome: valor}``; vazio quando não há ``secrets.toml`` (ex.: rodando local).
    """
    try:
        itens = dict(st.secrets)
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return {}
    planos = {}
    for nome, valor in itens.items():
        if isinstance(valor, dict) or hasattr(valor, "items"):  # seção, ex.: [groq]
            planos |= {f"{nome}.{k}": v for k, v in dict(valor).items()}
        else:
            planos[nome] = valor
    return planos


def achar_segredo(segredos: dict, nome: str) -> str | None:
    """Acha a chave pelo nome, sem diferenciar maiúsculas e também dentro de seções.

    Aceita ``GROQ_API_KEY``, ``groq_api_key`` ou ``[groq] GROQ_API_KEY``: são erros comuns ao
    colar no painel, e falhar por isso só deixaria o chat parado.

    Args:
        segredos: Saída de ``ler_segredos``.
        nome: Nome procurado, ex.: ``"GROQ_API_KEY"``.

    Returns:
        O valor, ou ``None`` se não existir.
    """
    for chave, valor in segredos.items():
        if chave.split(".")[-1].strip().upper() == nome and str(valor).strip():
            return str(valor).strip()
    return None


def carregar_segredos() -> None:
    """Põe as chaves do ``.env`` (local) ou do ``st.secrets`` (deploy) no ambiente.

    Roda a cada execução: no Streamlit Cloud o processo continua vivo quando os Secrets são
    editados, então o valor novo do cofre tem que substituir o que já estava no ambiente.
    O ``.env`` local tem prioridade; sem ``.env`` nem segredos, a página do chat avisa.
    """
    do_env = {k: v for k, v in dotenv_values(PASTA_SRC.parent / ".env").items() if v}
    os.environ.update(do_env)  # o .env vale mais que o terminal
    segredos = ler_segredos()
    for nome in SEGREDOS:
        valor = None if nome in do_env else achar_segredo(segredos, nome)
        if valor:
            os.environ[nome] = valor
    st.session_state["_nomes_dos_segredos"] = sorted(segredos)  # só nomes, p/ diagnóstico


carregar_segredos()
# Idioma antes de qualquer texto: o valor fica em st.session_state["lang"] e na URL (?lang=en).
st.sidebar.segmented_control(
    t("app.idioma"),
    list(IDIOMAS),
    format_func=str.upper,
    default=PADRAO,
    required=True,
    key=CHAVE_SESSAO,
    bind="query-params",
)
st.set_page_config(page_title=t("app.titulo_aba"), page_icon="🏠", layout="wide")
st.markdown(f"<style>{ESTILO.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

pagina = st.navigation(
    [
        st.Page(
            PASTA_SRC / "paginas" / "assistente.py",
            title=t("app.paginas.assistente"),
            icon="💬",
            default=True,
        ),
        st.Page(
            PASTA_SRC / "paginas" / "simulador.py", title=t("app.paginas.simulador"), icon="🏠"
        ),
        st.Page(PASTA_SRC / "paginas" / "modelo.py", title=t("app.paginas.modelo"), icon="📊"),
    ]
)
pagina.run()
