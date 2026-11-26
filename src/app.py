"""Interface Streamlit da Valora: roteador das páginas.

Aqui fica só o que vale para todas as páginas (configuração, estilo glass e ``.env``).
Cada página é um script em ``src/paginas/``:

* ``assistente.py``: chat com o agente de IA (LLM + modelo de ML + SHAP);
* ``simulador.py``: as 5 características da casa num formulário, sem LLM;
* ``modelo.py``: EDA, comparação de modelos, seleção das características e teste.

Rodar a partir da raiz do projeto:
    streamlit run src/app.py

A ``GROQ_API_KEY`` nunca fica no repositório: localmente vem do ``.env``; no deploy, do
cofre de segredos da plataforma (Streamlit Cloud: Settings > Secrets).
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PASTA_SRC = Path(__file__).parent
ESTILO = PASTA_SRC / "assets" / "estilo.css"
SEGREDOS = ["GROQ_API_KEY"]


def carregar_segredos() -> None:
    """Põe as chaves do ``st.secrets`` (deploy) nas variáveis de ambiente, se existirem.

    O ``.env`` local tem prioridade; sem ``.env`` nem segredos, a página do chat avisa.
    """
    load_dotenv(PASTA_SRC.parent / ".env", override=True)  # o .env vale mais que o terminal
    for nome in SEGREDOS:
        if os.getenv(nome):
            continue
        try:
            os.environ[nome] = st.secrets[nome]
        except (KeyError, FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
            pass  # sem secrets.toml (ex.: rodando local sem .env)


carregar_segredos()
st.set_page_config(page_title="Valora · avaliação de imóveis com IA", page_icon="🏠", layout="wide")
st.markdown(f"<style>{ESTILO.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

pagina = st.navigation(
    [
        st.Page(
            PASTA_SRC / "paginas" / "assistente.py", title="Assistente", icon="💬", default=True
        ),
        st.Page(PASTA_SRC / "paginas" / "simulador.py", title="Simulador de preço", icon="🏠"),
        st.Page(PASTA_SRC / "paginas" / "modelo.py", title="Modelo e EDA", icon="📊"),
    ]
)
pagina.run()
