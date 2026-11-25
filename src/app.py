"""Interface Streamlit da Valora: roteador das páginas.

Aqui fica só o que vale para todas as páginas (configuração, estilo glass e ``.env``).
Cada página é um script em ``src/paginas/``:

* ``assistente.py``: chat com o agente de IA (LLM + modelo de ML + SHAP);
* ``simulador.py``: as 5 características da casa num formulário, sem LLM;
* ``modelo.py``: EDA, comparação de modelos, seleção das características e teste.

Rodar a partir da raiz do projeto:
    streamlit run src/app.py
"""

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PASTA_SRC = Path(__file__).parent
ESTILO = PASTA_SRC / "assets" / "estilo.css"

load_dotenv(PASTA_SRC.parent / ".env", override=True)  # o .env vale mais que o terminal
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
