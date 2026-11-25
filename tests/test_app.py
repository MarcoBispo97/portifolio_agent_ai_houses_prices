"""Páginas do Streamlit rodando sem navegador e sem LLM: abrem sem erro."""

import pytest
from streamlit.testing.v1 import AppTest

from config import ARQUIVO_MODELO, PASTA_SRC

PAGINAS = PASTA_SRC / "paginas"
pytestmark = pytest.mark.skipif(not ARQUIVO_MODELO.exists(), reason="rode python src/treinar.py")


def abrir(pagina: str) -> AppTest:
    app = AppTest.from_file(str(PAGINAS / pagina), default_timeout=60)
    return app.run()


def test_simulador_mostra_5_campos_e_recalcula_ao_mudar():
    app = abrir("simulador.py")
    assert not app.exception
    assert len(app.number_input) + len(app.selectbox) == 5
    primeiro = next(m.value for m in app.markdown if "price-card" in m.value)

    app.number_input(key="sim_OverallQual").set_value(10).run()
    assert not app.exception
    segundo = next(m.value for m in app.markdown if "price-card" in m.value)
    assert primeiro != segundo


def test_pagina_do_modelo_abre_todas_as_abas():
    app = abrir("modelo.py")
    assert not app.exception
    assert len(app.metric) == 5
    assert app.metric[3].label == "R² em casas novas"


def test_assistente_pede_a_chave_quando_falta(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = abrir("assistente.py")
    assert not app.exception
    assert "GROQ_API_KEY" in app.error[0].value
