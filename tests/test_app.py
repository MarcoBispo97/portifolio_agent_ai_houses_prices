"""Páginas do Streamlit rodando sem navegador e sem LLM: abrem sem erro."""

import json
import os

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


def test_chat_mostra_a_cascata_shap_na_propria_mensagem(monkeypatch):
    from ml.preditor import PreditorDePreco

    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")  # o cliente é criado, mas não é chamado
    preditor = PreditorDePreco.carregar()
    cenarios = [preditor.prever({"OverallQual": q, "GrLivArea": 2000}) for q in (5, 8)]
    consultas = [
        {"tool": "prever_preco", "entrada": "", "resultado": p, "retorno": "", "erro": None}
        for p in cenarios
    ]
    app = AppTest.from_file(str(PAGINAS / "assistente.py"), default_timeout=60)
    app.session_state["mensagens"] = [
        {"role": "user", "content": "Compare qualidade 5 e 8"},
        {"role": "assistant", "content": "Comparação:", "consultas": consultas},
    ]
    app.run()
    assert not app.exception
    graficos = app.get("plotly_chart")
    assert len(graficos) == 2  # uma cascata por cenário, na mensagem (e não no expander)
    assert all(g.proto.id.split("-")[-1].startswith("shap_chat_") for g in graficos)
    titulo = json.loads(graficos[1].proto.spec)["layout"]["title"]["text"]
    assert titulo.startswith("Cenário 2: US$ ")


def test_chat_mostra_antes_e_depois_de_uma_comparacao(monkeypatch):
    from ml.preditor import PreditorDePreco

    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")
    comparacao = PreditorDePreco.carregar().comparar(
        {"OverallQual": 8, "GrLivArea": 2000}, {"OverallQual": 5}
    )
    consulta = {
        "tool": "comparar_cenarios",
        "entrada": "",
        "resultado": comparacao,
        "retorno": "",
        "erro": None,
    }
    app = AppTest.from_file(str(PAGINAS / "assistente.py"), default_timeout=60)
    app.session_state["mensagens"] = [
        {"role": "user", "content": "E se a qualidade fosse 5?"},
        {"role": "assistant", "content": "Cai.", "consultas": [consulta]},
    ]
    app.run()
    assert not app.exception
    titulos = [json.loads(g.proto.spec)["layout"]["title"]["text"] for g in app.get("plotly_chart")]
    assert [t.split(":")[0] for t in titulos] == ["Antes", "Depois"]


def test_no_deploy_a_chave_vem_do_cofre_de_segredos(monkeypatch):
    """Sem .env (como no Streamlit Cloud), a chave vem do st.secrets e o chat abre."""
    import dotenv

    monkeypatch.setattr(dotenv, "dotenv_values", lambda *a, **k: {})  # finge que não há .env
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(str(PASTA_SRC / "app.py"), default_timeout=60)
    app.secrets["GROQ_API_KEY"] = "chave-do-cofre"
    app.run()
    assert not app.exception
    assert not app.error  # sem o aviso de chave faltando
    assert os.environ["GROQ_API_KEY"] == "chave-do-cofre"


def test_chave_editada_nos_secrets_substitui_a_antiga_sem_reiniciar(monkeypatch):
    """No Cloud o processo segue vivo: a chave antiga no ambiente não pode prender o app."""
    import dotenv

    monkeypatch.setattr(dotenv, "dotenv_values", lambda *a, **k: {})
    monkeypatch.setenv("GROQ_API_KEY", "gsk_sua_chave_aqui")  # valor da execução anterior
    app = AppTest.from_file(str(PASTA_SRC / "app.py"), default_timeout=60)
    app.secrets["GROQ_API_KEY"] = "chave-nova"
    app.run()
    assert not app.exception
    assert os.environ["GROQ_API_KEY"] == "chave-nova"


@pytest.mark.parametrize(
    "segredos",
    [
        {"groq_api_key": "chave-do-cofre"},  # minúsculas
        {"groq": {"GROQ_API_KEY": "chave-do-cofre"}},  # dentro de uma seção [groq]
    ],
)
def test_chave_colada_em_formato_comum_tambem_funciona(monkeypatch, segredos):
    import dotenv

    monkeypatch.setattr(dotenv, "dotenv_values", lambda *a, **k: {})
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(str(PASTA_SRC / "app.py"), default_timeout=60)
    for nome, valor in segredos.items():
        app.secrets[nome] = valor
    app.run()
    assert not app.exception
    assert not app.error
    assert os.environ["GROQ_API_KEY"] == "chave-do-cofre"


def test_sem_a_chave_o_aviso_lista_so_os_nomes_dos_segredos(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "dotenv_values", lambda *a, **k: {})
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = AppTest.from_file(str(PASTA_SRC / "app.py"), default_timeout=60)
    app.secrets["OUTRA_CHAVE"] = "valor-secreto"
    app.run()
    assert "GROQ_API_KEY" in app.error[0].value
    legenda = " ".join(c.value for c in app.caption)
    assert "OUTRA_CHAVE" in legenda
    assert "valor-secreto" not in legenda  # nunca mostra o valor


def test_assistente_pede_a_chave_quando_falta(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = abrir("assistente.py")
    assert not app.exception
    assert "GROQ_API_KEY" in app.error[0].value
