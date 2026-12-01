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


def test_simulador_mostra_7_campos_e_recalcula_ao_mudar():
    app = abrir("simulador.py")
    assert not app.exception
    assert len(app.number_input) + len(app.selectbox) == 7
    primeiro = next(m.value for m in app.markdown if "price-card" in m.value)

    app.selectbox(key="sim_NeighborhoodClass").set_value("Luxo").run()
    assert not app.exception
    segundo = next(m.value for m in app.markdown if "price-card" in m.value)
    assert primeiro != segundo


def test_pagina_do_modelo_abre_todas_as_abas():
    app = abrir("modelo.py")
    assert not app.exception
    assert app.metric[3].label == "R² em casas novas"
    assert "usada pelo modelo" in app.success[0].value  # aba do PCA começa na config do modelo


def test_pca_e_kmeans_interativos_recalculam_ao_mudar_os_controles():
    app = abrir("modelo.py")
    silhueta_do_modelo = next(m.value for m in app.metric if m.label == "Silhueta")

    app.slider(key="pca_k").set_value(3).run()
    assert not app.exception
    assert not app.success  # saiu da configuração do modelo
    assert next(m.value for m in app.metric if m.label == "Silhueta") != silhueta_do_modelo
    grupos = [list(tabela.value.index) for tabela in app.dataframe]
    assert ["Grupo 1", "Grupo 2", "Grupo 3"] in grupos

    app.radio(key="pca_espaco").set_value("so_preco").run()
    assert not app.exception
    app.multiselect(key="pca_variaveis").set_value(["qualidade"]).run()
    assert not app.exception  # 1 variável basta quando o cluster é só pelo preço


def test_quatro_grupos_de_outro_jeito_nao_recebem_os_nomes_do_modelo():
    """PC1 + PC2 com k = 4 dá outros grupos: chamá-los de "Luxo" enganaria quem explora."""
    app = abrir("modelo.py")
    app.radio(key="pca_espaco").set_value("pc1_pc2").run()
    assert not app.exception
    grupos = [list(tabela.value.index) for tabela in app.dataframe]
    assert ["Grupo 1", "Grupo 2", "Grupo 3", "Grupo 4"] in grupos
    assert not any("Luxo" in g for g in grupos)


def test_chat_mostra_a_cascata_shap_na_propria_mensagem(monkeypatch):
    from ml.preditor import PreditorDePreco

    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")  # o cliente é criado, mas não é chamado
    preditor = PreditorDePreco.carregar()
    cenarios = [
        preditor.prever({"GrLivArea": 2000, "NeighborhoodClass": c}) for c in ("Popular", "Luxo")
    ]
    consultas = [
        {"tool": "prever_preco", "entrada": "", "resultado": p, "retorno": "", "erro": None}
        for p in cenarios
    ]
    app = AppTest.from_file(str(PAGINAS / "assistente.py"), default_timeout=60)
    app.session_state["mensagens"] = [
        {"role": "user", "content": "Compare bairro popular e de luxo"},
        {"role": "assistant", "content": "Comparação:", "consultas": consultas},
    ]
    app.run()
    assert not app.exception
    graficos = app.get("plotly_chart")
    assert len(graficos) == 2  # uma cascata por cenário, na mensagem (e não no expander)
    assert all(g.proto.id.split("-")[-1].startswith("grafico_chat_") for g in graficos)
    titulo = json.loads(graficos[1].proto.spec)["layout"]["title"]["text"]
    assert titulo.startswith("Cenário 2: US$ ")


def test_chat_mostra_antes_e_depois_de_uma_comparacao(monkeypatch):
    from ml.preditor import PreditorDePreco

    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")
    comparacao = PreditorDePreco.carregar().comparar(
        {"GrLivArea": 2000, "NeighborhoodClass": "Luxo"}, {"NeighborhoodClass": "Popular"}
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
        {"role": "user", "content": "E se o bairro fosse popular?"},
        {"role": "assistant", "content": "Cai.", "consultas": [consulta]},
    ]
    app.run()
    assert not app.exception
    titulos = [json.loads(g.proto.spec)["layout"]["title"]["text"] for g in app.get("plotly_chart")]
    assert [t.split(":")[0] for t in titulos] == ["Antes", "Depois"]


def titulos_dos_graficos(app: AppTest) -> list[str]:
    return [json.loads(g.proto.spec)["layout"]["title"]["text"] for g in app.get("plotly_chart")]


def test_pergunta_sobre_os_bairros_mostra_clusters_e_shap_no_chat(monkeypatch):
    from tools.explicar_modelo import tool

    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")
    relatorios, _ = tool.executar({"assunto": "bairros"}, None)
    consulta = {"tool": "explicar_modelo", "entrada": "", "resultado": relatorios, "retorno": ""}
    app = AppTest.from_file(str(PAGINAS / "assistente.py"), default_timeout=60)
    app.session_state["mensagens"] = [
        {"role": "user", "content": "Como você classificou os bairros?"},
        {
            "role": "assistant",
            "content": "Com PCA + K-Means.",
            "consultas": [consulta | {"erro": None}],
        },
    ]
    app.run()
    assert not app.exception
    titulos = titulos_dos_graficos(app)
    assert titulos[0] == "Os 25 bairros agrupados pelo K-Means"
    assert titulos[1].startswith("O que pesa no preço")  # SHAP global


@pytest.mark.parametrize("assuntos", [["modelos"], ["modelos", "precisao"]])
def test_pergunta_sobre_o_modelo_mostra_o_config_yaml_e_previsto_vs_real(monkeypatch, assuntos):
    from tools.explicar_modelo import tool

    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")
    consultas = [
        {
            "tool": "explicar_modelo",
            "entrada": "",
            "resultado": tool.executar({"assunto": assunto}, None)[0],
            "retorno": "",
            "erro": None,
        }
        for assunto in assuntos
    ]
    app = AppTest.from_file(str(PAGINAS / "assistente.py"), default_timeout=60)
    app.session_state["mensagens"] = [
        {"role": "user", "content": "Qual modelo você usa e qual é a precisão dele?"},
        {"role": "assistant", "content": "CatBoost.", "consultas": consultas},
    ]
    app.run()
    assert not app.exception
    assert [c.value for c in app.code] == [consultas[0]["resultado"]["config_modelo"]]
    assert app.code[0].language == "yaml"
    assert titulos_dos_graficos(app) == [  # uma vez só, mesmo com modelos + precisao
        "Casas de teste (nunca vistas no treino): previsto vs real"
    ]


def test_resultado_do_sql_vira_grafico_de_barras_no_chat(monkeypatch):
    import pandas as pd

    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")
    tabela = pd.DataFrame(
        {"NeighborhoodClass": ["Luxo", "Popular", "Médio"], "mediana": [290_000, 120_000, 156_000]}
    )
    consulta = {"tool": "consultar_dados", "entrada": "SELECT ...", "resultado": tabela}
    app = AppTest.from_file(str(PAGINAS / "assistente.py"), default_timeout=60)
    app.session_state["mensagens"] = [
        {"role": "user", "content": "Preço mediano por padrão de bairro?"},
        {
            "role": "assistant",
            "content": "Veja.",
            "consultas": [consulta | {"retorno": "", "erro": None}],
        },
    ]
    app.run()
    assert not app.exception
    barras = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
    assert barras["y"] == ["Luxo", "Médio", "Popular"]  # de baixo para cima: Popular no topo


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


def abrir_em_ingles(pagina: str) -> AppTest:
    app = AppTest.from_file(str(PAGINAS / pagina), default_timeout=60)
    app.session_state["lang"] = "en"
    return app.run()


def test_simulador_em_ingles_traduz_campos_e_valores():
    app = abrir_em_ingles("simulador.py")
    assert not app.exception
    assert app.number_input[0].label == "Living area (m²)"
    padrao = app.selectbox(key="sim_NeighborhoodClass")
    assert padrao.label == "Neighborhood tier"
    assert padrao.options == ["Budget", "Mid-range", "Upscale", "Luxury"]
    assert any("Estimated sale price" in m.value for m in app.markdown)
    assert titulos_dos_graficos(app) == ["Why this price: SHAP contributions"]

    antes = next(m.value for m in app.markdown if "price-card" in m.value)
    padrao.select_index(3).run()  # "Luxury" na tela; o modelo recebe "Luxo"
    assert not app.exception
    assert next(m.value for m in app.markdown if "price-card" in m.value) != antes


def test_pagina_do_modelo_em_ingles():
    app = abrir_em_ingles("modelo.py")
    assert not app.exception
    assert app.metric[3].label == "R² on new houses"
    assert "used by the model" in app.success[0].value
    assert "Test houses (never seen in training): predicted vs actual" in titulos_dos_graficos(app)


def test_assistente_em_ingles_traduz_a_barra_lateral(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "chave-falsa")
    app = abrir_em_ingles("assistente.py")
    assert not app.exception
    assert app.sidebar.subheader[0].value == "Under the hood"
    assert app.sidebar.button[0].label.startswith("How much is a 180 m² house")


def test_roteador_tem_o_seletor_de_idioma_e_troca_a_interface():
    app = AppTest.from_file(str(PASTA_SRC / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.session_state["lang"] == "pt"  # padrão
    seletor = app.sidebar.get("button_group")
    assert len(seletor) == 1
