"""Testes da tool ``explicar_modelo`` sobre os relatórios reais da gold."""

import json

import pytest

from config import CONFIG, PASTA_GOLD
from tools import Recursos
from tools.explicar_modelo import tool

pytestmark = pytest.mark.skipif(
    not (PASTA_GOLD / "metricas.json").exists(), reason="rode python src/treinar.py"
)


def test_resumo_tem_o_modelo_o_erro_e_as_7_caracteristicas():
    _, texto = tool.executar({}, Recursos(None, None))
    resumo = json.loads(texto)
    assert resumo["modelo"] == "CatBoost"
    assert "comparacao_modelos_cv" not in resumo  # um modelo só, sem comparação
    assert len(resumo["caracteristicas_escolhidas"]) == 7
    assert len(resumo["ablacao_erro_sem_cada_uma"]) == 7
    assert 0 < resumo["teste_caracteristicas_do_comprador"]["rmsle"] < 0.25


def test_resumo_explica_o_padrao_do_bairro():
    _, texto = tool.executar({}, Recursos(None, None))
    padrao = json.loads(texto)["padrao_do_bairro"]
    assert "PCA" in padrao["como"] and "K-Means" in padrao["como"]
    classes = padrao["classes_do_mais_barato_ao_mais_caro"]
    assert [c["padrao"] for c in classes] == ["Popular", "Médio", "Alto padrão", "Luxo"]
    assert "Northridge Heights" in classes[-1]["bairros"]
    precos = [c["preco_mediano_usd"] for c in classes]
    assert precos == sorted(precos)
    assert "Quartos" not in padrao["variaveis_do_perfil"]  # o perfil não usa quartos
    assert len(padrao["variaveis_do_perfil"]) == 11
    assert padrao["peso_no_preco"].startswith("2ª característica que mais pesa no preço, de 7")


def test_assunto_escolhe_o_grafico_e_tem_padrao():
    relatorios, _ = tool.executar({"assunto": "bairros"}, Recursos(None, None))
    assert relatorios["assunto"] == "bairros"
    assert tool.executar({}, Recursos(None, None))[0]["assunto"] == "caracteristicas"
    assert tool.assunto_de({"assunto": "inventado"}) == "caracteristicas"
    assunto = tool.SCHEMA["parameters"]["properties"]["assunto"]
    assert assunto["enum"] == ["bairros", "caracteristicas", "modelos", "precisao", None]


def test_pergunta_sobre_o_modelo_devolve_so_o_config_yaml():
    relatorios, texto = tool.executar({"assunto": "modelos"}, Recursos(None, None))
    assert relatorios["assunto"] == "modelos"
    assert json.loads(texto) == {"fonte": "src/config.yaml", **CONFIG["treino"]["modelo"]}
    trecho = relatorios["config_modelo"]  # o que o chat mostra: o arquivo, com comentários
    assert trecho.startswith("modelo:") and "depth: 5" in trecho and "#" in trecho
    assert "entradas" not in trecho  # só o bloco do modelo
