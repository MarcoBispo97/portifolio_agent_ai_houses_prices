"""Testes da tool ``explicar_modelo`` sobre os relatórios reais da gold."""

import json

import pytest

from config import PASTA_GOLD
from tools import Recursos
from tools.explicar_modelo import tool

pytestmark = pytest.mark.skipif(
    not (PASTA_GOLD / "metricas.json").exists(), reason="rode python src/treinar.py"
)


def test_resumo_tem_o_vencedor_o_erro_e_as_7_caracteristicas():
    _, texto = tool.executar({}, Recursos(None, None))
    resumo = json.loads(texto)
    comparacao = resumo["comparacao_modelos_cv"]
    assert resumo["melhor_modelo"] == comparacao[0]["modelo"]  # ordenado, melhor primeiro
    assert comparacao[0]["cv_rmse"] == min(linha["cv_rmse"] for linha in comparacao)
    assert len(resumo["caracteristicas_escolhidas"]) == 7
    assert len(resumo["ablacao_erro_sem_cada_uma"]) == 7
    assert 0 < resumo["teste_caracteristicas_do_comprador"]["rmsle"] < 0.25


def test_resumo_explica_o_padrao_do_bairro():
    _, texto = tool.executar({}, Recursos(None, None))
    padrao = json.loads(texto)["padrao_do_bairro"]
    assert "PCA" in padrao["como"] and "K-Means" in padrao["como"]
    assert set(padrao["classes"]) == {"Popular", "Médio", "Alto padrão", "Luxo"}
    assert "Northridge Heights" in padrao["classes"]["Luxo"]
