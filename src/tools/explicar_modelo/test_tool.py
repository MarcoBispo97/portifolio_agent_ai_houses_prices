"""Testes da tool ``explicar_modelo`` sobre os relatórios reais da gold."""

import json

import pytest

from config import PASTA_GOLD
from tools import Recursos
from tools.explicar_modelo import tool

pytestmark = pytest.mark.skipif(
    not (PASTA_GOLD / "metricas.json").exists(), reason="rode python src/treinar.py"
)


def test_resumo_tem_o_vencedor_o_erro_e_as_5_caracteristicas():
    _, texto = tool.executar({}, Recursos(None, None))
    resumo = json.loads(texto)
    comparacao = resumo["comparacao_modelos_cv"]
    assert resumo["melhor_modelo"] == comparacao[0]["modelo"]  # ordenado, melhor primeiro
    assert comparacao[0]["cv_rmse"] == min(linha["cv_rmse"] for linha in comparacao)
    assert len(resumo["caracteristicas_escolhidas"]) == 5
    assert len(resumo["selecao_forward"]) == 5
    assert 0 < resumo["teste_5_caracteristicas"]["rmsle"] < 0.25
