"""Testes do modelo treinado de verdade (camada gold): preço, fechamento do SHAP e validação."""

import numpy as np
import pytest

from config import ARQUIVO_MODELO
from ml.preditor import PreditorDePreco, inclinacao_secante

pytestmark = pytest.mark.skipif(not ARQUIVO_MODELO.exists(), reason="rode python src/treinar.py")

# O XGBoost calcula em float32, então o SHAP dele fecha com ~1e-5 do log do preço (centavos
# até cerca de um dólar); a parte linear é exata.
FECHAMENTO = 1e-4


@pytest.fixture(scope="module")
def preditor():
    return PreditorDePreco.carregar()


def test_modelo_usa_exatamente_5_caracteristicas_da_casa(preditor):
    assert len(preditor.esquema) == 5
    assert not {"SaleCondition", "SaleType", "YrSold", "MoSold"} & set(preditor.esquema)


def test_dolares_do_shap_somam_o_preco(preditor):
    previsao = preditor.prever({"OverallQual": 8, "GrLivArea": 2000})
    total = previsao.preco_base + sum(c["efeito_usd"] for c in previsao.contribuicoes)
    assert total == pytest.approx(previsao.preco, rel=FECHAMENTO)
    assert previsao.minimo < previsao.preco < previsao.maximo


def test_porcentagens_do_shap_multiplicam_ate_o_preco(preditor):
    previsao = preditor.prever({"OverallQual": 8})
    fator = np.prod([1 + c["efeito_pct"] / 100 for c in previsao.contribuicoes])
    assert previsao.preco_base * fator == pytest.approx(previsao.preco, rel=FECHAMENTO)


def test_mais_qualidade_e_area_aumentam_o_preco(preditor):
    pequena = preditor.prever({"OverallQual": 5, "GrLivArea": 1000}).preco
    grande = preditor.prever({"OverallQual": 9, "GrLivArea": 2500}).preco
    assert grande > pequena * 1.5


def test_campos_faltantes_vem_de_casas_parecidas(preditor):
    previsao = preditor.prever({"OverallQual": 7})
    assert "Qualidade geral (1-10)" in previsao.informados
    assert "Qualidade geral (1-10)" not in previsao.assumidos
    assert len(previsao.informados) + len(previsao.assumidos) == len(preditor.esquema)
    assert preditor.perfil_de_casas_parecidas({}) == preditor.tipicos


def test_casas_parecidas_seguem_o_bairro(preditor):
    rico = preditor.perfil_de_casas_parecidas({"Neighborhood": "NridgHt"})
    simples = preditor.perfil_de_casas_parecidas({"Neighborhood": "MeadowV"})
    assert rico["OverallQual"] > simples["OverallQual"]


def test_categoria_ignora_maiusculas_e_invalida_lista_as_opcoes(preditor):
    assert preditor.prever({"Neighborhood": "nridght"}).informados
    with pytest.raises(ValueError, match="NridgHt \\(Northridge Heights\\)"):
        preditor.prever({"Neighborhood": "Atlântida"})


def test_campo_desconhecido_e_valor_fora_da_faixa(preditor):
    with pytest.raises(ValueError, match="campo desconhecido 'Piscina'"):
        preditor.prever({"Piscina": 1})
    avisos = preditor.prever({"GrLivArea": 9000}).avisos
    assert any("fora da faixa do treino" in a for a in avisos)


def test_inclinacao_e_a_derivada_quando_nao_ha_distancia():
    assert inclinacao_secante(12.0, 12.0) == pytest.approx(np.exp(12.0))
