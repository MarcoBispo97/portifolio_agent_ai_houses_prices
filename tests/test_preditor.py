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


def test_modelo_usa_as_7_caracteristicas_do_comprador(preditor):
    assert list(preditor.esquema) == [
        "GrLivArea",
        "BedroomAbvGr",
        "TotalBath",
        "GarageCars",
        "OverallCond",
        "Stories",
        "NeighborhoodClass",
    ]
    assert preditor.features == list(preditor.esquema)  # nenhuma feature escondida
    assert preditor.esquema["NeighborhoodClass"]["opcoes"] == [
        "Popular",
        "Médio",
        "Alto padrão",
        "Luxo",
    ]


def test_dolares_do_shap_somam_o_preco(preditor):
    previsao = preditor.prever({"GrLivArea": 2000, "NeighborhoodClass": "Luxo"})
    total = previsao.preco_base + sum(c["efeito_usd"] for c in previsao.contribuicoes)
    assert total == pytest.approx(previsao.preco, rel=FECHAMENTO)
    assert previsao.minimo < previsao.preco < previsao.maximo


def test_porcentagens_do_shap_multiplicam_ate_o_preco(preditor):
    previsao = preditor.prever({"TotalBath": 2.5})
    fator = np.prod([1 + c["efeito_pct"] / 100 for c in previsao.contribuicoes])
    assert previsao.preco_base * fator == pytest.approx(previsao.preco, rel=FECHAMENTO)


def test_area_e_padrao_do_bairro_aumentam_o_preco(preditor):
    pequena = preditor.prever({"GrLivArea": 1000, "NeighborhoodClass": "Popular"}).preco
    grande = preditor.prever({"GrLivArea": 2500, "NeighborhoodClass": "Luxo"}).preco
    assert grande > pequena * 1.5
    precos = [
        preditor.prever({"GrLivArea": 1800, "NeighborhoodClass": c}).preco
        for c in ["Popular", "Médio", "Alto padrão", "Luxo"]
    ]
    assert precos == sorted(precos)  # cada padrão de bairro vale mais que o anterior


def test_campos_faltantes_vem_de_casas_parecidas(preditor):
    previsao = preditor.prever({"GarageCars": 2})
    assert "Vagas na garagem" in previsao.informados
    assert "Vagas na garagem" not in previsao.assumidos
    assert len(previsao.informados) + len(previsao.assumidos) == len(preditor.esquema)
    assert preditor.perfil_de_casas_parecidas({}) == preditor.tipicos


def test_casas_parecidas_seguem_o_padrao_do_bairro(preditor):
    rico = preditor.perfil_de_casas_parecidas({"NeighborhoodClass": "Luxo"})
    simples = preditor.perfil_de_casas_parecidas({"NeighborhoodClass": "Popular"})
    assert rico["GrLivArea"] > simples["GrLivArea"]
    assert rico["GarageCars"] > simples["GarageCars"]


def test_categoria_ignora_maiusculas_e_invalida_lista_as_opcoes(preditor):
    assert preditor.prever({"NeighborhoodClass": "luxo"}).informados
    with pytest.raises(ValueError, match="Luxo \\(bairros .*Northridge Heights"):
        preditor.prever({"NeighborhoodClass": "Atlântida"})


def test_campo_desconhecido_e_valor_fora_da_faixa(preditor):
    with pytest.raises(ValueError, match="campo desconhecido 'Piscina'"):
        preditor.prever({"Piscina": 1})
    avisos = preditor.prever({"GrLivArea": 9000}).avisos
    assert any("fora da faixa do treino" in a for a in avisos)


def test_inclinacao_e_a_derivada_quando_nao_ha_distancia():
    assert inclinacao_secante(12.0, 12.0) == pytest.approx(np.exp(12.0))
