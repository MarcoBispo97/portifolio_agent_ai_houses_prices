"""Testes da validação do ``config.yaml``."""

import pytest
import yaml

from config import ARQUIVO_CONFIG, carregar_config


def test_config_atual_e_valido():
    config = carregar_config()
    assert {"modelo", "treino", "explicacao"} <= set(config)
    assert len(config["treino"]["entradas"]) == 7
    assert config["treino"]["modelo"]["nome"] == "CatBoost"


def test_valores_fora_da_faixa_aparecem_todos_na_mensagem(tmp_path):
    config = yaml.safe_load(ARQUIVO_CONFIG.read_text(encoding="utf-8"))
    config["modelo"]["temperatura"] = 5
    config["treino"]["folds_cv"] = 1
    config["treino"]["modelo"]["nome"] = "XGBoost"
    config["treino"]["entradas"] = ["GrLivArea", "GrLivArea"]
    config["explicacao"]["intervalo"] = [0.9, 0.1]
    arquivo = tmp_path / "config.yaml"
    arquivo.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ValueError) as erro:
        carregar_config(arquivo)
    for campo in ["temperatura", "folds_cv", "modelo.nome", "entradas", "intervalo"]:
        assert campo in str(erro.value)
