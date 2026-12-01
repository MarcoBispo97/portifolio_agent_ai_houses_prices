"""Lê o ``config.yaml``: LLM, treino e explicação.

Para mudar um valor, edite o ``src/config.yaml``; não é preciso mexer no código.
"""

from pathlib import Path

import yaml

PASTA_SRC = Path(__file__).resolve().parent
RAIZ = PASTA_SRC.parent  # raiz do projeto: data/, tests/, .env
ARQUIVO_CONFIG = PASTA_SRC / "config.yaml"
ARQUIVO_SILVER = RAIZ / "data" / "1_silver" / "casas.csv"
PASTA_GOLD = RAIZ / "data" / "2_gold"
ARQUIVO_MODELO = PASTA_GOLD / "modelo.joblib"


def carregar_config(arquivo: Path = ARQUIVO_CONFIG) -> dict:
    """Lê e confere o ``config.yaml``.

    Args:
        arquivo: Caminho do YAML (o padrão é ``src/config.yaml``; os testes usam outro).

    Returns:
        ``{"modelo": {...}, "treino": {...}, "explicacao": {...}}``.

    Raises:
        ValueError: Se algum valor estiver fora da faixa (todos os problemas numa mensagem).
    """
    with arquivo.open(encoding="utf-8") as entrada:
        config = yaml.safe_load(entrada)

    modelo, treino, explicacao = config["modelo"], config["treino"], config["explicacao"]
    erros = []
    if not 0 <= modelo["temperatura"] <= 2:
        erros.append("modelo.temperatura deve ficar entre 0 e 2")
    if modelo["max_passos"] < 1:
        erros.append("modelo.max_passos deve ser pelo menos 1")
    if modelo["mensagens_historico"] < 0:
        erros.append("modelo.mensagens_historico não pode ser negativo")
    if not 0 < treino["tamanho_teste"] < 0.5:
        erros.append("treino.tamanho_teste deve ficar entre 0 e 0,5")
    if treino["folds_cv"] < 2:
        erros.append("treino.folds_cv deve ser pelo menos 2")
    if treino["modelo"]["nome"] != "CatBoost":  # o projeto usa um modelo só
        erros.append("treino.modelo.nome deve ser CatBoost")
    entradas = treino["entradas"]
    if not entradas or len(set(entradas)) != len(entradas):
        erros.append("treino.entradas deve ter pelo menos uma coluna, sem repetir")
    if explicacao["top_contribuicoes"] < 1:
        erros.append("explicacao.top_contribuicoes deve ser pelo menos 1")
    baixo, alto = explicacao["intervalo"]
    if not 0 < baixo < alto < 1:
        erros.append("explicacao.intervalo deve ter dois quantis com 0 < baixo < alto < 1")
    if erros:
        raise ValueError(f"Erro no {arquivo.name}: " + "; ".join(erros))
    return config


CONFIG = carregar_config()
