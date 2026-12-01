"""Tool ``explicar_modelo``: como o modelo foi escolhido e o que pesa no preço em geral.

Lê os relatórios que o ``src/treinar.py`` grava na camada gold: ablação das características
do comprador, métricas no teste e importância SHAP global, além dos padrões de bairro da
silver (PCA + K-Means do ``EDA/EDA_bairros.ipynb``). Perguntas sobre qual é o modelo recebem
só o que está em ``treino.modelo`` no ``config.yaml`` (nome e parâmetros).
"""

from __future__ import annotations

import json
import textwrap
from typing import TYPE_CHECKING

import pandas as pd
import yaml

from config import ARQUIVO_CONFIG, ARQUIVO_SILVER, PASTA_GOLD
from i18n import t
from ml.bairros import VARIAVEIS_PERFIL
from ml.features import CLASSES_BAIRRO, COLUNA_CLASSE_BAIRRO

if TYPE_CHECKING:
    from tools import Recursos

NOME = "explicar_modelo"
# Assunto da pergunta -> o que o chat mostra em gráfico junto da resposta.
ASSUNTOS = {
    "bairros": "como os bairros foram classificados (PCA + K-Means): clusters + SHAP global",
    "caracteristicas": "por que essas características e o que pesa no preço: SHAP + ablação",
    "modelos": "qual é o modelo e os parâmetros dele (só o config.yaml, sem gráfico)",
    "precisao": "quão preciso é o modelo: previsto x real nas casas de teste",
}
ASSUNTO_PADRAO = "caracteristicas"
SCHEMA = {
    "name": NOME,
    "description": "Fatos sobre o modelo de ML: qual é o modelo e os parâmetros dele (do "
    "config.yaml), quais características do comprador ele "
    "usa e quanto cada uma ajuda (ablação), como o padrão do bairro foi criado (PCA + "
    "clusters), o erro em casas nunca vistas no treino e a importância SHAP global (o que "
    "pesa no preço em geral). O app mostra um gráfico do assunto escolhido junto da resposta.",
    "parameters": {
        "type": "object",
        "properties": {
            "assunto": {
                "type": ["string", "null"],
                "enum": [*ASSUNTOS, None],
                "description": "Assunto da pergunta: "
                + "; ".join(f"{nome} = {texto}" for nome, texto in ASSUNTOS.items()),
            }
        },
    },
}
ERROS = (FileNotFoundError,)


def carregar_relatorios() -> dict:
    """Lê os relatórios de treino da camada gold.

    Returns:
        ``{"metricas", "ablacao", "importancia", "bairros"}``.

    Raises:
        FileNotFoundError: Se o modelo ainda não foi treinado.
    """
    return {
        "metricas": json.loads((PASTA_GOLD / "metricas.json").read_text(encoding="utf-8")),
        "ablacao": pd.read_csv(PASTA_GOLD / "ablacao_entradas.csv"),
        "importancia": pd.read_csv(PASTA_GOLD / "importancia_global.csv"),
        "bairros": pd.read_csv(ARQUIVO_SILVER.parent / "classes_bairro.csv"),
    }


def peso_do_padrao_do_bairro(importancia: pd.DataFrame) -> str:
    """Posição e efeito típico do padrão do bairro no SHAP global, já em texto.

    O LLM errava a posição lendo a lista; aqui ela vem calculada.

    Args:
        importancia: ``importancia_global.csv`` (mais importante primeiro).

    Returns:
        Ex.: ``"2ª característica que mais pesa no preço, de 7 (efeito típico de 10,7%)"``.
    """
    ordem = importancia.sort_values("shap_medio_abs", ascending=False).reset_index(drop=True)
    linha = ordem.index[ordem["feature"] == COLUNA_CLASSE_BAIRRO]
    if linha.empty:
        return "o padrão do bairro não está no modelo"
    posicao = int(linha[0])
    efeito = f"{ordem.loc[posicao, 'efeito_tipico_pct']:.1f}".replace(".", ",")
    return (
        f"{posicao + 1}ª característica que mais pesa no preço, de {len(ordem)} "
        f"(efeito típico de {efeito}%)"
    )


def assunto_de(args: dict) -> str:
    """O assunto pedido pelo LLM, ou o padrão quando falta ou é desconhecido.

    Args:
        args: Argumentos que o LLM enviou.

    Returns:
        Uma chave de ``ASSUNTOS``.
    """
    assunto = (args or {}).get("assunto")
    return assunto if assunto in ASSUNTOS else ASSUNTO_PADRAO


def entrada(args: dict) -> str:
    """Mostra de onde vêm os fatos e o assunto em "Ferramentas usadas".

    Args:
        args: Argumentos que o LLM enviou (``assunto``, opcional).

    Returns:
        Ex.: ``"relatórios de data/2_gold · assunto: bairros"``.
    """
    return t("ferramentas.relatorios", assunto=assunto_de(args))


def trecho_do_modelo() -> str:
    """O bloco ``treino.modelo`` do ``config.yaml`` como está no arquivo, com os comentários.

    Lido a cada pergunta, então mostra o arquivo atual.

    Returns:
        O texto a partir de ``modelo:``, sem o recuo de ``treino``.
    """
    linhas = ARQUIVO_CONFIG.read_text(encoding="utf-8").splitlines()
    inicio = next(i for i, linha in enumerate(linhas) if linha.startswith("  modelo:"))
    fim = next(
        (i for i in range(inicio + 1, len(linhas)) if not linhas[i].startswith("    ")),
        len(linhas),
    )
    return textwrap.dedent("\n".join(linhas[inicio:fim]))


def executar(args: dict, recursos: Recursos) -> tuple:
    """Resume os relatórios para o LLM.

    Args:
        args: ``assunto`` (opcional): escolhe o gráfico que o chat mostra; ``modelos``
            devolve só o modelo do ``config.yaml``.
        recursos: Não usado; existe para seguir o contrato das tools.

    Returns:
        ``(relatórios + assunto para a tela, JSON para o LLM)``.
    """
    relatorios = {**carregar_relatorios(), "assunto": assunto_de(args)}
    if relatorios["assunto"] == "modelos":  # qual é o modelo: só o config.yaml
        trecho = trecho_do_modelo()
        relatorios["config_modelo"] = trecho  # o chat mostra o trecho abaixo da resposta
        modelo = {"fonte": "src/config.yaml", **yaml.safe_load(trecho)["modelo"]}
        return relatorios, json.dumps(modelo, ensure_ascii=False)
    metricas, bairros = relatorios["metricas"], relatorios["bairros"]
    resumo = {
        "modelo": metricas["nome_modelo"],
        "metrica": "RMSE do log do preço = RMSLE do Kaggle; quanto menor, melhor",
        "casas": {"treino": metricas["n_treino"], "teste": metricas["n_teste"]},
        "caracteristicas_escolhidas": metricas["entradas"],
        "features_do_modelo": metricas["features"],
        "features_disponiveis": metricas["n_features_disponiveis"],
        "por_que_essas": "são o que um comprador sabe responder sobre a casa; o bairro entra "
        "como padrão (Popular, Médio, Alto padrão, Luxo) em vez dos 25 nomes",
        "ablacao_erro_sem_cada_uma": relatorios["ablacao"][["rotulo", "aumento_do_erro"]]
        .round(4)
        .to_dict("records"),
        "padrao_do_bairro": {
            "como": "perfil de cada bairro com as casas de treino -> PCA (a 1ª componente, "
            "PC1, resume o padrão do bairro numa escala só) -> K-Means com 4 grupos sobre PC1 "
            "e preço mediano",
            "variaveis_do_perfil": [rotulo for *_, rotulo in VARIAVEIS_PERFIL.values()],
            "peso_no_preco": peso_do_padrao_do_bairro(relatorios["importancia"]),
            "classes_do_mais_barato_ao_mais_caro": [
                {
                    "padrao": classe,
                    "preco_mediano_usd": round(grupo["preco_mediano"].median()),
                    "bairros": ", ".join(grupo["nome"]),
                }
                for classe in CLASSES_BAIRRO
                for grupo in [bairros[bairros["classe"] == classe]]
            ],
        },
        "teste_caracteristicas_do_comprador": metricas["teste"],
        "teste_todas_as_features": metricas["teste_todas_features"],
        "preco_base_usd": round(metricas["preco_base"]),
        "importancia_global": relatorios["importancia"][["rotulo", "efeito_tipico_pct"]].to_dict(
            "records"
        ),
    }
    return relatorios, json.dumps(resumo, ensure_ascii=False)
