"""Tool ``prever_preco``: preço da casa pelo modelo de ML + explicação SHAP.

Os parâmetros são gerados a partir de ``data/2_gold/esquema_entradas.json``, gravado pelo
``src/treinar.py``: a tool pede exatamente as características que o modelo usa. Retreinar
com outras características atualiza a tool sozinho.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from config import PASTA_GOLD
from i18n import t
from ml.features import AJUDA_NOTAS, COLUNAS_QUALIDADE, significado

if TYPE_CHECKING:
    from tools import Recursos

NOME = "prever_preco"
ARQUIVO_ESQUEMA = PASTA_GOLD / "esquema_entradas.json"
ERROS = ()  # campo inválido gera ValueError, que o agente já devolve ao LLM


def carregar_esquema() -> dict:
    """Lê as características que o modelo aceita (vazio se ainda não foi treinado).

    Returns:
        ``{coluna: {"rotulo", "tipo", ...}}``.
    """
    if not ARQUIVO_ESQUEMA.exists():
        return {}
    return json.loads(ARQUIVO_ESQUEMA.read_text(encoding="utf-8"))


def parametro(coluna: str, spec: dict) -> dict:
    """JSON-schema de um campo, com faixa ou opções e o valor típico na descrição.

    Args:
        coluna: Nome da coluna, ex.: ``"NeighborhoodClass"``.
        spec: Item do ``esquema_entradas.json``.

    Returns:
        Parâmetro para o schema de tool calling.
    """
    if spec["tipo"] == "numero":  # "number" mesmo nos inteiros: o LLM pode mandar 2.5 banheiros
        return {
            "type": ["number", "null"],
            "description": f"{spec['rotulo']}. Faixa nos dados: {spec['min']:g} a "
            f"{spec['max']:g}. Típico: {spec['padrao']:g}.",
        }
    extras = spec.get("significados")
    if coluna in COLUNAS_QUALIDADE:
        sentido = AJUDA_NOTAS
    else:
        sentido = "; ".join(
            c if significado(coluna, c, extras) == c else f"{c}={significado(coluna, c, extras)}"
            for c in spec["opcoes"]
        )
    dica = (
        " Se o usuário disser o nome do bairro, use a opção que contém esse bairro."
        if extras
        else ""
    )
    return {
        "type": ["string", "null"],
        "enum": [*spec["opcoes"], None],
        "description": f"{spec['rotulo']}. Opções: {sentido}. Típico: {spec['padrao']}.{dica}",
    }


def montar_schema(esquema: dict) -> dict:
    """Schema de tool calling com um parâmetro opcional por característica.

    Args:
        esquema: Saída de ``carregar_esquema``.

    Returns:
        ``{"name", "description", "parameters"}``.
    """
    return {
        "name": NOME,
        "description": "Prevê o preço de venda (US$) de uma casa em Ames, Iowa, com o "
        "modelo de ML treinado e explica com SHAP: devolve o preço previsto, uma faixa "
        "provável, o preço base (casa típica) e a contribuição de cada característica em "
        "dólares e %. Todos os campos são opcionais: omita (ou null) o que o usuário não "
        "disse; esses campos recebem o valor típico das 25 vendas reais mais parecidas "
        "(listados em 'assumidos_de_casas_parecidas').",
        "parameters": {
            "type": "object",
            "properties": {c: parametro(c, spec) for c, spec in esquema.items()},
        },
    }


SCHEMA = montar_schema(carregar_esquema())


def entrada(args: dict) -> str:
    """Mostra os campos que o LLM preencheu em "Ferramentas usadas".

    Args:
        args: Argumentos que o LLM enviou.

    Returns:
        Ex.: ``"GrLivArea=167, NeighborhoodClass=Médio"`` ou ``"(casa típica)"``.
    """
    informados = [f"{k}={v}" for k, v in args.items() if v not in (None, "")]
    return ", ".join(informados) or t("previsao.casa_tipica")


def executar(args: dict, recursos: Recursos) -> tuple:
    """Prevê e explica o preço.

    Args:
        args: Campos da casa enviados pelo LLM.
        recursos: Preditor e banco do agente.

    Returns:
        ``(Previsao para o gráfico, JSON para o LLM)``.
    """
    previsao = recursos.preditor.prever(args)
    return previsao, json.dumps(previsao.para_llm(), ensure_ascii=False)
