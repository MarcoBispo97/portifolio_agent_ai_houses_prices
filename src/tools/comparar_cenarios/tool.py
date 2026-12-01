"""Tool ``comparar_cenarios``: "e se...?" com a diferença calculada pelo código, não pelo LLM.

Comparar duas listas de contribuições de cabeça não é confiável para o LLM (ele dizia que
contribuições diferentes "ficaram iguais"). Aqui o Python calcula a diferença de preço e a
variação de cada contribuição SHAP, e o LLM só narra os números.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from i18n import t
from tools.prever_preco.tool import carregar_esquema, parametro

if TYPE_CHECKING:
    from tools import Recursos

NOME = "comparar_cenarios"
ERROS = ()  # campo inválido gera ValueError, que o agente já devolve ao LLM


def montar_schema(esquema: dict) -> dict:
    """Schema com o cenário de antes e as mudanças, cada um com as características do modelo.

    Args:
        esquema: Saída de ``carregar_esquema``.

    Returns:
        ``{"name", "description", "parameters"}``.
    """
    campos = {c: parametro(c, spec) for c, spec in esquema.items()}
    return {
        "name": NOME,
        "description": "Compara o preço de uma casa com ela mesma depois de mudanças "
        "('e se a qualidade fosse 5?'). Recebe o cenário de antes (os campos que o usuário "
        "já tinha informado na conversa) e só os campos que mudam. Tudo o que não muda fica "
        "fixo, inclusive os valores assumidos. Devolve os dois preços, a diferença em US$ e "
        "% e a variação de cada contribuição SHAP, já calculadas e somando a diferença.",
        "parameters": {
            "type": "object",
            "properties": {
                "antes": {
                    "type": "object",
                    "description": "Campos do cenário de antes.",
                    "properties": campos,
                },
                "mudancas": {
                    "type": "object",
                    "description": "Só os campos que mudam no novo cenário.",
                    "properties": campos,
                },
            },
            "required": ["antes", "mudancas"],
        },
    }


SCHEMA = montar_schema(carregar_esquema())


def entrada(args: dict) -> str:
    """Mostra o cenário de antes e as mudanças em "Ferramentas usadas".

    Args:
        args: Argumentos que o LLM enviou.

    Returns:
        Ex.: ``"GrLivArea=2000, NeighborhoodClass=Luxo → NeighborhoodClass=Popular"``.
    """

    def campos(valores: dict | None) -> str:
        informados = [f"{k}={v}" for k, v in (valores or {}).items() if v not in (None, "")]
        return ", ".join(informados) or t("previsao.casa_tipica")

    return f"{campos(args.get('antes'))} → {campos(args.get('mudancas'))}"


def executar(args: dict, recursos: Recursos) -> tuple:
    """Compara os dois cenários com o modelo.

    Args:
        args: ``{"antes", "mudancas"}`` enviados pelo LLM.
        recursos: Preditor e banco do agente.

    Returns:
        ``(Comparacao para os gráficos, JSON para o LLM)``.
    """
    comparacao = recursos.preditor.comparar(args.get("antes") or {}, args.get("mudancas") or {})
    return comparacao, json.dumps(comparacao.para_llm(), ensure_ascii=False)
