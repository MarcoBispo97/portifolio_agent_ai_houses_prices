"""Tool ``consultar_dados``: SQL somente leitura (DuckDB) sobre as vendas reais da silver."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb

from tools.consultar_dados.banco import LIMITE_LINHAS, ConsultaNaoPermitida

if TYPE_CHECKING:
    from tools import Recursos

NOME = "consultar_dados"
SCHEMA = {
    "name": NOME,
    "description": "Executa uma consulta SQL SELECT (DuckDB) na tabela `casas` (vendas "
    "reais em Ames, Iowa, 2006-2010; coluna SalePrice em US$) e devolve JSON com no máximo "
    f"{LIMITE_LINHAS} linhas. Use para fatos e comparáveis: médias, contagens, preço por "
    "bairro, casas parecidas.",
    "parameters": {
        "type": "object",
        "properties": {"sql": {"type": "string", "description": "Consulta SELECT em DuckDB."}},
        "required": ["sql"],
    },
}
ERROS = (ConsultaNaoPermitida, duckdb.Error)  # voltam como texto para o LLM corrigir o SQL


def entrada(args: dict) -> str:
    """Mostra o SQL pedido pelo LLM em "Ferramentas usadas".

    Args:
        args: Argumentos que o LLM enviou.

    Returns:
        O SQL.
    """
    return args.get("sql", "")


def executar(args: dict, recursos: Recursos) -> tuple:
    """Roda o SELECT no banco somente leitura.

    Args:
        args: ``{"sql"}`` enviado pelo LLM.
        recursos: Preditor e banco do agente.

    Returns:
        ``(DataFrame para a tela, JSON para o LLM)``.
    """
    df = recursos.banco.consultar(entrada(args))
    return df, df.to_json(orient="records", force_ascii=False)
