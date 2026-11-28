"""Acesso somente leitura à tabela ``casas`` da camada silver (DuckDB em memória).

Três camadas impedem qualquer alteração:

1. o CSV só é lido, nunca escrito;
2. ``validar_sql`` aceita apenas uma consulta ``SELECT``/``WITH``;
3. a conexão DuckDB não acessa arquivos (``enable_external_access = false``) e a tabela é
   uma view sobre um DataFrame, que não aceita ``INSERT``/``UPDATE``/``DELETE``.
"""

import re
import threading

import duckdb
import pandas as pd

from config import ARQUIVO_SILVER
from ml.features import CLASSES_BAIRRO, COLUNA_CLASSE_BAIRRO, ler_silver
from tools.prever_preco.tool import carregar_esquema

TABELA = "casas"
COLUNAS_FIXAS = ["Id", "Neighborhood", "YearBuilt", "YrSold", "SalePrice"]
LIMITE_LINHAS = 50  # máximo de linhas devolvidas ao LLM por consulta

_COMANDOS_PROIBIDOS = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|truncate|copy|attach|detach|"
    r"export|import|install|load|pragma|set|reset|call|checkpoint|vacuum|use)\b",
    re.IGNORECASE,
)


class ConsultaNaoPermitida(ValueError):
    """A consulta não é uma leitura simples e foi bloqueada."""


def carregar_casas() -> pd.DataFrame:
    """Lê a tabela da silver só com as colunas que o agente de exemplo precisa.

    As 81 colunas no prompt custariam ~4.800 tokens por chamada e estourariam o limite
    gratuito do Groq (8.000 tokens por minuto). O agente vê as características do modelo
    (lidas da gold), o bairro, o preço e as datas, o que basta para comparáveis e médias.

    O padrão do bairro vira um ENUM do DuckDB em ordem de preço: ``ORDER BY NeighborhoodClass``
    lista de Popular a Luxo, e não em ordem alfabética.

    Returns:
        As casas limpas (uma linha por venda).
    """
    casas = ler_silver(ARQUIVO_SILVER)
    caracteristicas = [c for c in carregar_esquema() if c not in COLUNAS_FIXAS]
    casas = casas[["Id", *caracteristicas, "Neighborhood", "YearBuilt", "YrSold", "SalePrice"]]
    if COLUNA_CLASSE_BAIRRO in casas:
        casas = casas.assign(
            **{
                COLUNA_CLASSE_BAIRRO: pd.Categorical(
                    casas[COLUNA_CLASSE_BAIRRO], categories=CLASSES_BAIRRO, ordered=True
                )
            }
        )
    return casas


def validar_sql(sql: str) -> str:
    """Garante que o SQL é uma única consulta de leitura.

    Args:
        sql: Consulta gerada pelo LLM.

    Returns:
        A consulta sem ``;`` no final.

    Raises:
        ConsultaNaoPermitida: Se não for ``SELECT``/``WITH``, tiver mais de um comando ou
            usar um comando que altera dados ou acessa arquivos.
    """
    consulta = sql.strip().rstrip(";").strip()
    if not consulta:
        raise ConsultaNaoPermitida("Consulta vazia.")
    if ";" in consulta:
        raise ConsultaNaoPermitida("Envie apenas um comando por vez.")
    if not re.match(r"^(select|with)\b", consulta, re.IGNORECASE):
        raise ConsultaNaoPermitida("Apenas consultas SELECT são permitidas.")
    proibido = _COMANDOS_PROIBIDOS.search(consulta)
    if proibido:
        raise ConsultaNaoPermitida(f"Comando não permitido: {proibido.group(0).upper()}.")
    return consulta


class BancoSomenteLeitura:
    """DuckDB em memória com a tabela ``casas``, só para leitura.

    Args:
        casas: Tabela da silver (``carregar_casas()``).
    """

    def __init__(self, casas: pd.DataFrame):
        self.casas = casas
        self._con = duckdb.connect(":memory:", config={"enable_external_access": False})
        self._con.register(TABELA, casas)
        self._trava = threading.Lock()  # o Streamlit pode chamar de threads diferentes

    def esquema(self) -> str:
        """Colunas e tipos DuckDB da tabela, numa linha compacta para o prompt.

        Returns:
            Ex.: ``"casas (1458 linhas): Id BIGINT; MSSubClass VARCHAR; ..."``.
        """
        colunas = self._executar(f'DESCRIBE "{TABELA}"')
        descritas = "; ".join(
            f"{nome} {tipo}" for nome, tipo, *_ in colunas.itertuples(index=False)
        )
        return f"{TABELA} ({len(self.casas)} linhas): {descritas}"

    def consultar(self, sql: str) -> pd.DataFrame:
        """Executa uma consulta de leitura e devolve no máximo ``LIMITE_LINHAS`` linhas.

        Args:
            sql: ``SELECT`` sobre a tabela ``casas``.

        Returns:
            Resultado da consulta.

        Raises:
            ConsultaNaoPermitida: Se a consulta não for de leitura.
            duckdb.Error: Se o SQL tiver erro de sintaxe ou de coluna.
        """
        resultado = self._executar(f"SELECT * FROM ({validar_sql(sql)}) LIMIT {LIMITE_LINHAS}")
        categorias = resultado.select_dtypes("category").columns  # ENUM volta como texto
        return resultado.astype(dict.fromkeys(categorias, "object"))

    def _executar(self, sql: str) -> pd.DataFrame:
        """Executa SQL já validado com a trava.

        Args:
            sql: SQL a executar.

        Returns:
            Resultado como DataFrame.
        """
        with self._trava:
            return self._con.execute(sql).df()
