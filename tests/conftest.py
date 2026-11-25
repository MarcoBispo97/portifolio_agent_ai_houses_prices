"""Fixtures para testar o agente sem rede e sem gastar tokens.

``GroqFalso`` segue um roteiro: cada item é a próxima resposta do "modelo".

* ``"texto"``: resposta final, sem tools;
* ``[("prever_preco", {"GrLivArea": 1800})]``: o modelo pede essas tools;
* uma exceção: o Groq devolve esse erro (veja a fixture ``erro_do_groq``).

Uso num teste: ``agente, cliente = novo_agente(["resposta final"])``.
"""

import json
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from groq import BadRequestError

from agente import AgenteCasas
from ml.preditor import Previsao
from tools import Recursos
from tools.consultar_dados.banco import BancoSomenteLeitura


class GroqFalso:
    """Imita ``cliente.chat.completions.create`` e guarda o que o agente enviou."""

    def __init__(self, roteiro: list):
        self.roteiro = list(roteiro)
        self.chamadas: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.chamadas.append(kwargs)
        passo = self.roteiro.pop(0)
        if isinstance(passo, Exception):
            raise passo
        if isinstance(passo, str):
            mensagem = SimpleNamespace(content=passo, tool_calls=None)
        else:
            mensagem = SimpleNamespace(
                content="",
                tool_calls=[
                    SimpleNamespace(
                        id=f"chamada_{i}",
                        function=SimpleNamespace(
                            name=nome,
                            arguments=args if isinstance(args, str) else json.dumps(args),
                        ),
                    )
                    for i, (nome, args) in enumerate(passo)
                ],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=mensagem)])


class PreditorFalso:
    """Preditor que dá US$ 200.000 para qualquer casa e só aceita ``GrLivArea``."""

    nome_modelo = "modelo-falso"

    def prever(self, casa: dict) -> Previsao:
        desconhecidos = set(casa) - {"GrLivArea"}
        if desconhecidos:
            raise ValueError(f"campo desconhecido '{desconhecidos.pop()}'")
        return Previsao(
            preco=200_000.0,
            minimo=180_000.0,
            maximo=220_000.0,
            preco_base=160_000.0,
            contribuicoes=[
                {
                    "feature": "GrLivArea",
                    "rotulo": "Área útil acima do solo (pés²)",
                    "valor": "1.800",
                    "shap": 0.2,
                    "efeito_usd": 40_000.0,
                    "efeito_pct": 22.1,
                }
            ],
            informados={"Área útil acima do solo (pés²)": "1.800"},
            assumidos={},
        )


@pytest.fixture
def banco():
    """Banco pequeno, com 3 casas.

    Returns:
        Banco somente leitura com a tabela ``casas``.
    """
    casas = pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "Neighborhood": ["NAmes", "NAmes", "NridgHt"],
            "SalePrice": [100_000, 140_000, 300_000],
        }
    )
    return BancoSomenteLeitura(casas)


@pytest.fixture
def novo_agente(banco):
    """Cria um agente que conversa com o ``GroqFalso`` seguindo o roteiro dado.

    Args:
        banco: Fixture ``banco``.

    Returns:
        Função ``criar(roteiro, max_passos)`` que devolve ``(agente, cliente falso)``.
    """

    def criar(roteiro: list, max_passos: int = 5):
        cliente = GroqFalso(roteiro)
        recursos = Recursos(PreditorFalso(), banco)
        return AgenteCasas(recursos, cliente, "llm-falso", 0, max_passos), cliente

    return criar


@pytest.fixture
def erro_do_groq():
    """Cria um erro 400 igual ao que o Groq devolve (ex.: ``tool_use_failed``).

    Returns:
        Função ``criar(mensagem)`` que devolve o erro.
    """

    def criar(mensagem: str) -> BadRequestError:
        resposta = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com"))
        return BadRequestError(mensagem, response=resposta, body=None)

    return criar
