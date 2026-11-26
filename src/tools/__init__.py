"""Registro das tools do agente: uma pasta por tool, todas com o mesmo contrato.

Cada ``tools/<nome>/tool.py`` define:

* ``NOME``: o nome que o LLM vê (igual ao nome da pasta);
* ``SCHEMA``: nome, descrição e parâmetros, no formato de tool calling do Groq;
* ``ERROS``: exceções esperadas, que voltam como texto para o LLM se corrigir;
* ``entrada(args)``: o que mostrar em "Ferramentas usadas" (campos da casa, SQL...);
* ``executar(args, recursos)``: roda a tool e devolve ``(resultado para a tela, texto
  para o LLM)``.

Para criar uma tool: copie uma pasta, ajuste o ``tool.py`` e acrescente o módulo em
``TOOLS`` abaixo. O ``agente.py`` não muda.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from tools.comparar_cenarios import tool as comparar_cenarios
from tools.consultar_dados import tool as consultar_dados
from tools.explicar_modelo import tool as explicar_modelo
from tools.prever_preco import tool as prever_preco

if TYPE_CHECKING:
    from ml.preditor import PreditorDePreco
    from tools.consultar_dados.banco import BancoSomenteLeitura


@dataclass
class Recursos:
    """O que as tools usam do agente: o preditor (modelo de ML) e o banco SQL."""

    preditor: PreditorDePreco
    banco: BancoSomenteLeitura


TOOLS = {t.NOME: t for t in [prever_preco, comparar_cenarios, consultar_dados, explicar_modelo]}
