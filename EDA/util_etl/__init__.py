"""Limpeza da tabela de casas de Ames, da camada bronze para a camada silver.

Mesmo padrão das classes de limpeza do projeto:

* trabalha numa cópia (o DataFrame da bronze nunca é alterado);
* todo método devolve ``self``, permitindo encadear as chamadas;
* toda mudança vai para um registro, para o notebook mostrar quantas linhas cada etapa tocou.
"""

from .constantes import (
    ALVO,
    AREAS_PES2,
    AUSENCIA_CATEGORICA,
    AUSENCIA_NUMERICA,
    CODIGOS_CATEGORICOS,
    COMPRIMENTOS_PES,
    ID,
)
from .limpeza import LimparCasas, limpar

__all__ = [
    "LimparCasas",
    "limpar",
    "ALVO",
    "AREAS_PES2",
    "AUSENCIA_CATEGORICA",
    "AUSENCIA_NUMERICA",
    "CODIGOS_CATEGORICOS",
    "COMPRIMENTOS_PES",
    "ID",
]
