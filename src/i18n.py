"""Idioma da interface (português ou inglês): textos, números e dólares.

Os textos ficam em ``src/textos/pt.yaml`` e ``src/textos/en.yaml``; ``t("chave")`` devolve o
texto no idioma escolhido. O ``en.yaml`` também traduz o que aparece na tela e vem do código
em português: os rótulos das características (``rotulos``), os valores de categoria
(``valores``, ex.: "Luxo" -> "Luxury") e as variáveis do perfil dos bairros (``perfil``).
Os valores internos não mudam: o modelo continua recebendo "Luxo".

No app, o idioma é o do seletor da barra lateral (``st.session_state["lang"]``, ligado ao
``?lang=en`` da URL), então cada sessão tem o seu. Fora do app (treino, testes de unidade),
é o português, a não ser dentro de ``with usar_idioma("en"):``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import yaml

IDIOMAS = {"pt": "Português", "en": "English"}
PADRAO = "pt"
CHAVE_SESSAO = "lang"  # chave do seletor e parâmetro da URL (?lang=en)
PASTA_TEXTOS = Path(__file__).resolve().parent / "textos"
SEPARADORES = {"pt": ",.", "en": ".,"}  # decimal e milhar, no formato do Plotly
MOEDA = {"pt": "US$ ", "en": "$"}

_fora_do_app: ContextVar[str] = ContextVar("idioma", default=PADRAO)


def _achatar(arvore: dict, prefixo: str = "") -> dict[str, str | list[str]]:
    """``{"a": {"b": "x"}}`` -> ``{"a.b": "x"}``; listas ficam como listas.

    Args:
        arvore: YAML lido.
        prefixo: Caminho até aqui.

    Returns:
        Um texto (ou uma lista de textos) por chave com pontos.
    """
    planos = {}
    for chave, valor in arvore.items():
        caminho = f"{prefixo}{chave}"
        if isinstance(valor, dict):
            planos |= _achatar(valor, f"{caminho}.")
        elif isinstance(valor, list):
            planos[caminho] = [str(item) for item in valor]
        else:
            planos[caminho] = str(valor)
    return planos


def carregar_textos(codigo: str) -> dict[str, str | list[str]]:
    """Lê os textos de um idioma.

    Args:
        codigo: ``"pt"`` ou ``"en"``.

    Returns:
        ``{chave com pontos: texto}``.
    """
    arquivo = PASTA_TEXTOS / f"{codigo}.yaml"
    return _achatar(yaml.safe_load(arquivo.read_text(encoding="utf-8")) or {})


TEXTOS = {codigo: carregar_textos(codigo) for codigo in IDIOMAS}


def idioma() -> str:
    """O idioma atual: o da sessão no app, ou o português fora dele.

    Returns:
        ``"pt"`` ou ``"en"``.
    """
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is not None:
        import streamlit as st

        codigo = st.session_state.get(CHAVE_SESSAO, PADRAO)
        return codigo if codigo in IDIOMAS else PADRAO
    return _fora_do_app.get()


@contextmanager
def usar_idioma(codigo: str) -> Iterator[None]:
    """Troca o idioma fora do app (scripts e testes), só dentro do ``with``.

    Args:
        codigo: ``"pt"`` ou ``"en"``.

    Yields:
        Nada.
    """
    marca = _fora_do_app.set(codigo)
    try:
        yield
    finally:
        _fora_do_app.reset(marca)


def t(chave: str, **valores) -> str:
    """Texto da interface no idioma atual.

    Args:
        chave: Caminho no YAML, ex.: ``"simulador.titulo"``.
        **valores: Trocam os ``{nome}`` do texto.

    Returns:
        O texto; sem tradução, o do português (e, sem ele, a própria chave).
    """
    texto = TEXTOS[idioma()].get(chave) or TEXTOS[PADRAO].get(chave, chave)
    return texto.format(**valores) if valores else texto


def lista(chave: str) -> list[str]:
    """Lista de textos no idioma atual, ex.: as perguntas de exemplo.

    Args:
        chave: Caminho no YAML.

    Returns:
        Os textos; sem tradução, os do português.
    """
    return list(TEXTOS[idioma()].get(chave) or TEXTOS[PADRAO][chave])


def traducao(chave: str) -> str | None:
    """Tradução opcional (``rotulos``, ``valores``, ``perfil``...), só no idioma atual.

    Args:
        chave: Caminho no YAML, ex.: ``"valores.NeighborhoodClass.Luxo"``.

    Returns:
        O texto, ou ``None`` quando o idioma atual não traduz essa chave.
    """
    return TEXTOS[idioma()].get(chave)


def numero(valor: float, casas: int = 0) -> str:
    """Número com separadores do idioma: ``1.234,5`` ou ``1,234.5``.

    Args:
        valor: Número.
        casas: Casas decimais.

    Returns:
        Texto formatado.
    """
    texto = f"{valor:,.{casas}f}"
    if idioma() == "pt":
        texto = texto.replace(",", "X").replace(".", ",").replace("X", ".")
    return texto


def moeda() -> str:
    """Prefixo do dólar no idioma atual: ``"US$ "`` ou ``"$"``.

    Returns:
        O prefixo.
    """
    return MOEDA[idioma()]


def separadores() -> str:
    """Separadores de decimal e milhar para o ``layout.separators`` do Plotly.

    Returns:
        ``",."`` em português, ``".,"`` em inglês.
    """
    return SEPARADORES[idioma()]
