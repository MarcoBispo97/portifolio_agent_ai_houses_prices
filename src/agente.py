"""Agente da Valora: o LLM (Groq) escolhe entre as tools registradas em ``src/tools/``.

IA clássica + agente:

* ``prever_preco``: o modelo de ML treinado precifica a casa e o SHAP explica o preço;
* ``consultar_dados``: SQL somente leitura sobre as vendas reais (comparáveis, médias);
* ``explicar_modelo``: como o modelo foi escolhido, o erro dele e o que pesa no preço.

O LLM nunca inventa um preço: o número vem do modelo, e o "porquê" vem dos valores SHAP
que a tool devolve. O prompt do sistema fica em ``src/prompt.md``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from groq import BadRequestError, Groq

from config import CONFIG, PASTA_SRC
from i18n import PADRAO, TEXTOS, t
from tools import TOOLS, Recursos

MODELO_PADRAO = CONFIG["modelo"]["nome"]
TEMPERATURA = CONFIG["modelo"]["temperatura"]
MAX_PASSOS = CONFIG["modelo"]["max_passos"]

ARQUIVO_PROMPT = PASTA_SRC / "prompt.md"  # {esquema} é trocado pelas colunas da tabela casas
SCHEMAS = [{"type": "function", "function": tool.SCHEMA} for tool in TOOLS.values()]

# Quando os passos acabam, o modelo ainda responde (sem tools) com o que já encontrou
AVISO_LIMITE_DE_PASSOS = (
    "Você atingiu o limite de consultas desta pergunta. Responda agora, sem chamar "
    "ferramentas, usando só o que elas já trouxeram. Se não encontrou a informação, diga "
    "claramente; não invente."
)
SEM_RESPOSTA = "Não consegui chegar a uma resposta confiável dentro do limite de consultas."


@dataclass
class Resposta:
    """Resposta final do agente e as ferramentas que ele usou para chegar nela."""

    texto: str
    consultas: list[dict] = field(default_factory=list)


def explicar_limite(erro: Exception) -> str:
    """Explica, no idioma da tela, qual limite do plano gratuito do Groq estourou e quando voltar.

    A mensagem do Groq diz se o limite é por minuto ou por dia e o tempo de espera,
    ex.: ``"... tokens per day (TPD): Limit 200000 ... Please try again in 11m45.456s"``.

    Args:
        erro: Erro de limite (``RateLimitError``) devolvido pelo Groq.

    Returns:
        Mensagem curta para o usuário, com o tempo de espera quando o Groq informa.
    """
    texto = str(erro)
    espera = re.search(r"try again in ([\dhm.]+s)", texto)
    quando = (
        t("agente.tente_de_novo", espera=re.sub(r"\.\d+", "", espera.group(1))) if espera else ""
    )
    if "per day" in texto:
        return t("agente.limite_diario") + quando
    return t("agente.limite_minuto") + quando


TAMANHO_CHAVE_GROQ = 56  # "gsk_" + 52 caracteres


def explicar_chave_recusada(chave: str) -> str:
    """Explica por que o Groq recusou a chave, sem nunca mostrar a chave.

    Mostra só se ela começa com ``gsk_`` e quantos caracteres tem: basta para achar os erros
    comuns (texto de exemplo colado, chave pela metade, ``GROQ_API_KEY=`` dentro das aspas).

    Args:
        chave: A chave configurada.

    Returns:
        Mensagem para o chat.
    """
    prefixo = t("agente.chave_comeca" if chave.startswith("gsk_") else "agente.chave_nao_comeca")
    return t(
        "agente.chave_recusada", prefixo=prefixo, tamanho=len(chave), esperado=TAMANHO_CHAVE_GROQ
    )


class AgenteCasas:
    """Agente com tools somente leitura: previsão de ML + SHAP, SQL e relatórios do modelo.

    Args:
        recursos: Preditor (modelo de ML) e banco somente leitura usados pelas tools.
        cliente: Cliente da API do Groq.
        modelo: Nome do modelo no Groq (precisa suportar tool calling).
        temperatura: Temperatura do modelo (0 = menos variação).
        max_passos: Máximo de chamadas às tools por pergunta.
    """

    def __init__(
        self,
        recursos: Recursos,
        cliente: Groq,
        modelo: str = MODELO_PADRAO,
        temperatura: float = TEMPERATURA,
        max_passos: int = MAX_PASSOS,
    ):
        self.recursos = recursos
        self.cliente = cliente
        self.modelo = modelo
        self.temperatura = temperatura
        self.max_passos = max_passos
        prompt = ARQUIVO_PROMPT.read_text(encoding="utf-8")
        self.prompt_sistema = prompt.replace("{esquema}", recursos.banco.esquema())

    def responder(
        self, pergunta: str, historico: list[dict] | None = None, idioma: str = PADRAO
    ) -> Resposta:
        """Responde a pergunta usando as tools quantas vezes for preciso.

        Args:
            pergunta: Pergunta do usuário em linguagem natural.
            historico: Mensagens anteriores ``{"role", "content"}`` da conversa.
            idioma: Idioma da tela (``"pt"`` ou ``"en"``); fora do português, uma instrução
                extra pede a resposta nesse idioma.

        Returns:
            Texto da resposta e lista de ferramentas usadas.
        """
        instrucao = TEXTOS[idioma].get("agente.idioma")
        mensagens = [
            {"role": "system", "content": self.prompt_sistema},
            *([{"role": "system", "content": instrucao}] if instrucao else []),
            *(historico or []),
            {"role": "user", "content": pergunta},
        ]
        consultas: list[dict] = []

        for _ in range(self.max_passos):
            mensagem = self._chamar_modelo(mensagens)
            if not mensagem.tool_calls:
                return Resposta(mensagem.content or "", consultas)

            mensagens.append(
                {
                    "role": "assistant",
                    "content": mensagem.content or "",
                    "tool_calls": [
                        {
                            "id": chamada.id,
                            "type": "function",
                            "function": {
                                "name": chamada.function.name,
                                "arguments": chamada.function.arguments,
                            },
                        }
                        for chamada in mensagem.tool_calls
                    ],
                }
            )
            for chamada in mensagem.tool_calls:
                resultado = self._executar_tool(chamada.function.name, chamada.function.arguments)
                consultas.append(resultado)
                mensagens.append(
                    {"role": "tool", "tool_call_id": chamada.id, "content": resultado["retorno"]}
                )

        # Passos esgotados: o modelo responde com o que já encontrou, sem novas consultas
        mensagens.append({"role": "system", "content": AVISO_LIMITE_DE_PASSOS})
        mensagem = self._chamar_modelo(mensagens, usar_tools=False)
        return Resposta(mensagem.content or SEM_RESPOSTA, consultas)

    def _chamar_modelo(self, mensagens: list[dict], usar_tools: bool = True):
        """Chama o modelo; se o Groq recusar a chamada de ferramenta, tenta mais uma vez.

        O Groq confere os argumentos da tool contra o esquema e devolve erro 400
        (``tool_use_failed``) quando não batem. Na nova tentativa o modelo recebe o motivo
        da recusa para corrigir os argumentos.

        Args:
            mensagens: Conversa até agora (sistema, histórico, pergunta e resultados).
            usar_tools: ``False`` obriga o modelo a responder em texto (``tool_choice="none"``).

        Returns:
            Mensagem do modelo: texto da resposta ou pedidos de tool (``tool_calls``).

        Raises:
            BadRequestError: Se a segunda tentativa também for recusada.
        """
        for tentativa in range(2):
            try:
                return (
                    self.cliente.chat.completions.create(
                        model=self.modelo,
                        messages=mensagens,
                        tools=SCHEMAS,
                        tool_choice="auto" if usar_tools else "none",
                        temperature=self.temperatura,
                    )
                    .choices[0]
                    .message
                )
            except BadRequestError as erro:
                if "tool_use_failed" not in str(erro) or tentativa:
                    raise
                aviso = (
                    "Sua última chamada de ferramenta foi recusada por argumentos inválidos: "
                    f"{erro}. Chame a ferramenta de novo com argumentos válidos."
                )
                mensagens = [*mensagens, {"role": "system", "content": aviso}]

    def _executar_tool(self, nome: str, argumentos: str) -> dict:
        """Executa a tool pedida pelo LLM; erros esperados voltam como texto para ele.

        Args:
            nome: Nome da tool, como o LLM pediu.
            argumentos: Argumentos em JSON, como o LLM enviou.

        Returns:
            ``{"tool", "entrada", "resultado", "retorno", "erro"}``: ``resultado`` vai para a
            tela e ``retorno`` vai para o LLM.
        """
        tool = TOOLS.get(nome)
        if tool is None:
            erro = f"Ferramenta desconhecida: {nome}."
            return self._registro(nome, "", None, f"ERRO: {erro}", erro)
        entrada = ""
        try:
            args = json.loads(argumentos or "{}")  # JSON inválido é ValueError
            entrada = tool.entrada(args)
            resultado, retorno = tool.executar(args, self.recursos)
            return self._registro(nome, entrada, resultado, retorno)
        except (*tool.ERROS, ValueError) as erro:  # ValueError: campo ou JSON inválido
            return self._registro(nome, entrada, None, f"ERRO: {erro}", str(erro))

    @staticmethod
    def _registro(tool, entrada, resultado, retorno, erro=None) -> dict:
        """Monta o registro de uma chamada de tool (para a tela e para os testes).

        Args:
            tool: Nome da tool.
            entrada: O que a tool recebeu (campos da casa, SQL...).
            resultado: Resultado para a tela; ``None`` quando deu erro.
            retorno: Texto que volta para o LLM.
            erro: Mensagem de erro, quando houver.

        Returns:
            ``{"tool", "entrada", "resultado", "retorno", "erro"}``.
        """
        return {
            "tool": tool,
            "entrada": entrada,
            "resultado": resultado,
            "retorno": retorno,
            "erro": erro,
        }
