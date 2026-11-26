"""Testes do loop do agente com o Groq falso: sem rede, sem tokens, em milissegundos."""

import json

import pytest
from groq import BadRequestError

from agente import (
    ARQUIVO_PROMPT,
    AVISO_LIMITE_DE_PASSOS,
    SCHEMAS,
    SEM_RESPOSTA,
    explicar_chave_recusada,
    explicar_limite,
)
from ml.preditor import Previsao
from tools import TOOLS


def test_cumprimento_responde_sem_tools(novo_agente):
    agente, _ = novo_agente(["Oi! Sou a Valora."])
    resposta = agente.responder("oi")
    assert resposta.texto == "Oi! Sou a Valora."
    assert resposta.consultas == []


def test_preco_vem_do_modelo_com_shap(novo_agente):
    roteiro = [[("prever_preco", {"GrLivArea": 1800})], "Cerca de US$ 200.000."]
    agente, cliente = novo_agente(roteiro)
    resposta = agente.responder("Quanto vale uma casa de 1.800 pés²?")

    consulta = resposta.consultas[0]
    assert consulta["erro"] is None
    assert isinstance(consulta["resultado"], Previsao)  # a tela recebe os dados da cascata
    enviado = json.loads(cliente.chamadas[1]["messages"][-1]["content"])
    assert enviado["preco_previsto_usd"] == 200_000
    assert enviado["contribuicoes"][0]["efeito_usd"] == 40_000


def test_campo_invalido_volta_para_o_llm_corrigir(novo_agente):
    roteiro = [
        [("prever_preco", {"Piscina": "sim"})],
        [("prever_preco", {"GrLivArea": 1800})],
        "Cerca de US$ 200.000.",
    ]
    agente, cliente = novo_agente(roteiro)
    resposta = agente.responder("preço com piscina?")
    assert "campo desconhecido" in resposta.consultas[0]["erro"]
    msgs_tool = [m for m in cliente.chamadas[-1]["messages"] if m["role"] == "tool"]
    assert msgs_tool[0]["content"].startswith("ERRO: campo desconhecido 'Piscina'")
    assert resposta.consultas[1]["erro"] is None


def test_llm_pede_drop_table_e_o_agente_bloqueia(novo_agente, banco):
    """Mesmo que o LLM peça, os dados não mudam."""
    roteiro = [[("consultar_dados", {"sql": "DROP TABLE casas"})], "Não posso alterar dados."]
    agente, _ = novo_agente(roteiro)
    resposta = agente.responder("apague as casas")
    assert resposta.consultas[0]["erro"] == "Apenas consultas SELECT são permitidas."
    assert len(banco.consultar("SELECT * FROM casas")) == 3


@pytest.mark.parametrize(
    ("nome", "argumentos", "trecho_do_erro"),
    [
        ("apagar_tudo", "{}", "Ferramenta desconhecida"),
        ("consultar_dados", "{sql: sem aspas", "Expecting"),  # JSON inválido do LLM
    ],
)
def test_erro_da_tool_volta_como_texto(novo_agente, nome, argumentos, trecho_do_erro):
    agente, _ = novo_agente([[(nome, argumentos)], "ok"])
    resposta = agente.responder("pergunta")
    assert trecho_do_erro in resposta.consultas[0]["erro"]
    assert resposta.texto == "ok"


def test_quando_os_passos_acabam_o_modelo_conclui_sem_tools(novo_agente):
    pedido = [("consultar_dados", {"sql": "SELECT 1"})]
    final = "Não encontrei isso nos dados."
    agente, cliente = novo_agente([pedido, pedido, final], max_passos=2)
    resposta = agente.responder("Quem construiu a casa?")
    assert resposta.texto == final
    assert len(resposta.consultas) == 2
    ultima = cliente.chamadas[-1]
    assert ultima["tool_choice"] == "none"
    assert ultima["messages"][-1] == {"role": "system", "content": AVISO_LIMITE_DE_PASSOS}


def test_sem_texto_na_resposta_final_usa_a_mensagem_padrao(novo_agente):
    agente, _ = novo_agente([[("consultar_dados", {"sql": "SELECT 1"})], ""], max_passos=1)
    assert agente.responder("pergunta").texto == SEM_RESPOSTA


def test_tenta_de_novo_quando_o_groq_recusa_a_tool(novo_agente, erro_do_groq):
    agente, cliente = novo_agente([erro_do_groq("tool_use_failed: GrLivArea"), "ok"])
    assert agente.responder("preço?").texto == "ok"
    assert "recusada" in cliente.chamadas[1]["messages"][-1]["content"]


def test_segunda_recusa_seguida_chega_ao_app(novo_agente, erro_do_groq):
    agente, _ = novo_agente([erro_do_groq("tool_use_failed"), erro_do_groq("tool_use_failed")])
    with pytest.raises(BadRequestError):
        agente.responder("preço?")


def test_prompt_recebe_o_esquema_da_tabela(novo_agente):
    agente, cliente = novo_agente(["ok"])
    agente.responder("oi")
    sistema = cliente.chamadas[0]["messages"][0]["content"]
    assert "casas (3 linhas): Id BIGINT; Neighborhood VARCHAR; SalePrice BIGINT" in sistema
    assert "{esquema}" not in sistema


def test_registro_das_tools_e_coerente():
    """Nome da pasta = nome da tool = nome no schema, e o prompt explica cada uma."""
    prompt = ARQUIVO_PROMPT.read_text(encoding="utf-8")
    for nome, tool in TOOLS.items():
        assert tool.__name__ == f"tools.{nome}.tool"
        assert tool.SCHEMA["name"] == nome
        assert f"`{nome}`" in prompt
    assert [s["function"]["name"] for s in SCHEMAS] == list(TOOLS)


def test_limite_do_groq_diz_quando_tentar_de_novo():
    erro = Exception("tokens per day (TPD): Limit 200000. Please try again in 11m45.456s")
    assert explicar_limite(erro) == (
        "Atingi o limite diário de uso gratuito do modelo. Tente de novo em 11m45s."
    )


def test_chave_recusada_explica_o_formato_sem_mostrar_a_chave():
    msg = explicar_chave_recusada("gsk_sua_chave_aqui")  # texto de exemplo colado
    assert "começa com `gsk_` e tem **18** caracteres" in msg
    assert "sua_chave_aqui" not in msg  # nunca mostra a chave
    assert "**não** começa" in explicar_chave_recusada("GROQ_API_KEY=gsk_abc")
