"""Preço de uma casa + o porquê: o modelo da camada gold e a explicação SHAP.

Do log para dólares
-------------------
O modelo prevê ``log1p(preço)`` e o SHAP divide esse valor: ``log_preço = base + soma(shap_i)``.
Cada contribuição aparece de dois jeitos:

* ``efeito_pct = exp(shap_i) - 1``: a característica multiplica o preço por ``1 + efeito_pct``
  (o preço é ``preço_base x produto(1 + efeito_pct)``, uma identidade exata);
* ``efeito_usd = shap_i x inclinação``, em que a inclinação é a secante de ``exp`` entre a
  base e a previsão. Os efeitos em dólares somam ``preço - preço_base``, então o gráfico
  cascata fecha no preço previsto.

O ``TreeExplainer`` fecha com a previsão do modelo a menos de ~1e-5 do log do preço
(centavos, no máximo cerca de um dólar numa casa de US$ 200 mil).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import ARQUIVO_MODELO, CONFIG
from i18n import numero, t
from ml.explicar import ExplicadorShap
from ml.features import criar_features, nome_do_valor, rotulo, significado

OUTRAS_FEATURES = "Outras features"
CASAS_PARECIDAS = 25  # vendas reais usadas para completar o que o usuário não informou
PESO_CATEGORIA = 2.0  # categoria diferente pesa como 2 desvios-padrão


class ModeloNaoTreinado(FileNotFoundError):
    """A camada gold ainda não tem modelo: rode ``python src/treinar.py``."""


@dataclass
class Previsao:
    """Preço previsto de uma casa e as contribuições SHAP que o explicam."""

    preco: float
    minimo: float
    maximo: float
    preco_base: float
    contribuicoes: list[dict]
    informados: dict
    assumidos: dict
    avisos: list[str] = field(default_factory=list)
    entradas: dict = field(default_factory=dict)  # valores brutos usados (informados + assumidos)

    def para_llm(self) -> dict:
        """Versão compacta e arredondada para o LLM (ele lê JSON, não o gráfico).

        Returns:
            Preço, faixa, base, contribuições em dólares e %, entradas e avisos.
        """
        return {
            "preco_previsto_usd": round(self.preco),
            "faixa_provavel_usd": [round(self.minimo), round(self.maximo)],
            "preco_base_usd": round(self.preco_base),
            "contribuicoes": [
                {
                    "caracteristica": c["rotulo"],
                    "valor": c["valor"],
                    "efeito_usd": round(c["efeito_usd"]),
                    "efeito_pct": round(c["efeito_pct"], 1),
                }
                for c in self.contribuicoes
            ],
            "informados_pelo_usuario": self.informados,
            "assumidos_de_casas_parecidas": self.assumidos,
            "avisos": self.avisos,
        }


@dataclass
class Comparacao:
    """Dois cenários da mesma casa ("e se...?") e o que mudou em cada contribuição SHAP."""

    antes: Previsao
    depois: Previsao
    mudancas: dict
    variacoes: list[dict]

    @property
    def diferenca_usd(self) -> float:
        """Preço depois menos preço antes."""
        return self.depois.preco - self.antes.preco

    def para_llm(self) -> dict:
        """Diferença de preço e variação de cada contribuição, já calculadas, para o LLM.

        Returns:
            Preços, diferença em US$ e %, o que mudou e as variações (maiores primeiro).
        """
        return {
            "preco_antes_usd": round(self.antes.preco),
            "preco_depois_usd": round(self.depois.preco),
            "diferenca_usd": round(self.diferenca_usd),
            "diferenca_pct": round(self.diferenca_usd / self.antes.preco * 100, 1),
            "mudancas": self.mudancas,
            "variacao_das_contribuicoes": [
                {
                    "caracteristica": v["rotulo"],
                    "antes_usd": round(v["antes_usd"]),
                    "depois_usd": round(v["depois_usd"]),
                    "variacao_usd": round(v["variacao_usd"]),
                }
                for v in self.variacoes
            ],
            "mantidos_fixos": {
                campo: valor
                for campo, valor in {**self.antes.informados, **self.antes.assumidos}.items()
                if campo not in self.mudancas
            },
            "avisos": self.depois.avisos,
        }


def inclinacao_secante(base: float, previsao: float) -> float:
    """Dólares por unidade de log entre a base e a previsão (secante de ``expm1``).

    Args:
        base: Base em log do preço.
        previsao: Previsão em log do preço.

    Returns:
        ``(expm1(previsao) - expm1(base)) / (previsao - base)``, ou a derivada
        ``exp(base)`` quando as duas são (quase) iguais.
    """
    distancia = previsao - base
    if abs(distancia) < 1e-9:
        return float(np.exp(base))
    return float((np.expm1(previsao) - np.expm1(base)) / distancia)


class PreditorDePreco:
    """Carrega o modelo da gold uma vez e precifica casas descritas por poucos campos.

    Args:
        pacote: Conteúdo de ``data/2_gold/modelo.joblib`` (gravado por ``src/treinar.py``).
        top_contribuicoes: Contribuições mostradas uma a uma; o resto é somado.
    """

    def __init__(self, pacote: dict, top_contribuicoes: int | None = None):
        self.pacote = pacote
        self.modelo = pacote["modelo"]
        self.nome_modelo = pacote["nome_modelo"]
        self.features = pacote["features"]
        self.esquema = pacote["esquema_entradas"]
        self.tipicos = pacote["tipicos"]
        self.referencia = pacote["referencia"]
        self.residuo_baixo, self.residuo_alto = pacote["quantis_residuos"]
        self.top = top_contribuicoes or CONFIG["explicacao"]["top_contribuicoes"]
        self.explicador = ExplicadorShap(self.modelo)

    @classmethod
    def carregar(cls, arquivo: Path = ARQUIVO_MODELO) -> PreditorDePreco:
        """Lê o modelo da camada gold.

        Args:
            arquivo: O ``modelo.joblib``.

        Returns:
            Preditor pronto.

        Raises:
            ModeloNaoTreinado: Se o arquivo não existir.
        """
        if not arquivo.exists():
            raise ModeloNaoTreinado(t("previsao.modelo_nao_treinado", arquivo=arquivo.name))
        return cls(joblib.load(arquivo))

    def validar(self, casa: dict) -> tuple[dict, list[str]]:
        """Confere os campos informados e converte para os tipos guardados.

        Valores vazios (``None``, ``""``) significam "não informado".

        Args:
            casa: ``{coluna: valor}``, ex.: ``{"GrLivArea": 167, "NeighborhoodClass": "Médio"}``.

        Returns:
            ``(entradas limpas, avisos)``; valores fora da faixa do treino só geram aviso,
            porque o modelo ainda responde (com menos confiança).

        Raises:
            ValueError: Campo desconhecido, número inválido ou categoria desconhecida. A
                mensagem lista o que é aceito, para o LLM corrigir a chamada.
        """
        limpas, avisos, erros = {}, [], []
        for coluna, valor in casa.items():
            if valor is None or valor == "":
                continue
            spec = self.esquema.get(coluna)
            if spec is None:
                erros.append(f"campo desconhecido '{coluna}' (aceitos: {', '.join(self.esquema)})")
                continue
            if spec["tipo"] == "numero":
                try:
                    valor_numerico = float(valor)
                except (TypeError, ValueError):
                    erros.append(f"{coluna} deve ser um número, veio {valor!r}")
                    continue
                if not spec["min"] <= valor_numerico <= spec["max"]:
                    avisos.append(
                        t(
                            "previsao.fora_da_faixa",
                            rotulo=rotulo(coluna),
                            valor=f"{valor_numerico:g}",
                            minimo=f"{spec['min']:g}",
                            maximo=f"{spec['max']:g}",
                        )
                    )
                limpas[coluna] = valor_numerico
            else:
                achado = {str(c).lower(): c for c in spec["opcoes"]}.get(str(valor).lower())
                if achado is None:
                    opcoes = ", ".join(
                        c
                        if significado(coluna, c, spec.get("significados")) == c
                        else f"{c} ({significado(coluna, c, spec.get('significados'))})"
                        for c in spec["opcoes"]
                    )
                    erros.append(f"{coluna}={valor!r} não é válido; use um destes: {opcoes}")
                    continue
                limpas[coluna] = achado
        if erros:
            raise ValueError("; ".join(erros))
        return limpas, avisos

    def perfil_de_casas_parecidas(self, informados: dict) -> dict:
        """Valores típicos das vendas reais mais parecidas com o que o usuário informou.

        Completar com a mediana geral descreveria casas impossíveis (ex.: qualidade 10 com
        porão de casa simples). Os campos que faltam vêm das ``CASAS_PARECIDAS`` vendas mais
        próximas: campos numéricos contam pela distância em desvios-padrão, e uma categoria
        diferente conta ``PESO_CATEGORIA`` desvios.

        Args:
            informados: Campos validados informados pelo usuário.

        Returns:
            ``{coluna: valor}`` para todas as colunas brutas.
        """
        if not informados:
            return dict(self.tipicos)
        referencia = self.referencia
        distancia = np.zeros(len(referencia))
        for coluna, valor in informados.items():
            valores = referencia[coluna]
            if pd.api.types.is_numeric_dtype(valores):
                distancia += ((valores.to_numpy(float) - valor) / (valores.std() or 1.0)) ** 2
            else:
                distancia += (valores.to_numpy() != valor) * PESO_CATEGORIA**2
        parecidas = referencia.iloc[np.argsort(distancia, kind="stable")[:CASAS_PARECIDAS]]

        perfil = {}
        for coluna in referencia.columns:
            valores = parecidas[coluna]
            if pd.api.types.is_numeric_dtype(valores):
                mediana = float(valores.median())
                inteiro = pd.api.types.is_integer_dtype(referencia[coluna])
                perfil[coluna] = float(round(mediana)) if inteiro else mediana
            else:
                perfil[coluna] = valores.mode()[0]
        perfil["YrSold"] = self.tipicos["YrSold"]  # preço "hoje": último ano dos dados
        return perfil

    def prever(self, casa: dict) -> Previsao:
        """Prevê o preço e explica com SHAP.

        Args:
            casa: Campos da casa; os que faltam vêm das vendas reais mais parecidas.

        Returns:
            Preço, faixa provável, base e contribuições (maiores primeiro).
        """
        informados, avisos = self.validar(casa)
        perfil = self.perfil_de_casas_parecidas(informados)
        linha = pd.DataFrame([{**perfil, **informados}])
        X = criar_features(linha)[self.features]

        log_preco = float(self.modelo.predict(X)[0])
        base, valores_shap = self.explicador.explicar(X)
        inclinacao = inclinacao_secante(base, log_preco)

        contribuicoes = []
        for feature, valor in valores_shap.iloc[0].items():
            mostrado = linha[feature].iloc[0] if feature in linha else X[feature].iloc[0]
            contribuicoes.append(
                {
                    "feature": feature,
                    "rotulo": rotulo(feature),
                    "valor": self._exibir(feature, mostrado),
                    "shap": float(valor),
                    "efeito_usd": float(valor) * inclinacao,
                    "efeito_pct": float(np.expm1(valor) * 100),
                }
            )
        contribuicoes.sort(key=lambda c: abs(c["shap"]), reverse=True)
        contribuicoes = self._agrupar_pequenas(contribuicoes, inclinacao)

        return Previsao(
            preco=float(np.expm1(log_preco)),
            minimo=float(np.expm1(log_preco + self.residuo_baixo)),
            maximo=float(np.expm1(log_preco + self.residuo_alto)),
            preco_base=float(np.expm1(base)),
            contribuicoes=contribuicoes,
            informados={rotulo(c): self._exibir(c, v) for c, v in informados.items()},
            assumidos={
                rotulo(c): self._exibir(c, perfil[c]) for c in self.esquema if c not in informados
            },
            avisos=avisos,
            entradas={c: informados.get(c, perfil[c]) for c in self.esquema},
        )

    def comparar(self, antes: dict, mudancas: dict) -> Comparacao:
        """Compara uma casa com ela mesma depois de mudanças ("e se a qualidade fosse 5?").

        Tudo o que não muda fica fixo, inclusive os campos assumidos no cenário de antes:
        sem isso, mudar a qualidade também trocaria as casas parecidas e o porão assumido, e
        a diferença misturaria dois efeitos. As variações em dólares somam exatamente a
        diferença de preço, porque cada cenário fecha na própria previsão.

        Args:
            antes: Campos do cenário de antes (os que faltam vêm de casas parecidas).
            mudancas: Só os campos que mudam.

        Returns:
            Os dois cenários, o que mudou e a variação de cada contribuição (maiores primeiro).

        Raises:
            ValueError: Se ``mudancas`` estiver vazio ou tiver campo inválido.
        """
        previsao_antes = self.prever(antes)
        novos, _ = self.validar(mudancas)
        if not novos:
            raise ValueError("informe em 'mudancas' pelo menos um campo que muda")
        previsao_depois = self.prever({**previsao_antes.entradas, **novos})

        valores_antes = {c["feature"]: c for c in previsao_antes.contribuicoes}
        valores_depois = {c["feature"]: c for c in previsao_depois.contribuicoes}
        variacoes = []
        for feature in dict.fromkeys([*valores_antes, *valores_depois]):
            a, d = valores_antes.get(feature), valores_depois.get(feature)
            antes_usd = a["efeito_usd"] if a else 0.0
            depois_usd = d["efeito_usd"] if d else 0.0
            variacoes.append(
                {
                    "feature": feature,
                    "rotulo": (a or d)["rotulo"],
                    "antes_usd": antes_usd,
                    "depois_usd": depois_usd,
                    "variacao_usd": depois_usd - antes_usd,
                }
            )
        variacoes.sort(key=lambda v: abs(v["variacao_usd"]), reverse=True)

        mudou = {
            rotulo(c): f"{self._exibir(c, previsao_antes.entradas[c])} → {self._exibir(c, v)}"
            for c, v in novos.items()
            if v != previsao_antes.entradas[c]
        }
        return Comparacao(previsao_antes, previsao_depois, mudou, variacoes)

    def _agrupar_pequenas(self, contribuicoes: list[dict], inclinacao: float) -> list[dict]:
        """Mantém as ``top`` maiores contribuições e soma o resto numa linha.

        Args:
            contribuicoes: Todas as contribuições, maiores primeiro.
            inclinacao: Dólares por unidade de log (veja ``inclinacao_secante``).

        Returns:
            No máximo ``top + 1`` contribuições.
        """
        if len(contribuicoes) <= self.top + 1:
            return contribuicoes
        cabeca, cauda = contribuicoes[: self.top], contribuicoes[self.top :]
        resto = sum(c["shap"] for c in cauda)
        cabeca.append(
            {
                "feature": OUTRAS_FEATURES,
                "rotulo": t("previsao.outras_features", n=len(cauda)),
                "valor": "",
                "shap": resto,
                "efeito_usd": resto * inclinacao,
                "efeito_pct": float(np.expm1(resto) * 100),
            }
        )
        return cabeca

    def _exibir(self, feature: str, valor) -> str:
        """Valor como o usuário lê, no idioma da tela: ``"NridgHt (Northridge Heights)"``...

        Args:
            feature: Nome da coluna.
            valor: Valor bruto ou calculado.

        Returns:
            Texto curto, ex.: ``"Luxo"`` (``"Luxury"`` em inglês), ``"1.250"``, ``"2,5"``.
        """
        if isinstance(valor, str):
            nome, sentido = nome_do_valor(feature, valor), significado(feature, valor)
            return nome if sentido == valor else f"{nome} ({sentido})"
        valor = float(valor)
        if valor.is_integer():
            if feature.startswith(("Year", "Yr")):
                return f"{int(valor)}"
            return numero(valor)
        return numero(valor, 1)
