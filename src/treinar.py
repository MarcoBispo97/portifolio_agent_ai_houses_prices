"""Pipeline de treino (silver -> gold): o modelo do ``config.yaml`` e as entradas do comprador.

As entradas são o que um comprador olha primeiro e sabe responder: área útil, quartos,
banheiros, vagas na garagem, estado de conservação, andares e padrão do bairro
(``treino.entradas`` no ``config.yaml``). O modelo é um só, também no ``config.yaml``
(``treino.modelo``: nome e parâmetros), sem comparação nem blend. Etapas, todas na parte de
treino (a de teste só é usada na etapa 3):

1. validação cruzada do modelo com as características (RMSE do log = RMSLE);
2. ablação: o erro de CV sem cada característica, para mostrar quanto cada uma acrescenta;
3. mede o erro final uma única vez nas casas de teste, nunca vistas (e, como referência, o
   mesmo modelo com TODAS as features, para saber quanto se perde pedindo poucas informações);
4. retreina com todas as casas e salva o modelo e os relatórios em ``data/2_gold``.

Rodar a partir da raiz do projeto:
    python src/treinar.py
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

from config import ARQUIVO_MODELO, ARQUIVO_SILVER, CONFIG, PASTA_GOLD
from ml.explicar import ExplicadorShap
from ml.features import (
    ALVO,
    COLUNA_CLASSE_BAIRRO,
    ESCALAS_ORDINAIS,
    ID,
    criar_features,
    features_das_entradas,
    ler_silver,
    rotulo,
    significado,
)
from ml.modelos import criar_modelo

warnings.filterwarnings("ignore", category=UserWarning)

TREINO = CONFIG["treino"]
SEMENTE = TREINO["semente"]
NOME_MODELO = TREINO["modelo"]["nome"]
PARAMETROS = TREINO["modelo"].get("parametros") or {}
ENTRADAS = TREINO["entradas"]
BAIRRO = "Neighborhood"


def novo_modelo(X: pd.DataFrame):
    """O modelo do ``config.yaml``, não treinado, para as colunas de ``X``.

    Args:
        X: Tabela de features.

    Returns:
        Pipeline não treinado.
    """
    return criar_modelo(X, PARAMETROS, SEMENTE)


def rmse(y_real, y_previsto) -> float:
    """Raiz do erro quadrático médio.

    Args:
        y_real: Valores reais.
        y_previsto: Valores previstos.

    Returns:
        RMSE.
    """
    return float(np.sqrt(np.mean((np.asarray(y_real) - np.asarray(y_previsto)) ** 2)))


def erros_cv(X: pd.DataFrame, y: pd.Series, folds: KFold) -> np.ndarray:
    """RMSE de cada fold, com cada casa prevista por um modelo que não a viu.

    Args:
        X: Features de treino.
        y: ``log1p(SalePrice)`` real.
        folds: Divisor da validação cruzada.

    Returns:
        Um RMSE por fold.
    """
    oof = cross_val_predict(novo_modelo(X), X, y, cv=folds)
    return np.array([rmse(y.iloc[teste], oof[teste]) for _, teste in folds.split(y)])


def _erro_cv(X: pd.DataFrame, y: pd.Series, folds: KFold, entradas: list[str]) -> float:
    """Erro de CV do modelo usando só as features que as entradas permitem calcular.

    Args:
        X: Features de treino (todas).
        y: Alvo de treino.
        folds: Divisor da validação cruzada.
        entradas: Colunas brutas informadas pelo usuário.

    Returns:
        RMSLE médio dos folds.
    """
    return float(erros_cv(X[features_das_entradas(entradas)], y, folds).mean())


def ablacao(
    X: pd.DataFrame, y: pd.Series, folds: KFold, entradas: list[str], erro_com_todas: float
) -> pd.DataFrame:
    """Quanto o erro de CV sobe quando cada entrada sai (as outras ficam).

    Mede o que cada característica acrescenta **além** das outras: uma que repete informação
    de outra (ex.: quartos e área útil) acrescenta pouco, mesmo sendo importante sozinha.

    Args:
        X: Features de treino (todas).
        y: Alvo de treino.
        folds: Divisor da validação cruzada.
        entradas: As características do comprador.
        erro_com_todas: CV RMSLE do modelo com todas as entradas.

    Returns:
        Uma linha por entrada (caracteristica, rotulo, cv_rmse_sem, aumento_do_erro), a que
        mais faz falta primeiro.
    """
    erros = Parallel(n_jobs=4)(
        delayed(_erro_cv)(X, y, folds, [e for e in entradas if e != c]) for c in entradas
    )
    tabela = pd.DataFrame(
        {
            "caracteristica": entradas,
            "rotulo": [rotulo(c) for c in entradas],
            "cv_rmse_sem": erros,
            "aumento_do_erro": np.array(erros) - erro_com_todas,
        }
    ).sort_values("aumento_do_erro", ascending=False)
    for linha in tabela.itertuples():
        print(
            f"  sem {linha.caracteristica:13s} CV RMSLE {linha.cv_rmse_sem:.4f} "
            f"(+{linha.aumento_do_erro:.4f})"
        )
    return tabela.reset_index(drop=True)


def metricas_de_preco(y_log: pd.Series, previsto_log: np.ndarray) -> dict:
    """Métricas no teste, em log e em dólares.

    Args:
        y_log: ``log1p(SalePrice)`` real.
        previsto_log: ``log1p(SalePrice)`` previsto.

    Returns:
        ``{"rmsle", "rmse_usd", "mae_usd", "mape", "r2"}``.
    """
    y, previsto = np.expm1(y_log), np.expm1(previsto_log)
    return {
        "rmsle": rmse(y_log, previsto_log),
        "rmse_usd": rmse(y, previsto),
        "mae_usd": float(mean_absolute_error(y, previsto)),
        "mape": float(mean_absolute_percentage_error(y, previsto)),
        "r2": float(r2_score(y, previsto)),
    }


def esquema_das_entradas(silver: pd.DataFrame, entradas: list[str]) -> dict:
    """Descreve cada entrada: tipo, faixa ou opções e valor típico.

    Args:
        silver: Casas limpas.
        entradas: As características do comprador.

    Returns:
        ``{coluna: {"rotulo", "tipo", ...}}``, usado pelo schema da tool e pelo simulador.
    """
    esquema = {}
    for coluna in entradas:
        valores = silver[coluna]
        if pd.api.types.is_numeric_dtype(valores):
            esquema[coluna] = {
                "rotulo": rotulo(coluna),
                "tipo": "numero",
                "inteiro": bool(pd.api.types.is_integer_dtype(valores)),
                "min": float(valores.min()),
                "max": float(valores.max()),
                "padrao": float(valores.median()),
            }
        else:
            contagem = valores.value_counts()
            opcoes = contagem.index.tolist()
            if coluna in ESCALAS_ORDINAIS:  # escala: da pior para a melhor, não por frequência
                opcoes = sorted(opcoes, key=ESCALAS_ORDINAIS[coluna].get)
            esquema[coluna] = {
                "rotulo": rotulo(coluna),
                "tipo": "categoria",
                "opcoes": opcoes,
                "padrao": contagem.index[0],
            }
            if coluna == COLUNA_CLASSE_BAIRRO:  # quais bairros formam cada padrão
                esquema[coluna]["significados"] = {
                    classe: "bairros "
                    + ", ".join(sorted(significado(BAIRRO, b) for b in grupo[BAIRRO].unique()))
                    for classe, grupo in silver.groupby(coluna)
                }
    return esquema


def valores_tipicos(silver: pd.DataFrame) -> dict:
    """Valor típico de cada coluna bruta (mediana ou mais frequente).

    Args:
        silver: Casas limpas.

    Returns:
        ``{coluna: valor}`` para todas as colunas, menos id e alvo.
    """
    tipicos = {}
    for coluna in silver.columns.drop([ID, ALVO]):
        valores = silver[coluna]
        if pd.api.types.is_numeric_dtype(valores):
            tipicos[coluna] = float(valores.median())
        else:
            tipicos[coluna] = valores.mode()[0]
    tipicos["YrSold"] = float(silver["YrSold"].max())  # preço "hoje": último ano dos dados
    return tipicos


def main() -> None:
    """Roda o treino completo e grava a camada gold."""
    inicio = time.perf_counter()
    silver = ler_silver(ARQUIVO_SILVER)
    faltando = [c for c in ENTRADAS if c not in silver]
    if faltando:
        raise SystemExit(
            f"A silver não tem {faltando}: rode EDA/EDA_casas.ipynb e depois EDA/EDA_bairros.ipynb."
        )
    entradas = list(ENTRADAS)
    features = features_das_entradas(entradas)
    X_todas, y_todas = criar_features(silver), np.log1p(silver[ALVO])
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X_todas, y_todas, test_size=TREINO["tamanho_teste"], random_state=SEMENTE
    )
    folds = KFold(TREINO["folds_cv"], shuffle=True, random_state=SEMENTE)
    print(
        f"{len(X_treino)} casas para treino, {len(X_teste)} para teste, {X_todas.shape[1]} features"
    )

    print(f"\n1. Validação cruzada do {NOME_MODELO} {PARAMETROS} com {features}")
    erros = erros_cv(X_treino[features], y_treino, folds)
    print(f"  CV RMSLE {erros.mean():.4f} ± {erros.std():.4f}")

    print("\n2. Ablação: o erro sem cada característica")
    tabela_ablacao = ablacao(X_treino, y_treino, folds, entradas, erros.mean())

    print("\n3. Medindo nas casas de teste (nunca vistas)")
    modelo_teste = novo_modelo(X_treino[features]).fit(X_treino[features], y_treino)
    previsto = modelo_teste.predict(X_teste[features])
    metricas = metricas_de_preco(y_teste, previsto)
    referencia = novo_modelo(X_treino).fit(X_treino, y_treino)  # mesmo modelo, todas as features
    metricas_todas = metricas_de_preco(y_teste, referencia.predict(X_teste))
    residuos = y_teste - previsto
    baixo, alto = CONFIG["explicacao"]["intervalo"]
    print(f"  {len(entradas)} características: {metricas}")
    print(f"  todas as features:  {metricas_todas}")

    print("\n4. Retreinando com todas as casas e salvando a camada gold")
    modelo = novo_modelo(X_todas[features]).fit(X_todas[features], y_todas)
    base, shap_todas = ExplicadorShap(modelo).explicar(X_todas[features])

    PASTA_GOLD.mkdir(parents=True, exist_ok=True)
    for antigo in PASTA_GOLD.glob("*"):  # a gold é sempre recriada inteira
        antigo.unlink()
    pacote = {
        "modelo": modelo,
        "nome_modelo": NOME_MODELO,
        "features": features,
        "entradas": entradas,
        "esquema_entradas": esquema_das_entradas(silver, entradas),
        "tipicos": valores_tipicos(silver),
        "quantis_residuos": [float(residuos.quantile(baixo)), float(residuos.quantile(alto))],
        "referencia": silver.drop(columns=[ID, ALVO]),  # completa campos (vendas parecidas)
        "treinado_em": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(pacote, ARQUIVO_MODELO, compress=3)
    (PASTA_GOLD / "esquema_entradas.json").write_text(
        json.dumps(pacote["esquema_entradas"], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tabela_ablacao.round(5).to_csv(PASTA_GOLD / "ablacao_entradas.csv", index=False)
    importancia = shap_todas.abs().mean().sort_values(ascending=False)
    pd.DataFrame(
        {
            "feature": importancia.index,
            "rotulo": [rotulo(f) for f in importancia.index],
            "shap_medio_abs": importancia.values.round(5),
            "efeito_tipico_pct": (np.expm1(importancia.values) * 100).round(2),
        }
    ).to_csv(PASTA_GOLD / "importancia_global.csv", index=False)
    pd.DataFrame(
        {
            ID: silver.loc[X_teste.index, ID],
            "real": np.expm1(y_teste).round(0),
            "previsto": np.expm1(previsto).round(0),
        }
    ).to_csv(PASTA_GOLD / "previsoes_teste.csv", index=False)
    relatorio = {
        "nome_modelo": NOME_MODELO,
        "parametros": PARAMETROS,
        "treinado_em": pacote["treinado_em"],
        "n_casas": len(X_todas),
        "n_treino": len(X_treino),
        "n_teste": len(X_teste),
        "n_features_disponiveis": X_todas.shape[1],
        "entradas": entradas,
        "features": features,
        "cv_rmse": float(erros.mean()),
        "cv_desvio": float(erros.std()),
        "teste": metricas,
        "teste_todas_features": metricas_todas,
        "preco_base": float(np.expm1(base)),
        "intervalo": CONFIG["explicacao"]["intervalo"],
    }
    (PASTA_GOLD / "metricas.json").write_text(
        json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  salvo em {PASTA_GOLD} em {time.perf_counter() - inicio:.0f}s")


if __name__ == "__main__":
    main()
