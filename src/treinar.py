"""Pipeline de treino (silver -> gold): escolhe as 5 melhores características e o melhor modelo.

Etapas, todas na parte de treino (a parte de teste só é usada na etapa 5):

1. compara 8 modelos + blends com TODAS as features (mesmos K folds; RMSE do log = RMSLE);
2. ranqueia as características da casa pelo |SHAP| médio desse melhor modelo (features
   criadas dividem a importância entre as colunas de que dependem; dados da venda ficam fora);
3. seleção forward entre as ``candidatas`` mais importantes: a cada passo entra a que mais
   reduz o erro de CV junto com as já escolhidas, até ``n_entradas`` (evita pares redundantes,
   como vagas e área da garagem);
4. compara de novo os 8 modelos + blends, agora só com as características escolhidas, e
   fica com o melhor para o produto final;
5. mede o erro final uma única vez nas casas de teste, nunca vistas;
6. retreina com todas as casas e salva o modelo e os relatórios em ``data/2_gold``.

Rodar a partir da raiz do projeto:
    python src/treinar.py
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split

from config import ARQUIVO_MODELO, ARQUIVO_SILVER, CONFIG, PASTA_GOLD
from ml.explicar import ExplicadorShap
from ml.features import (
    ALVO,
    COLUNAS_DA_VENDA,
    DEPENDENCIAS,
    ID,
    criar_features,
    features_das_entradas,
    ler_silver,
    rotulo,
)
from ml.modelos import CANDIDATOS, criar_modelo, criar_pipeline, tipo_de

warnings.filterwarnings("ignore", category=UserWarning)

TREINO = CONFIG["treino"]
SEMENTE = TREINO["semente"]
LINHAS_FUNDO = 100  # casas guardadas com o modelo como base do SHAP linear

GRADES_LINEARES = {
    "Ridge": {"alpha": [1, 3, 5, 10, 15, 20, 30]},
    "Lasso": {"alpha": [0.0001, 0.0002, 0.0003, 0.0005, 0.0008, 0.001]},
    "ElasticNet": {"alpha": [0.0003, 0.0005, 0.0008, 0.001, 0.002], "l1_ratio": [0.3, 0.5, 0.7]},
}


def rmse(y_real, y_previsto) -> float:
    """Raiz do erro quadrático médio.

    Args:
        y_real: Valores reais.
        y_previsto: Valores previstos.

    Returns:
        RMSE.
    """
    return float(np.sqrt(np.mean((np.asarray(y_real) - np.asarray(y_previsto)) ** 2)))


def erros_por_fold(y: pd.Series, oof: np.ndarray, folds: KFold) -> np.ndarray:
    """RMSE de cada fold a partir das previsões fora do fold.

    Args:
        y: ``log1p(SalePrice)`` real.
        oof: Previsões fora do fold (cada casa prevista por um modelo que não a viu).
        folds: O divisor usado para gerar ``oof``.

    Returns:
        Um RMSE por fold.
    """
    return np.array([rmse(y.iloc[teste], oof[teste]) for _, teste in folds.split(y)])


def ajustar_lineares(X: pd.DataFrame, y: pd.Series, folds: KFold) -> dict:
    """Escolhe a regularização dos modelos lineares com grid search + validação cruzada.

    Args:
        X: Features de treino.
        y: Alvo de treino (log do preço).
        folds: Divisor da validação cruzada.

    Returns:
        ``{nome do modelo: melhores hiperparâmetros}``.
    """
    melhores = {}
    for nome, grade in GRADES_LINEARES.items():
        busca = GridSearchCV(
            criar_pipeline(nome, X),
            {f"modelo__{k}": v for k, v in grade.items()},
            cv=folds,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        ).fit(X, y)
        melhores[nome] = {k.removeprefix("modelo__"): v for k, v in busca.best_params_.items()}
    return melhores


def comparar_modelos(X: pd.DataFrame, y: pd.Series, folds: KFold) -> tuple[pd.DataFrame, dict]:
    """Ajusta os lineares e valida todos os candidatos e os blends dos melhores.

    Os blends reaproveitam as previsões fora do fold dos membros, sem custo extra.

    Args:
        X: Features de treino.
        y: Alvo de treino (log do preço).
        folds: Divisor da validação cruzada.

    Returns:
        ``(tabela com modelo, tipo, cv_rmse, cv_desvio e segundos, melhor primeiro;
        hiperparâmetros ajustados)``.
    """
    parametros = ajustar_lineares(X, y, folds)
    linhas, oof = [], {}
    for nome in CANDIDATOS:
        inicio = time.perf_counter()
        oof[nome] = cross_val_predict(criar_modelo(nome, X, parametros), X, y, cv=folds)
        erros = erros_por_fold(y, oof[nome], folds)
        segundos = time.perf_counter() - inicio
        linhas.append([nome, tipo_de(nome), erros.mean(), erros.std(), segundos])
        print(f"  {nome:16s} CV RMSLE {erros.mean():.4f} ± {erros.std():.4f}  ({segundos:.0f}s)")

    individuais = pd.DataFrame(
        linhas, columns=["modelo", "tipo", "cv_rmse", "cv_desvio", "segundos"]
    )
    individuais = individuais.sort_values("cv_rmse")
    ordem = {nome: i for i, nome in enumerate(individuais["modelo"])}
    melhor_linear = individuais.loc[individuais.tipo == "linear", "modelo"].iloc[0]
    melhor_arvore = individuais.loc[individuais.tipo == "arvore", "modelo"].iloc[0]
    top3 = individuais["modelo"].head(3).tolist()
    blends = {(melhor_linear, melhor_arvore), *combinations(top3, 2), tuple(top3)}
    for membros in sorted({tuple(sorted(b, key=ordem.get)) for b in blends}):
        nome = f"Blend({'+'.join(membros)})"
        erros = erros_por_fold(y, np.mean([oof[m] for m in membros], axis=0), folds)
        segundos = individuais.set_index("modelo").loc[list(membros), "segundos"].sum()
        linhas.append([nome, "blend", erros.mean(), erros.std(), segundos])
        print(f"  {nome:38s} CV RMSLE {erros.mean():.4f} ± {erros.std():.4f}")

    tabela = pd.DataFrame(linhas, columns=["modelo", "tipo", "cv_rmse", "cv_desvio", "segundos"])
    return tabela.sort_values("cv_rmse").reset_index(drop=True), parametros


def ranquear_caracteristicas(
    nome_modelo: str, X: pd.DataFrame, y: pd.Series, parametros: dict
) -> pd.Series:
    """Ranqueia as colunas brutas da casa pelo |SHAP| médio do modelo com todas as features.

    Uma feature criada (ex.: ``TotalSF``) divide sua importância igualmente entre as colunas
    de que depende. Dados da venda (``COLUNAS_DA_VENDA``) não são características da casa.

    Args:
        nome_modelo: Melhor modelo com todas as features.
        X: Features de treino (todas).
        y: Alvo de treino.
        parametros: Hiperparâmetros ajustados.

    Returns:
        Importância por coluna bruta, da maior para a menor.
    """
    modelo = criar_modelo(nome_modelo, X, parametros).fit(X, y)
    fundo = X.sample(min(LINHAS_FUNDO, len(X)), random_state=SEMENTE)
    _, valores = ExplicadorShap(modelo, fundo).explicar(X)
    importancia = valores.abs().mean()

    por_coluna: dict[str, float] = {}
    for feature, valor in importancia.items():
        dependencias = DEPENDENCIAS.get(feature, [feature])
        for coluna in dependencias:
            por_coluna[coluna] = por_coluna.get(coluna, 0.0) + valor / len(dependencias)
    serie = pd.Series(por_coluna).drop(COLUNAS_DA_VENDA, errors="ignore")
    return serie.sort_values(ascending=False)


def _erro_cv(nome_modelo, X, y, folds, parametros, entradas) -> float:
    """Erro de CV do modelo usando só as features que as entradas permitem calcular.

    Args:
        nome_modelo: Modelo avaliado.
        X: Features de treino (todas).
        y: Alvo de treino.
        folds: Divisor da validação cruzada.
        parametros: Hiperparâmetros ajustados.
        entradas: Colunas brutas informadas pelo usuário.

    Returns:
        RMSLE médio dos folds.
    """
    features = features_das_entradas(entradas)
    modelo = criar_modelo(nome_modelo, X[features], parametros)
    oof = cross_val_predict(modelo, X[features], y, cv=folds)
    return float(erros_por_fold(y, oof, folds).mean())


def selecao_forward(
    nome_modelo: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds: KFold,
    parametros: dict,
    ranking: pd.Series,
) -> tuple[pd.DataFrame, list[str]]:
    """Escolhe ``n_entradas`` características, uma por vez, entre as mais importantes.

    Args:
        nome_modelo: Modelo usado para medir o erro.
        X: Features de treino (todas).
        y: Alvo de treino.
        folds: Divisor da validação cruzada.
        parametros: Hiperparâmetros ajustados.
        ranking: Saída de ``ranquear_caracteristicas``.

    Returns:
        ``(curva com passo, característica adicionada e CV RMSLE; características escolhidas)``.
    """
    candidatas = ranking.index[: TREINO["candidatas"]].tolist()
    escolhidas: list[str] = []
    curva = []
    for passo in range(1, TREINO["n_entradas"] + 1):
        restantes = [c for c in candidatas if c not in escolhidas]
        erros = Parallel(n_jobs=4)(
            delayed(_erro_cv)(nome_modelo, X, y, folds, parametros, [*escolhidas, c])
            for c in restantes
        )
        melhor = int(np.argmin(erros))
        escolhidas.append(restantes[melhor])
        curva.append([passo, restantes[melhor], rotulo(restantes[melhor]), erros[melhor]])
        print(f"  passo {passo}: + {restantes[melhor]:12s} CV RMSLE {erros[melhor]:.4f}")
    colunas = ["passo", "caracteristica", "rotulo", "cv_rmse"]
    return pd.DataFrame(curva, columns=colunas), escolhidas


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
        entradas: Características escolhidas.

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
            esquema[coluna] = {
                "rotulo": rotulo(coluna),
                "tipo": "categoria",
                "opcoes": contagem.index.tolist(),
                "padrao": contagem.index[0],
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
    X_todas, y_todas = criar_features(silver), np.log1p(silver[ALVO])
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X_todas, y_todas, test_size=TREINO["tamanho_teste"], random_state=SEMENTE
    )
    folds = KFold(TREINO["folds_cv"], shuffle=True, random_state=SEMENTE)
    print(
        f"{len(X_treino)} casas para treino, {len(X_teste)} para teste, {X_todas.shape[1]} features"
    )

    print("\n1. Comparando modelos com TODAS as features")
    comparacao_todas, param_todas = comparar_modelos(X_treino, y_treino, folds)
    melhor_todas = comparacao_todas.loc[0, "modelo"]
    print(f"  -> melhor com todas: {melhor_todas}")

    print("\n2-3. Ranking SHAP das características e seleção forward")
    ranking = ranquear_caracteristicas(melhor_todas, X_treino, y_treino, param_todas)
    print(f"  candidatas: {ranking.index[: TREINO['candidatas']].tolist()}")
    curva, entradas = selecao_forward(melhor_todas, X_treino, y_treino, folds, param_todas, ranking)
    features = features_das_entradas(entradas)
    print(f"  -> {len(entradas)} características: {entradas} (features do modelo: {features})")

    print(f"\n4. Comparando modelos só com as {len(entradas)} características")
    comparacao, parametros = comparar_modelos(X_treino[features], y_treino, folds)
    melhor = comparacao.loc[0, "modelo"]
    print(f"  -> melhor modelo final: {melhor}")

    print("\n5. Medindo nas casas de teste (nunca vistas)")
    modelo_teste = criar_modelo(melhor, X_treino[features], parametros)
    previsto = modelo_teste.fit(X_treino[features], y_treino).predict(X_teste[features])
    metricas = metricas_de_preco(y_teste, previsto)
    referencia = criar_modelo(melhor_todas, X_treino, param_todas).fit(X_treino, y_treino)
    metricas_todas = metricas_de_preco(y_teste, referencia.predict(X_teste))
    residuos = y_teste - previsto
    baixo, alto = CONFIG["explicacao"]["intervalo"]
    print(f"  {len(entradas)} características: {metricas}")
    print(f"  todas as features:  {metricas_todas}")

    print("\n6. Retreinando com todas as casas e salvando a camada gold")
    modelo = criar_modelo(melhor, X_todas[features], parametros).fit(X_todas[features], y_todas)
    fundo = X_todas[features].sample(LINHAS_FUNDO, random_state=SEMENTE)
    base, shap_todas = ExplicadorShap(modelo, fundo).explicar(X_todas[features])

    PASTA_GOLD.mkdir(parents=True, exist_ok=True)
    for antigo in PASTA_GOLD.glob("*"):  # a gold é sempre recriada inteira
        antigo.unlink()
    pacote = {
        "modelo": modelo,
        "nome_modelo": melhor,
        "features": features,
        "entradas": entradas,
        "esquema_entradas": esquema_das_entradas(silver, entradas),
        "tipicos": valores_tipicos(silver),
        "fundo": fundo,
        "quantis_residuos": [float(residuos.quantile(baixo)), float(residuos.quantile(alto))],
        "referencia": silver.drop(columns=[ID, ALVO]),  # completa campos (vendas parecidas)
        "treinado_em": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(pacote, ARQUIVO_MODELO, compress=3)
    (PASTA_GOLD / "esquema_entradas.json").write_text(
        json.dumps(pacote["esquema_entradas"], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    comparacao.round(5).to_csv(PASTA_GOLD / "comparacao_modelos.csv", index=False)
    comparacao_todas.round(5).to_csv(PASTA_GOLD / "comparacao_todas_features.csv", index=False)
    curva.round(5).to_csv(PASTA_GOLD / "selecao_forward.csv", index=False)
    ranking.round(5).rename("importancia").rename_axis("caracteristica").reset_index().assign(
        rotulo=lambda d: d["caracteristica"].map(rotulo)
    ).to_csv(PASTA_GOLD / "ranking_caracteristicas.csv", index=False)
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
        "nome_modelo": melhor,
        "melhor_com_todas": melhor_todas,
        "treinado_em": pacote["treinado_em"],
        "n_casas": len(X_todas),
        "n_treino": len(X_treino),
        "n_teste": len(X_teste),
        "n_features_disponiveis": X_todas.shape[1],
        "entradas": entradas,
        "features": features,
        "cv_rmse": float(comparacao.loc[0, "cv_rmse"]),
        "cv_rmse_todas": float(comparacao_todas.loc[0, "cv_rmse"]),
        "teste": metricas,
        "teste_todas_features": metricas_todas,
        "preco_base": float(np.expm1(base)),
        "parametros": parametros,
        "intervalo": CONFIG["explicacao"]["intervalo"],
    }
    (PASTA_GOLD / "metricas.json").write_text(
        json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  salvo em {PASTA_GOLD} em {time.perf_counter() - inicio:.0f}s")


if __name__ == "__main__":
    main()
