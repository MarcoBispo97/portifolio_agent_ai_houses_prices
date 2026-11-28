"""Limpeza encadeável da tabela de casas de Ames (bronze -> silver)."""

from __future__ import annotations

import pandas as pd

from .constantes import (
    ALVO,
    AREAS_PES2,
    AUSENCIA_CATEGORICA,
    AUSENCIA_NUMERICA,
    CODIGOS_CATEGORICOS,
    COMPRIMENTOS_PES,
    M2_POR_PE2,
    M_POR_PE,
    OUTLIER_AREA_MINIMA,
    OUTLIER_PRECO_MAXIMO,
)


class LimparCasas:
    """Limpa uma cópia da tabela bronze; todo método devolve ``self`` para encadear.

    Cada mudança vai para ``self.registro`` (etapa, coluna, linhas afetadas), para o
    notebook mostrar exatamente o que foi feito e quantas linhas cada etapa tocou.

    Args:
        df: DataFrame da bronze (não é alterado).

    Example:
        >>> silver = (
        ...     LimparCasas(bronze)
        ...     .preencher_ausencias()
        ...     .imputar_por_grupo("LotFrontage", "Neighborhood")
        ...     .df
        ... )
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.registro: list[dict] = []

    def _registrar(self, etapa: str, coluna: str, linhas: int) -> None:
        """Acrescenta uma entrada ao registro da limpeza.

        Args:
            etapa: Nome da etapa.
            coluna: Coluna (ou regra) afetada.
            linhas: Quantidade de linhas alteradas ou removidas.
        """
        self.registro.append({"etapa": etapa, "coluna": coluna, "linhas": int(linhas)})

    def preencher_ausencias(
        self,
        categoricas: list[str] = AUSENCIA_CATEGORICA,
        numericas: list[str] = AUSENCIA_NUMERICA,
    ) -> LimparCasas:
        """Transforma "NA = não tem" em ``"None"`` (categorias) ou ``0`` (áreas, contagens).

        Args:
            categoricas: Colunas em que NA significa ausência.
            numericas: Colunas numéricas em que NA significa zero.

        Returns:
            ``self``.
        """
        for coluna in categoricas:
            nulos = self.df[coluna].isna().sum()
            self.df[coluna] = self.df[coluna].astype("object").fillna("None")
            self._registrar("ausência -> 'None'", coluna, nulos)
        for coluna in numericas:
            nulos = self.df[coluna].isna().sum()
            self.df[coluna] = self.df[coluna].fillna(0)
            self._registrar("ausência -> 0", coluna, nulos)
        return self

    def imputar_por_grupo(self, coluna: str, grupo: str) -> LimparCasas:
        """Preenche nulos com a mediana do grupo (ex.: frente do terreno por bairro).

        Casas do mesmo bairro têm terrenos parecidos, então a mediana do grupo é um palpite
        bem melhor que a mediana geral. Grupos sem nenhum valor usam a geral.

        Args:
            coluna: Coluna numérica a imputar.
            grupo: Coluna que define os grupos.

        Returns:
            ``self``.
        """
        nulos = self.df[coluna].isna().sum()
        mediana_grupo = self.df.groupby(grupo)[coluna].transform("median")
        self.df[coluna] = self.df[coluna].fillna(mediana_grupo).fillna(self.df[coluna].median())
        self._registrar(f"mediana por {grupo}", coluna, nulos)
        return self

    def preencher_com(self, coluna: str, origem: str) -> LimparCasas:
        """Preenche nulos com outra coluna (ex.: ano da garagem com o ano de construção).

        Args:
            coluna: Coluna com nulos.
            origem: Coluna que fornece o valor.

        Returns:
            ``self``.
        """
        nulos = self.df[coluna].isna().sum()
        self.df[coluna] = self.df[coluna].fillna(self.df[origem])
        self._registrar(f"copiado de {origem}", coluna, nulos)
        return self

    def preencher_moda(self, coluna: str) -> LimparCasas:
        """Preenche nulos com o valor mais frequente (para os raros nulos de verdade).

        Args:
            coluna: Coluna a preencher.

        Returns:
            ``self``.
        """
        nulos = self.df[coluna].isna().sum()
        self.df[coluna] = self.df[coluna].fillna(self.df[coluna].mode()[0])
        self._registrar("moda", coluna, nulos)
        return self

    def codigos_como_categoria(self, colunas: list[str] = CODIGOS_CATEGORICOS) -> LimparCasas:
        """Converte códigos numéricos que são categorias (ex.: ``MSSubClass``) em texto.

        Args:
            colunas: Colunas a converter.

        Returns:
            ``self``.
        """
        for coluna in colunas:
            self.df[coluna] = "MS" + self.df[coluna].astype(int).astype(str)
            self._registrar("código numérico -> categoria", coluna, len(self.df))
        return self

    def remover_outliers(
        self,
        area_minima: float = OUTLIER_AREA_MINIMA,
        preco_maximo: float = OUTLIER_PRECO_MAXIMO,
    ) -> LimparCasas:
        """Remove as casas enormes vendidas a preço muito baixo (vendas parciais, De Cock).

        Args:
            area_minima: Área útil (pés²) acima da qual a casa é suspeita.
            preco_maximo: Preço abaixo do qual a casa suspeita é removida.

        Returns:
            ``self``.
        """
        mascara = (self.df["GrLivArea"] > area_minima) & (self.df[ALVO] < preco_maximo)
        self.df = self.df.loc[~mascara].reset_index(drop=True)
        self._registrar("outlier removido", "GrLivArea > 4000 e SalePrice < 300 mil", mascara.sum())
        return self

    def colunas_do_comprador(self) -> LimparCasas:
        """Cria as colunas que o comprador usa e que a base não traz prontas.

        * ``TotalBath``: banheiros da casa toda; lavabo (sem chuveiro) conta 0,5, como nos
          anúncios dos EUA ("2,5 banheiros");
        * ``Stories``: andares com área útil, 2 quando há área no 2º andar e 1 caso contrário
          (``HouseStyle`` mistura andares com detalhes de estilo, como meio andar inacabado).

        Returns:
            ``self``.
        """
        self.df["TotalBath"] = (
            self.df["FullBath"]
            + 0.5 * self.df["HalfBath"]
            + self.df["BsmtFullBath"]
            + 0.5 * self.df["BsmtHalfBath"]
        )
        self._registrar("coluna criada", "TotalBath = banheiros + 0,5 x lavabos", len(self.df))
        self.df["Stories"] = (self.df["2ndFlrSF"] > 0).astype("int64") + 1
        self._registrar("coluna criada", "Stories = 2 se há 2º andar, senão 1", len(self.df))
        return self

    def em_metros(
        self,
        areas: list[str] = AREAS_PES2,
        comprimentos: list[str] = COMPRIMENTOS_PES,
    ) -> LimparCasas:
        """Converte pés² em m² (inteiros, como nos anúncios) e pés em metros (1 casa decimal).

        Args:
            areas: Colunas em pés².
            comprimentos: Colunas em pés.

        Returns:
            ``self``.
        """
        self.df[areas] = (self.df[areas] * M2_POR_PE2).round().astype("int64")
        self._registrar("pés² -> m²", f"{len(areas)} áreas (ex.: GrLivArea)", len(self.df))
        self.df[comprimentos] = (self.df[comprimentos] * M_POR_PE).round(1)
        self._registrar("pés -> metros", ", ".join(comprimentos), len(self.df))
        return self

    def inteiros(self) -> LimparCasas:
        """Guarda como inteiro as colunas float que só têm inteiros (eram float pelos nulos).

        Returns:
            ``self``.
        """
        for coluna in self.df.select_dtypes("number").columns:
            valores = self.df[coluna]
            if valores.notna().all() and (valores % 1 == 0).all():
                self.df[coluna] = valores.astype("int64")
        return self

    def relatorio(self) -> pd.DataFrame:
        """Registro da limpeza em tabela (etapa, coluna, linhas).

        Returns:
            Uma linha por mudança.
        """
        return pd.DataFrame(self.registro)


def limpar(bronze: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Roda a limpeza completa bronze -> silver, na ordem usada pelo notebook.

    Args:
        bronze: Tabela bruta, como veio do Kaggle.

    Returns:
        ``(tabela silver, registro da limpeza)``.
    """
    limpeza = (
        LimparCasas(bronze)
        .preencher_ausencias()
        .imputar_por_grupo("LotFrontage", "Neighborhood")
        .preencher_com("GarageYrBlt", "YearBuilt")
        .preencher_moda("Electrical")
        .codigos_como_categoria()
        .remover_outliers()
        .colunas_do_comprador()
        .em_metros()
        .inteiros()
    )
    return limpeza.df, limpeza.relatorio()
