"""Constructores unificados de tablas analíticas para la vista de Análisis y el Monitor Interactivo."""
from collections.abc import Callable

import pandas as pd

from src.config import (
    AnalysisUnit,
    DEFAULT_YEAR,
    DOMINIO_LABELS_MUESTRA,
    IndicatorRateMode,
    get_dimensiones_ipm,
)
from src.config_monitor import MONITOR_FILTER_CONFIG
from src.formatting import (
    format_decimal,
    format_df_percentages,
    format_integer,
    format_percentage,
)
from src.ipm import (
    calculate_deprivation_distribution,
    calculate_dimension_contributions,
    calculate_income_poverty_rate,
    calculate_indicator_rate,
    calculate_ipm_metrics,
    calculate_poverty_overlap,
    calculate_structural_habitat_rates,
)
from src.texts import INDICADORES_EXCLUIDOS_MODULO_PM


def sample_count(df: pd.DataFrame) -> int:
    """Devuelve el tamaño muestral según la unidad activa (hogares o personas)."""
    if df.empty:
        return 0
    return int(df["n_muestra"].sum()) if "n_muestra" in df.columns else len(df)


def _group_subsets(df: pd.DataFrame, group_col: str = "dominio") -> tuple[str, list[tuple[str, pd.DataFrame]]]:
    """Devuelve la etiqueta de la variable de cruce y la lista de (etiqueta_categoría, sub_df) con datos."""
    cfg = MONITOR_FILTER_CONFIG.get(group_col, MONITOR_FILTER_CONFIG["dominio"])
    col_label = cfg["short_label"]
    if group_col not in df.columns or df.empty:
        return col_label, []

    present_codes = set(df[group_col].dropna().unique())
    subsets = [
        (label, sub)
        for code, label in cfg["values"].items()
        if code in present_codes and not (sub := df[df[group_col] == code]).empty
    ]
    return col_label, subsets


def _build_grouped_table(
    df: pd.DataFrame,
    calc_fn: Callable[[pd.DataFrame], dict],
    group_col: str = "dominio",
    total_label: str | None = "Total CABA",
    total_first: bool = False,
) -> pd.DataFrame:
    """Construye una tabla de porcentajes cuyas columnas son las categorías de group_col (y opcionalmente el total)."""
    _, subsets = _group_subsets(df, group_col)
    cols: dict[str, dict] = {}
    if total_first and total_label is not None and not df.empty:
        cols[total_label] = calc_fn(df)
    for label, sub in subsets:
        cols[label] = calc_fn(sub)
    if not total_first and total_label is not None and not df.empty:
        cols[total_label] = calc_fn(df)
    return format_df_percentages(pd.DataFrame(cols))


def _build_sample_df(
    df: pd.DataFrame,
    subsets: list[tuple[str, pd.DataFrame]],
    first_col: str,
    sample_col: str,
    exp_col: str,
    total_label: str,
) -> pd.DataFrame:
    tot_n = sample_count(df)
    tot_w = df["fexp"].sum() if not df.empty else 0.0
    rows = []
    for label, sub in subsets:
        sub_n, sub_w = sample_count(sub), sub["fexp"].sum()
        rows.append({
            first_col: label,
            sample_col: format_integer(sub_n),
            "% Muestra": format_percentage(sub_n / tot_n * 100 if tot_n else 0),
            exp_col: format_integer(sub_w),
            "% Población": format_percentage(sub_w / tot_w * 100 if tot_w else 0),
        })
    if not df.empty or total_label == "Total de hogares":
        rows.append({
            first_col: total_label,
            sample_col: format_integer(tot_n),
            "% Muestra": "100,0%",
            exp_col: format_integer(tot_w),
            "% Población": "100,0%",
        })
    return pd.DataFrame(rows)


def _build_poverty_df(
    grupos: list[tuple[str, pd.DataFrame]],
    first_col: str,
    include_income: bool = True,
    sample_col: str | None = None,
    exp_col: str | None = None,
) -> pd.DataFrame:
    rows = []
    for label, sub in grupos:
        m = calculate_ipm_metrics(sub)
        row: dict[str, str] = {
            first_col: label,
            "Pobreza multidimensional (H)": format_percentage(m.h * 100),
            "Intensidad (A)": format_percentage(m.a * 100),
            "IPM (M0)": format_decimal(m.m0, decimales=3),
        }
        if include_income:
            row["Pobreza por ingresos"] = format_percentage(calculate_income_poverty_rate(sub))
        if sample_col:
            row[sample_col] = format_integer(sample_count(sub))
        if exp_col:
            row[exp_col] = format_integer(m.hogares_expandidos)
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# TABLAS DEL ARTÍCULO Y MONITOR INTERACTIVO
# =============================================================================


def build_sample_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla 2: Distribución muestral y expandida de hogares con respuesta al módulo PM."""
    subsets = [(label, df[df["dominio"] == code]) for code, label in DOMINIO_LABELS_MUESTRA.items()]
    return _build_sample_df(
        df,
        subsets,
        first_col="Marco muestral (hogares con módulo PM)",
        sample_col="Muestra",
        exp_col="Población",
        total_label="Total de hogares",
    )


def build_flexible_sample_table(
    df: pd.DataFrame,
    group_col: str = "dominio",
    unidad: AnalysisUnit = "hogares",
) -> pd.DataFrame:
    """Tabla 2 flexible: Distribución muestral y expandida según la variable de cruce y unidad elegida."""
    col_label, subsets = _group_subsets(df, group_col)
    exp_col = "Personas expandidas (N)" if unidad == "personas" else "Hogares expandidos (N)"
    return _build_sample_df(
        df,
        subsets,
        first_col=col_label,
        sample_col="Muestra (n)",
        exp_col=exp_col,
        total_label="Total selección",
    )


def build_domain_poverty_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla 3: Métricas Alkire-Foster y pobreza por ingresos según dominio muestral."""
    _, subsets = _group_subsets(df, "dominio")
    grupos = [*subsets, ("Total de hogares", df)] if not df.empty else list(subsets)
    return _build_poverty_df(grupos, first_col="Marco muestral (hogares con módulo PM)")


def build_nnya_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla 10: Resumen de métricas según presencia de menores de 18 años en el hogar."""
    grupos = [
        (nombre, sub)
        for codigo, nombre in [(1, "Hogares con NNyA"), (0, "Hogares sin NNyA")]
        if not (sub := df[df["tiene_nnya"] == codigo]).empty
    ]
    return _build_poverty_df(grupos, first_col="Tipo de hogar", sample_col="Muestra (N)", exp_col="Hogares expandidos")


def build_flexible_poverty_table(
    df: pd.DataFrame,
    group_col: str = "dominio",
    unidad: AnalysisUnit = "hogares",
) -> pd.DataFrame:
    """Tablas 3 y 10 unificadas y flexibles: H, A, M0, pobreza por ingresos y muestra por variable de cruce."""
    col_label, subsets = _group_subsets(df, group_col)
    grupos = [*subsets, ("Total selección", df)] if not df.empty else list(subsets)
    exp_col = "Personas expandidas (N)" if unidad == "personas" else "Hogares expandidos (N)"
    return _build_poverty_df(
        grupos,
        first_col=col_label,
        include_income=(group_col != "i_pobreza"),
        sample_col="Muestra (n)",
        exp_col=exp_col,
    )


def build_structure_2025_table(year: int = DEFAULT_YEAR) -> pd.DataFrame:
    """Tabla 6: Matriz de dimensiones e indicadores finales derivada de la configuración oficial."""
    dims = get_dimensiones_ipm(year)
    return pd.DataFrame([
        {
            "Dimensión": dim_cfg["label"],
            "Indicador": etiqueta,
            "Sin menores de 18": var in dim_cfg["sin_nnya"],
            "Con menores de 18": True,
        }
        for dim_cfg in dims.values()
        for var, etiqueta in dim_cfg["con_nnya"].items()
    ])


def build_overlap_table(
    df: pd.DataFrame,
    group_col: str = "dominio",
    total_label: str = "Total CABA",
) -> pd.DataFrame:
    """Tabla 4 unificada: Matriz de pobreza estructural (IPM × ingresos) por variable de cruce."""
    return _build_grouped_table(df, calculate_poverty_overlap, group_col=group_col, total_label=total_label)


def build_deprivation_dist_table(
    df: pd.DataFrame,
    group_col: str = "dominio",
    total_label: str | None = None,
) -> pd.DataFrame:
    """Tabla 5 unificada: Cantidad de dimensiones privadas simultáneas (2 a 5) entre los hogares pobres."""
    def _labeled_dist(sub: pd.DataFrame) -> dict[str, float]:
        dist = calculate_deprivation_distribution(sub)
        return {f"{k} dimensiones privadas": dist[k] for k in range(2, 6)}

    return _build_grouped_table(df, _labeled_dist, group_col=group_col, total_label=total_label)


def build_dimension_contributions_table(
    df: pd.DataFrame,
    group_col: str = "dominio",
    total_label: str = "Total CABA",
) -> pd.DataFrame:
    """Tabla 7 unificada: Contribución porcentual de cada dimensión al índice M0."""
    return _build_grouped_table(
        df, calculate_dimension_contributions, group_col=group_col, total_label=total_label, total_first=True
    )


def build_habitat_table(
    df: pd.DataFrame,
    group_col: str = "dominio",
    total_label: str = "Total CABA",
) -> pd.DataFrame:
    """Tabla 9 unificada: Indicadores estructurales de hábitat y vivienda omitidos del IPM oficial."""
    return _build_grouped_table(df, calculate_structural_habitat_rates, group_col=group_col, total_label=total_label)


def build_excluded_indicators_table(
    df: pd.DataFrame,
    group_col: str = "dominio",
    modo: IndicatorRateMode = "no_censurada",
    respetar_universo_excluido: bool = True,
    include_discussion: bool = True,
    total_label: str | None = None,
) -> pd.DataFrame:
    """Tabla 8 unificada: Indicadores descartados del módulo PM."""
    nnya_code = {"Hogares sin NNyA": 0, "Hogares con NNyA": 1}
    article_mode = include_discussion and group_col == "dominio" and total_label is None
    if article_mode:
        grupos = [
            ("Incidencia en villas", df[df["dominio"] == 3]),
            ("Incidencia resto de la ciudad", df[df["dominio"] == 4]),
        ]
    else:
        _, subsets = _group_subsets(df, group_col)
        grupos = [(f"{label} (%)", sub) for label, sub in subsets]
        grupos.append((total_label or "Total selección (%)", df))

    rows = []
    for item in INDICADORES_EXCLUIDOS_MODULO_PM:
        var, univ = item["variable"], item["universo_excluido"]
        code = nnya_code.get(univ) if respetar_universo_excluido else None
        rec: dict[str, str] = {
            "Variable": var,
            "Indicador": item["etiqueta"],
            "Dimensión": item["dimension"],
            ("Grupo donde se excluye" if article_mode else "Exclusión oficial"): univ,
        }
        for col_name, sub in grupos:
            target = sub[sub["tiene_nnya"] == code] if code is not None else sub
            rec[col_name] = format_percentage(calculate_indicator_rate(target, var, modo=modo))
        if article_mode:
            rec["Discusión metodológica"] = item["motivo_exclusion"]
        rows.append(rec)
    return pd.DataFrame(rows)


def build_indicator_rates_table(
    df: pd.DataFrame,
    tiene_nnya: int | None = 1,
    modo: IndicatorRateMode = "no_censurada",
    group_col: str = "dominio",
    total_label: str = "Total CABA (%)",
    dimensiones: dict | None = None,
    year: int = DEFAULT_YEAR,
) -> pd.DataFrame:
    """Tablas 11 y 12 unificadas: Tasas de privación por indicador según tipo de hogar, variable de cruce y modo."""
    dims = dimensiones if dimensiones is not None else get_dimensiones_ipm(year)
    df_base = df if tiene_nnya is None else df[df["tiene_nnya"] == tiene_nnya]
    grupo_key = "sin_nnya" if tiene_nnya == 0 else "con_nnya"
    _, subsets = _group_subsets(df_base, group_col)

    rows = []
    for dim_cfg in dims.values():
        for variable, etiqueta in dim_cfg[grupo_key].items():
            rec: dict[str, str] = {"Dimensión": dim_cfg["label"], "Indicador": etiqueta}
            for label, sub in subsets:
                rec[f"{label} (%)"] = format_percentage(calculate_indicator_rate(sub, variable, modo=modo))
            rec[total_label] = format_percentage(calculate_indicator_rate(df_base, variable, modo=modo))
            rows.append(rec)
    return pd.DataFrame(rows)
