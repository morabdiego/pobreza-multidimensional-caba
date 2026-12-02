"""Carga de microdatos de hogares e individuos, caché, unidad de análisis y filtrado."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import AnalysisUnit, DATA_DIR, DEFAULT_K_INTER, DEFAULT_K_INTRA, DEFAULT_YEAR
from src.ipm import calculate_ipm_dataset


def _load_eah_file(year: int | str, suffix: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    year_str = str(year)
    file_path = data_dir / year_str / f"eah{year_str}_bu_ampliada_{suffix}.txt"
    if not file_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de microdatos: {file_path}")
    return pd.read_csv(file_path, sep=";")


def load_hogares_data(year: int | str = DEFAULT_YEAR, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Carga la base de hogares de la EAH para el año indicado."""
    return _load_eah_file(year, "hog", data_dir)


def load_individuos_data(year: int | str = DEFAULT_YEAR, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Carga la base de individuos (personas) de la EAH para el año indicado."""
    return _load_eah_file(year, "ind", data_dir)


def apply_analysis_unit(df: pd.DataFrame, unidad: AnalysisUnit = "hogares") -> pd.DataFrame:
    """Ajusta el factor de expansión (fexp) y el conteo muestral según la unidad de análisis ('hogares' o 'personas')."""
    out = df.copy()
    if unidad == "personas":
        if "fexp_personas" in out.columns:
            out["fexp"] = out["fexp_personas"]
        elif "cant_miembros" in out.columns:
            out["fexp"] = out["fexp"] * out["cant_miembros"]
        out["n_muestra"] = out["cant_miembros"] if "cant_miembros" in out.columns else 1
    else:
        if "fexp_hogares" in out.columns:
            out["fexp"] = out["fexp_hogares"]
        out["n_muestra"] = 1
    return out


def filter_ipm_dataset(df: pd.DataFrame, filters: dict[str, list[int]]) -> pd.DataFrame:
    """Filtra el DataFrame de hogares según los valores seleccionados en cada variable."""
    out = df
    for col, selected_codes in filters.items():
        if selected_codes and col in out.columns:
            out = out[out[col].isin(selected_codes)]
    return out


@st.cache_data(show_spinner=False)
def get_ipm_data(year: int = DEFAULT_YEAR) -> pd.DataFrame:
    """Carga los microdatos de hogares e individuos y calcula las matrices del IPM según el año."""
    return calculate_ipm_dataset(
        load_hogares_data(year),
        k_intra=DEFAULT_K_INTRA,
        k_inter=DEFAULT_K_INTER,
        df_individuos=load_individuos_data(year),
        year=year,
    )
