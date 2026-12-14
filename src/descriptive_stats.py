"""Steam 2026 veri seti için betimsel istatistikler, IQR aykırı değer analizi ve kovaryans matrisi modülü.

Bu modül seçili nicel değişkenler (``price_usd``, ``metacritic_score``, ``user_review_score``,
``avg_playtime_forever``, ``peak_ccu``) üzerinde:
1. Aritmetik ortalama, medyan, örneklem varyansı (``ddof=1``), örneklem standart sapması (``ddof=1``),
   minimum, maksimum, çeyreklikler (``Q1``, ``Q2``, ``Q3``), çeyrekler açıklığı (``IQR = Q3 - Q1``)
   ve çarpıklık (``skewness``) katsayısını tek bir özet tabloda hesaplar.
2. Tukey 1.5×IQR kuralına göre alt sınır (``Q1 - 1.5 * IQR``) ve üst sınır (``Q3 + 1.5 * IQR``)
   dışında kalan aykırı değer sayısını ve yüzdesini tespit eder.
3. Seçili nicel değişkenler arasındaki örneklem kovaryans matrisini (``ddof=1``) hesaplar.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.preprocessing import (
    DEFAULT_PROCESSED_PATH,
    add_derived_features,
    load_cleaned_data,
    standardize_column_types,
)

SELECTED_QUANTITATIVE_COLUMNS: tuple[str, ...] = (
    "price_usd",
    "metacritic_score",
    "user_review_score",
    "avg_playtime_forever",
    "peak_ccu",
)

VARIABLE_LABELS_TR: dict[str, str] = {
    "price_usd": "Fiyat (USD)",
    "metacritic_score": "Metacritic Puanı (0-100)",
    "user_review_score": "Kullanıcı İnceleme Puanı (0-100)",
    "avg_playtime_forever": "Ortalama Oynanma Süresi (dk)",
    "peak_ccu": "Zirve Eşzamanlı Oyuncu (Peak CCU)",
}

SUMMARY_COLUMN_LABELS_TR: dict[str, str] = {
    "n": "Gözlem Sayısı (n)",
    "mean": "Ortalama",
    "median": "Medyan",
    "variance": "Örneklem Varyansı (s²)",
    "std": "Standart Sapma (s)",
    "min": "Min",
    "q1": "Q1 (%25)",
    "q2": "Q2 (%50)",
    "q3": "Q3 (%75)",
    "max": "Maks",
    "iqr": "IQR (Q3 - Q1)",
    "skewness": "Çarpıklık (Skewness)",
    "lower_bound": "Alt Sınır (Q1 - 1.5·IQR)",
    "upper_bound": "Üst Sınır (Q3 + 1.5·IQR)",
    "outlier_count": "Aykırı Değer Sayısı",
    "outlier_pct": "Aykırı Değer Yüzdesi (%)",
}


def _prepare_quantitative_frame(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Seçili nicel sütunları sayısal tipe dönüştürür ve geçersiz kodlamaları NaN olarak maskeler.

    - ``user_review_score`` türetilmemişse otomatik üretir.
    - ``metacritic_score <= 0`` değerlerini eksik veri (``NaN``) olarak işaretler.
    - ``total_reviews <= 0`` satırlarında ``user_review_score`` değerini ``NaN`` olarak korur.
    """
    target_cols = list(columns) if columns is not None else list(SELECTED_QUANTITATIVE_COLUMNS)

    working = df
    if "user_review_score" in target_cols and "user_review_score" not in working.columns:
        working = add_derived_features(standardize_column_types(working))

    missing_cols = [col for col in target_cols if col not in working.columns]
    if missing_cols:
        raise KeyError(f"Veri setinde bulunamayan nicel sütunlar: {missing_cols}")

    prepared = pd.DataFrame(index=working.index)
    for col in target_cols:
        numeric_series = pd.to_numeric(working[col], errors="coerce").astype("float64")
        if col == "metacritic_score":
            numeric_series = numeric_series.mask(numeric_series <= 0.0, np.nan)
        elif col == "user_review_score" and "total_reviews" in working.columns:
            total_rev = pd.to_numeric(working["total_reviews"], errors="coerce").fillna(0)
            numeric_series = numeric_series.mask(total_rev <= 0, np.nan)
        prepared[col] = numeric_series

    return prepared


def detect_series_outliers(
    series: pd.Series,
    *,
    iqr_multiplier: float = 1.5,
) -> dict[str, Any]:
    """Tek bir nicel seri için IQR tabanlı alt/üst sınırları ve aykırı değer istatistiklerini hesaplar.

    Alt sınır ``Q1 - k * IQR`` ve üst sınır ``Q3 + k * IQR`` (varsayılan ``k = 1.5``) olarak
    tanımlanır; bu kapalı aralığın dışındaki gözlemler aykırı değer kabul edilir.

    Args:
        series: İncelenecek nicel ``pd.Series``.
        iqr_multiplier: IQR çarpanı (varsayılan ``1.5``).

    Returns:
        Sınırları, alt/üst/toplam aykırı değer sayılarını ve yüzdesini içeren sözlük.
    """
    if iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier pozitif bir sayı olmalıdır.")

    clean = pd.to_numeric(series, errors="coerce").dropna().astype("float64")
    n = int(len(clean))
    if n == 0:
        return {
            "n": 0,
            "q1": np.nan,
            "q3": np.nan,
            "iqr": np.nan,
            "lower_bound": np.nan,
            "upper_bound": np.nan,
            "lower_outlier_count": 0,
            "upper_outlier_count": 0,
            "outlier_count": 0,
            "outlier_pct": np.nan,
        }

    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = float(q3 - q1)
    lower_bound = float(q1 - iqr_multiplier * iqr)
    upper_bound = float(q3 + iqr_multiplier * iqr)

    lower_outliers = int((clean < lower_bound).sum())
    upper_outliers = int((clean > upper_bound).sum())
    total_outliers = lower_outliers + upper_outliers
    outlier_pct = float((total_outliers / n) * 100.0)

    return {
        "n": n,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "lower_outlier_count": lower_outliers,
        "upper_outlier_count": upper_outliers,
        "outlier_count": total_outliers,
        "outlier_pct": outlier_pct,
    }


def detect_iqr_outliers(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    iqr_multiplier: float = 1.5,
    round_digits: int | None = None,
) -> pd.DataFrame:
    """Seçili nicel değişkenler için ``Q1 - 1.5·IQR`` ve ``Q3 + 1.5·IQR`` dışı aykırı değerleri tespit eder.

    Args:
        df: Analiz edilecek ``pd.DataFrame``.
        columns: İncelenecek nicel sütun adları (varsayılan ``SELECTED_QUANTITATIVE_COLUMNS``).
        iqr_multiplier: IQR sınır çarpanı (varsayılan ``1.5``).
        round_digits: Belirtilirse ondalıklı sonuç sütunlarını bu basamağa yuvarlar.

    Returns:
        Değişken bazında sınırları, aykırı değer sayılarını ve yüzdelerini içeren ``pd.DataFrame``.
    """
    prepared = _prepare_quantitative_frame(df, columns)
    records: list[dict[str, Any]] = []

    for col in prepared.columns:
        stats = detect_series_outliers(prepared[col], iqr_multiplier=iqr_multiplier)
        records.append({"variable": col, **stats})

    result = pd.DataFrame(records).set_index("variable")
    if round_digits is not None:
        float_cols = result.select_dtypes(include=["floating"]).columns
        result[float_cols] = result[float_cols].round(round_digits)
    return result


def compute_descriptive_summary(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    include_outliers: bool = True,
    iqr_multiplier: float = 1.5,
    round_digits: int | None = None,
) -> pd.DataFrame:
    """Seçili nicel değişkenler için tüm betimsel istatistikleri tek bir özet tabloda hesaplar.

    Hesaplanan metrikler:
    - ``n``: Geçerli gözlem sayısı
    - ``mean``: Aritmetik ortalama
    - ``median``: Medyan
    - ``variance``: Örneklem varyansı (``ddof=1``)
    - ``std``: Örneklem standart sapması (``ddof=1``)
    - ``min``: Minimum değer
    - ``max``: Maksimum değer
    - ``q1``, ``q2``, ``q3``: 1., 2. ve 3. çeyreklikler
    - ``iqr``: Çeyrekler açıklığı (``Q3 - Q1``)
    - ``skewness``: Yansız örneklem çarpıklık katsayısı (Fisher-Pearson)
    - ``include_outliers=True`` ise ek olarak: ``lower_bound``, ``upper_bound``,
      ``outlier_count``, ``outlier_pct``

    Args:
        df: Analiz edilecek ``pd.DataFrame``.
        columns: Hesaplanacak nicel değişken listesi (varsayılan ``SELECTED_QUANTITATIVE_COLUMNS``).
        include_outliers: ``True`` ise IQR aykırı değer sınırlarını, sayısını ve yüzdesini tabloya ekler.
        iqr_multiplier: Aykırı değer hesabı için IQR çarpanı (varsayılan ``1.5``).
        round_digits: Belirtilirse ondalıklı sütunları ilgili basamak sayısına yuvarlar.

    Returns:
        Satırları değişken adları, sütunları betimsel metrikler olan özet ``pd.DataFrame``.
    """
    prepared = _prepare_quantitative_frame(df, columns)
    rows: list[dict[str, Any]] = []

    for col in prepared.columns:
        clean = prepared[col].dropna()
        n = int(len(clean))

        if n == 0:
            row: dict[str, Any] = {
                "variable": col,
                "n": 0,
                "mean": np.nan,
                "median": np.nan,
                "variance": np.nan,
                "std": np.nan,
                "min": np.nan,
                "q1": np.nan,
                "q2": np.nan,
                "q3": np.nan,
                "max": np.nan,
                "iqr": np.nan,
                "skewness": np.nan,
            }
        else:
            q1 = float(clean.quantile(0.25))
            q2 = float(clean.quantile(0.50))
            q3 = float(clean.quantile(0.75))
            iqr = float(q3 - q1)
            variance = float(clean.var(ddof=1)) if n > 1 else np.nan
            std = float(clean.std(ddof=1)) if n > 1 else np.nan
            skewness = float(clean.skew()) if n > 2 else np.nan

            row = {
                "variable": col,
                "n": n,
                "mean": float(clean.mean()),
                "median": float(clean.median()),
                "variance": variance,
                "std": std,
                "min": float(clean.min()),
                "q1": q1,
                "q2": q2,
                "q3": q3,
                "max": float(clean.max()),
                "iqr": iqr,
                "skewness": skewness,
            }

        if include_outliers:
            outlier_info = detect_series_outliers(clean, iqr_multiplier=iqr_multiplier)
            row.update(
                {
                    "lower_bound": outlier_info["lower_bound"],
                    "upper_bound": outlier_info["upper_bound"],
                    "outlier_count": outlier_info["outlier_count"],
                    "outlier_pct": outlier_info["outlier_pct"],
                }
            )

        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("variable")
    if round_digits is not None:
        float_cols = summary_df.select_dtypes(include=["floating"]).columns
        summary_df[float_cols] = summary_df[float_cols].round(round_digits)
    return summary_df


def compute_covariance_matrix(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    ddof: int = 1,
    method: Literal["pairwise", "complete"] = "pairwise",
    round_digits: int | None = None,
) -> pd.DataFrame:
    """Seçili nicel değişkenler arasındaki örneklem kovaryans matrisini hesaplar.

    Varsayılan ``method="pairwise"`` seçeneği her değişken çifti için ortak geçerli gözlemleri
    kullanır; böylece ``metacritic_score`` değeri eksik olan satırlar diğer değişken çiftlerinin
    (ör. ``price_usd`` ile ``user_review_score``) kovaryans hesabında veri kaybına yol açmaz.

    Args:
        df: Analiz edilecek ``pd.DataFrame``.
        columns: Kovaryans matrisine dahil edilecek nicel sütunlar
            (varsayılan ``SELECTED_QUANTITATIVE_COLUMNS``).
        ddof: Serbestlik derecesi düzeltmesi (örneklem kovaryansı için varsayılan ``1``).
        method: ``"pairwise"`` (çift bazlı tam gözlem) veya ``"complete"`` (satır bazlı tam gözlem).
        round_digits: Belirtilirse matris elemanlarını ilgili basamak sayısına yuvarlar.

    Returns:
        Simetrik örneklem kovaryans matrisi (``pd.DataFrame``).
    """
    prepared = _prepare_quantitative_frame(df, columns)
    if method == "complete":
        cov_df = prepared.dropna().cov(ddof=ddof)
    elif method == "pairwise":
        cov_df = prepared.cov(ddof=ddof)
    else:
        raise ValueError(
            f"Geçersiz method={method!r}. 'pairwise' veya 'complete' kullanılmalıdır."
        )

    if round_digits is not None:
        cov_df = cov_df.round(round_digits)
    return cov_df


def format_summary_for_report(
    summary_df: pd.DataFrame,
    *,
    decimals: int = 3,
) -> pd.DataFrame:
    """Özet betimsel istatistik tablosunu Türkçe değişken ve sütun başlıklarıyla biçimlendirir."""
    formatted = summary_df.copy()
    float_cols = formatted.select_dtypes(include=["floating"]).columns
    formatted[float_cols] = formatted[float_cols].round(decimals)
    formatted.index = pd.Index(
        [VARIABLE_LABELS_TR.get(str(idx), str(idx)) for idx in formatted.index],
        name="Değişken",
    )
    formatted = formatted.rename(columns=SUMMARY_COLUMN_LABELS_TR)
    return formatted


def interpret_numeric_distribution(df: pd.DataFrame, column: str) -> str:
    """Seçilen nicel değişkenin dağılım şeklini (simetrik/çarpık) ve aykırı değer varlığını yorumlar."""
    summary = compute_descriptive_summary(df, columns=[column], include_outliers=True)
    row = summary.loc[column]
    label = VARIABLE_LABELS_TR.get(column, column)
    n = int(row["n"])
    mean_v = float(row["mean"])
    med_v = float(row["median"])
    skew_v = float(row["skewness"])
    iqr_v = float(row["iqr"])
    out_cnt = int(row["outlier_count"])
    out_pct = float(row["outlier_pct"])

    if abs(skew_v) < 0.5:
        shape_desc = "yaklaşık simetrik"
    elif skew_v >= 1.0:
        shape_desc = "belirgin biçimde sağa (pozitif) çarpık"
    elif skew_v > 0.0:
        shape_desc = "hafif sağa (pozitif) çarpık"
    elif skew_v <= -1.0:
        shape_desc = "belirgin biçimde sola (negatif) çarpık"
    else:
        shape_desc = "hafif sola (negatif) çarpık"

    comp = "büyüktür" if mean_v > med_v else ("küçüktür" if mean_v < med_v else "eşittir")
    outlier_note = (
        f"1.5×IQR kuralına göre {out_cnt} aykırı değer (%{out_pct:.2f}) tespit edilmiştir."
        if out_cnt > 0
        else "1.5×IQR sınırları dışında aykırı değer bulunmamaktadır."
    )
    return (
        f"**{label}** (n = {n:,}): Çarpıklık katsayısı {skew_v:.2f} olduğundan dağılım "
        f"**{shape_desc}** yapıdadır. Ortalama ({mean_v:,.2f}), medyandan ({med_v:,.2f}) {comp}; "
        f"çeyrekler açıklığı IQR = {iqr_v:,.2f}'dir. {outlier_note}"
    )


def run_descriptive_analysis(
    cleaned_csv_path: str | Path | None = None,
    *,
    round_digits: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Temizlenmiş veri setini yükleyip özet tablo, aykırı değer tablosu ve kovaryans matrisini döndürür."""
    target_path = (
        Path(cleaned_csv_path)
        if cleaned_csv_path is not None
        else DEFAULT_PROCESSED_PATH
    )
    df = load_cleaned_data(target_path)
    return {
        "summary": compute_descriptive_summary(
            df, include_outliers=True, round_digits=round_digits
        ),
        "outliers": detect_iqr_outliers(df, round_digits=round_digits),
        "covariance": compute_covariance_matrix(df, round_digits=round_digits),
    }


if __name__ == "__main__":
    results = run_descriptive_analysis(round_digits=3)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print("=== BETİMSEL İSTATİSTİKLER VE IQR AYKIRI DEĞER ÖZET TABLOSU ===")
    print(results["summary"])
    print("\n=== DETAYLI IQR AYKIRI DEĞER TABLOSU ===")
    print(results["outliers"])
    print("\n=== ÖRNEKLEM KOVARYANS MATRİSİ (ddof=1) ===")
    print(results["covariance"])
