"""Steam 2026 veri seti için veri ön işleme, tip dönüşümü, özellik türetme ve test bazlı filtreleme modülü.

Bu modül:
1. Ham CSV verisini okur ve sütun veri tiplerini standartlaştırır.
2. Veri seti genelinde geçersiz/bozuk kayıtları (kaldırılmış oyunlar, fiyat-ücretsiz çelişkileri vb.) temizler.
3. İstatistiksel hipotez testlerinde kullanılacak türetilmiş değişkenleri üretir:
   - ``total_reviews``: Toplam kullanıcı inceleme sayısı (``positive_reviews + negative_reviews``)
   - ``user_review_score``: 0–100 ölçeğinde kullanıcı olumlu inceleme puanı
   - ``is_multiplayer``: Çok oyunculu destek göstergesi (0/1)
   - ``is_very_positive``: "Çok Olumlu" inceleme eşiği göstergesi (``user_review_score >= 80`` -> 0/1)
4. Veri kaybını önlemek amacıyla eksik/hatalı alt alanları (ör. ``total_reviews == 0`` veya
   ``metacritic_score`` boş/0 olanlar) yalnızca ilgili hipotez testi öncesinde süzen yardımcı
   filtre fonksiyonları sunar.
5. Temizlenmiş veri setini ``data/processed/steam_cleaned.csv`` olarak kaydeder ve raporlanabilir
   bir ön işleme özeti sözlüğü döndürür.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH: Path = PROJECT_ROOT / "data" / "raw" / "steam_top_games_2026.csv"
DEFAULT_PROCESSED_PATH: Path = PROJECT_ROOT / "data" / "processed" / "steam_cleaned.csv"
DEFAULT_MIN_TOTAL_REVIEWS: int = 1000

BOOL_COLUMNS: tuple[str, ...] = (
    "coming_soon",
    "is_free",
    "platforms_win",
    "platforms_mac",
    "platforms_linux",
)

INT_COLUMNS: tuple[str, ...] = (
    "app_id",
    "discount_pct",
    "recommendations",
    "positive_reviews",
    "negative_reviews",
    "avg_playtime_forever",
    "avg_playtime_2weeks",
    "median_playtime",
    "peak_ccu",
    "required_age",
    "dlc_count",
    "achievements",
)

FLOAT_COLUMNS: tuple[str, ...] = (
    "price_usd",
    "metacritic_score",
)

TEXT_COLUMNS: tuple[str, ...] = (
    "name",
    "developer",
    "publisher",
    "genres",
    "categories",
    "tags",
    "estimated_owners",
    "short_description",
    "header_image",
)

PLACEHOLDER_TEXT_VALUES: frozenset[str] = frozenset(
    {"", "(none)", "none", "null", "nan", "n/a"}
)
REMOVED_APP_NAMES: frozenset[str] = frozenset(
    {"removed", "not available", "deleted", "unreleased"}
)

# Resmi Steam mağaza kategorileri, türleri ve yedek etiketler için çok oyunculu desenleri
_MP_CATEGORY_PATTERN: str = r"Multi-player|Multiplayer|Co-op|PvP|\bMMO\b"
_MP_GENRE_PATTERN: str = r"Massively Multiplayer"
_MP_TAG_FALLBACK_PATTERN: str = r"Multiplayer|Co-op|PvP|MMORPG"


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    """Farklı temsillerdeki (bool, 0/1, 'True'/'False') seriyi güvenli biçimde bool tipine çevirir."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    mapping: dict[Any, bool] = {
        True: True,
        False: False,
        1: True,
        0: False,
        "1": True,
        "0": False,
        "true": True,
        "false": False,
        "yes": True,
        "no": False,
    }
    normalized = series.map(
        lambda val: mapping.get(str(val).strip().lower(), val)
        if pd.notna(val)
        else False
    )
    return normalized.astype(bool)


def load_raw_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Ham Steam CSV dosyasını okur ve DataFrame olarak döndürür.

    Args:
        csv_path: Okunacak ham CSV dosya yolu. Belirtilmezse ``DEFAULT_RAW_PATH`` kullanılır.

    Returns:
        Ham veri setini içeren ``pd.DataFrame``.
    """
    target_path = Path(csv_path) if csv_path is not None else DEFAULT_RAW_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Ham veri dosyası bulunamadı: {target_path}")
    return pd.read_csv(target_path)


def get_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Geriye dönük uyumluluk için ``load_raw_data`` sarmalayıcısı."""
    return load_raw_data(csv_path)


def standardize_column_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ham DataFrame sütunlarının veri tiplerini ve eksik değer temsillerini düzenler.

    - Tarih sütunu (``release_date``) ``datetime64[ns]`` tipine çevrilir.
    - Mantıksal sütunlar ``bool`` tipine dönüştürülür.
    - Sayısal sütunlar ``Int64`` / ``float64`` tiplerine zorlanır; hatalı metinler ``NaN``/``<NA>`` olur.
    - Metin sütunlarındaki kenar boşlukları kırpılır ve ``(none)`` gibi yer tutucular ``pd.NA`` yapılır.
    - ``metacritic_score`` içinde ``0`` olan kayıtlar eksik kabul edilmemekle birlikte tip olarak ``float64`` korunur.

    Args:
        df: Ham ``pd.DataFrame``.

    Returns:
        Veri tipleri standartlaştırılmış kopya ``pd.DataFrame``.
    """
    typed = df.copy()

    # Metin sütunlarını temizle
    for col in TEXT_COLUMNS:
        if col in typed.columns:
            cleaned_str = typed[col].astype("string").str.strip()
            if col != "name":
                mask_placeholder = cleaned_str.str.lower().isin(PLACEHOLDER_TEXT_VALUES)
                cleaned_str = cleaned_str.mask(mask_placeholder, pd.NA)
            else:
                cleaned_str = cleaned_str.mask(cleaned_str.eq(""), pd.NA)
            typed[col] = cleaned_str

    # Çıkış tarihini datetime tipine çevir
    if "release_date" in typed.columns:
        typed["release_date"] = pd.to_datetime(
            typed["release_date"], format="mixed", errors="coerce"
        )

    # Mantıksal sütunlar
    for col in BOOL_COLUMNS:
        if col in typed.columns:
            typed[col] = _coerce_bool_series(typed[col])

    # Tam sayı sütunları (temizlik öncesi bozuk değerleri yakalayabilmek için önce nullable Int64)
    for col in INT_COLUMNS:
        if col in typed.columns:
            numeric_vals = pd.to_numeric(typed[col], errors="coerce")
            typed[col] = numeric_vals.round().astype("Int64")

    # Ondalıklı sayı sütunları
    for col in FLOAT_COLUMNS:
        if col in typed.columns:
            typed[col] = pd.to_numeric(typed[col], errors="coerce").astype("float64")

    return typed


def clean_base_records(
    df: pd.DataFrame,
    *,
    min_total_reviews: int | None = DEFAULT_MIN_TOTAL_REVIEWS,
    drop_zero_reviews: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Tüm veri seti genelinde geçersiz/hatalı olan temel kayıtları eler.

    Not:
        Metacritic puanı boş/0 olan kayıtlar burada silinmez; diğer hipotez testlerinde
        örneklem kaybı yaratmamak için test bazlı filtre fonksiyonlarına bırakılır.
        Varsayılan olarak ``total_reviews > 1000`` eşiği uygulanarak düşük inceleme sayılı
        gürültülü kayıtlar temel temizlikte filtrelenir.

    Args:
        df: ``standardize_column_types`` ile tipleri düzenlenmiş ``pd.DataFrame``.
        min_total_reviews: Kesin alt sınır (``total_reviews > min_total_reviews`` korunur).
            Varsayılan ``1000``. ``None`` verilirse inceleme sayısı eşiği uygulanmaz.
        drop_zero_reviews: ``min_total_reviews is None`` iken ``True`` verilirse yalnızca
            inceleme toplamı 0 olan kayıtları eler.

    Returns:
        ``(temiz_df, elenme_nedenleri_sozlugu)`` ikilisi.
    """
    working = df.copy()
    eliminated_by_reason: dict[str, int] = {}

    def _apply_exclusion(reason: str, bad_mask: pd.Series) -> None:
        nonlocal working
        bad_mask_filled = bad_mask.fillna(True)
        removed_count = int(bad_mask_filled.sum())
        eliminated_by_reason[reason] = removed_count
        if removed_count > 0:
            working = working.loc[~bad_mask_filled].copy()

    # 1. Zorunlu kimlik veya temel sayısal alanları eksik/geçersiz olanlar
    required_numeric = [
        col
        for col in (
            "app_id",
            "price_usd",
            "discount_pct",
            "positive_reviews",
            "negative_reviews",
            "avg_playtime_forever",
            "median_playtime",
        )
        if col in working.columns
    ]
    missing_core_mask = working[required_numeric].isna().any(axis=1)
    if "app_id" in working.columns:
        missing_core_mask = missing_core_mask | (working["app_id"] <= 0)
    _apply_exclusion("missing_or_invalid_core_fields", missing_core_mask)

    # 2. Tekrarlayan app_id kayıtları
    if "app_id" in working.columns:
        dup_mask = working.duplicated(subset=["app_id"], keep="first")
        _apply_exclusion("duplicate_app_id", dup_mask)

    # 3. Henüz çıkmamış (coming_soon == True) oyunlar
    if "coming_soon" in working.columns:
        _apply_exclusion("unreleased_coming_soon", working["coming_soon"])

    # 4. Mağazadan kaldırılmış / geçersiz yer tutucu isimli kayıtlar ("Removed", "not available" vb.)
    if "name" in working.columns:
        invalid_name_mask = working["name"].isna() | working[
            "name"
        ].str.strip().str.lower().isin(REMOVED_APP_NAMES)
        _apply_exclusion("removed_or_placeholder_name", invalid_name_mask)

    # 5. Mantıksal aralık dışı / negatif sayısal değerler
    non_negative_cols = [
        col
        for col in (
            "price_usd",
            "recommendations",
            "positive_reviews",
            "negative_reviews",
            "avg_playtime_forever",
            "avg_playtime_2weeks",
            "median_playtime",
            "peak_ccu",
            "required_age",
            "dlc_count",
            "achievements",
        )
        if col in working.columns
    ]
    out_of_range_mask = pd.Series(False, index=working.index)
    for col in non_negative_cols:
        out_of_range_mask = out_of_range_mask | (working[col].isna()) | (working[col] < 0)

    if "discount_pct" in working.columns:
        out_of_range_mask = (
            out_of_range_mask
            | (working["discount_pct"] < 0)
            | (working["discount_pct"] > 100)
        )

    if "metacritic_score" in working.columns:
        invalid_mc = working["metacritic_score"].notna() & (
            (working["metacritic_score"] < 0) | (working["metacritic_score"] > 100)
        )
        out_of_range_mask = out_of_range_mask | invalid_mc

    _apply_exclusion("out_of_range_numeric_values", out_of_range_mask)

    # 6. Ücretsiz işaretlenip pozitif fiyat taşıyan çelişkili kayıtlar (is_free=True & price_usd>0)
    if "is_free" in working.columns and "price_usd" in working.columns:
        contradictory_free_mask = working["is_free"] & (working["price_usd"] > 0)
        _apply_exclusion("contradictory_free_with_positive_price", contradictory_free_mask)

    # 7. Satıştan kalkmış / fiyatı 0.00 olup is_free=False olan kayıtlar
    if "is_free" in working.columns and "price_usd" in working.columns:
        delisted_zero_price_mask = (~working["is_free"]) & (working["price_usd"] <= 0)
        _apply_exclusion("delisted_non_free_zero_price", delisted_zero_price_mask)

    # 8. Toplam inceleme sayısı eşiği (varsayılan: total_reviews > 1000)
    if {"positive_reviews", "negative_reviews"}.issubset(working.columns):
        total_rev = working["positive_reviews"] + working["negative_reviews"]
        if min_total_reviews is not None:
            low_rev_mask = total_rev <= min_total_reviews
            _apply_exclusion(f"total_reviews_le_{min_total_reviews}", low_rev_mask)
        elif drop_zero_reviews:
            zero_rev_mask = total_rev <= 0
            _apply_exclusion("zero_total_reviews", zero_rev_mask)

    # Temizlik sonrası tam sayı sütunlarını kesin int64 tipine dönüştür
    for col in INT_COLUMNS:
        if col in working.columns:
            working[col] = working[col].astype("int64")

    working = working.reset_index(drop=True)
    return working, eliminated_by_reason


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Analiz ve hipotez testleri için türetilmiş değişkenleri üretir.

    Üretilen değişkenler:
    - ``total_reviews`` (``int64``): ``positive_reviews + negative_reviews``
    - ``user_review_score`` (``float64``, 0–100): ``total_reviews > 0`` ise
      ``(positive_reviews / total_reviews) * 100``, aksi halde ``NaN``.
    - ``is_multiplayer`` (``int64``, 0/1): Resmi ``categories`` veya ``genres`` alanında
      çok oyunculu/co-op/PvP/MMO desteği varsa (veya ``categories`` eksik olduğunda ``tags``
      alanında çok oyunculu etiketi bulunuyorsa) ``1``, aksi halde ``0``.
    - ``is_very_positive`` (``Int64``, 0/1): ``user_review_score >= 80`` ise ``1``,
      ``user_review_score < 80`` ise ``0``, ``user_review_score`` eksik (``NaN``) ise ``<NA>``.

    Args:
        df: Temel temizliği ve tip dönüşümü yapılmış ``pd.DataFrame``.

    Returns:
        Türetilmiş sütunları eklenmiş yeni ``pd.DataFrame``.
    """
    enriched = df.copy()

    pos = pd.to_numeric(enriched["positive_reviews"], errors="coerce").fillna(0)
    neg = pd.to_numeric(enriched["negative_reviews"], errors="coerce").fillna(0)
    total_reviews = (pos + neg).astype("int64")
    enriched["total_reviews"] = total_reviews

    # user_review_score (0-100); total_reviews == 0 için 0 yerine NaN atanır
    enriched["user_review_score"] = np.where(
        total_reviews > 0,
        (pos.astype("float64") / total_reviews.astype("float64")) * 100.0,
        np.nan,
    )

    # is_multiplayer (0/1)
    categories_series = (
        enriched["categories"].fillna("").astype(str)
        if "categories" in enriched.columns
        else pd.Series("", index=enriched.index)
    )
    genres_series = (
        enriched["genres"].fillna("").astype(str)
        if "genres" in enriched.columns
        else pd.Series("", index=enriched.index)
    )
    tags_series = (
        enriched["tags"].fillna("").astype(str)
        if "tags" in enriched.columns
        else pd.Series("", index=enriched.index)
    )
    categories_missing = (
        enriched["categories"].isna()
        if "categories" in enriched.columns
        else pd.Series(True, index=enriched.index)
    )

    mp_from_categories = categories_series.str.contains(
        _MP_CATEGORY_PATTERN, case=False, regex=True
    )
    mp_from_genres = genres_series.str.contains(
        _MP_GENRE_PATTERN, case=False, regex=True
    )
    mp_from_tags_fallback = categories_missing & tags_series.str.contains(
        _MP_TAG_FALLBACK_PATTERN, case=False, regex=True
    )

    enriched["is_multiplayer"] = (
        mp_from_categories | mp_from_genres | mp_from_tags_fallback
    ).astype("int64")

    # is_very_positive (user_review_score >= 80 -> 1, < 80 -> 0, NaN -> <NA>)
    is_vp = pd.Series(pd.NA, index=enriched.index, dtype="Int64")
    valid_score_mask = enriched["user_review_score"].notna()
    is_vp.loc[valid_score_mask] = (
        enriched.loc[valid_score_mask, "user_review_score"] >= 80.0
    ).astype("int64")
    enriched["is_very_positive"] = is_vp

    # has_dlc (dlc_count > 0 -> 1, aksi halde 0)
    if "dlc_count" in enriched.columns:
        dlc = pd.to_numeric(enriched["dlc_count"], errors="coerce").fillna(0)
        enriched["has_dlc"] = (dlc > 0).astype("int64")

    return enriched


def _ensure_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Filtre fonksiyonları ham veri üzerinde çağrılırsa türetilmiş sütunları otomatik tamamlar."""
    required = {
        "total_reviews",
        "user_review_score",
        "is_multiplayer",
        "is_very_positive",
        "has_dlc",
    }
    if not required.issubset(df.columns):
        return add_derived_features(standardize_column_types(df))
    return df


# ---------------------------------------------------------------------------
# Test Bazlı Filtreleme Yardımcı Fonksiyonları
# ---------------------------------------------------------------------------


def filter_valid_reviews(
    df: pd.DataFrame,
    *,
    min_total_reviews: int = 1,
) -> pd.DataFrame:
    """İnceleme tabanlı testler için inceleme toplamı 0 (veya eşik altı) olan kayıtları filtreler.

    ``user_review_score`` ve ``is_very_positive`` kullanan tüm testlerde (tek örneklem ortalama,
    iki bağımsız örneklem ortalama, tek/iki örneklem oran testleri) geçerli inceleme alt kümesini
    üretir ve ``is_very_positive`` sütununu kesin ``int64`` (0/1) tipine çevirir.

    Args:
        df: Temizlenmiş ``pd.DataFrame``.
        min_total_reviews: En az toplam inceleme sayısı eşiği (varsayılan ``1``).

    Returns:
        Geçerli inceleme puanına sahip satırlardan oluşan ``pd.DataFrame``.
    """
    if min_total_reviews < 1:
        raise ValueError("min_total_reviews en az 1 olmalıdır.")

    prepared = _ensure_derived_features(df)
    mask = (
        (prepared["total_reviews"] >= min_total_reviews)
        & prepared["user_review_score"].notna()
        & prepared["user_review_score"].between(0.0, 100.0)
    )
    subset = prepared.loc[mask].copy()
    subset["is_very_positive"] = subset["is_very_positive"].astype("int64")
    return subset.reset_index(drop=True)


def filter_valid_metacritic(df: pd.DataFrame) -> pd.DataFrame:
    """Metacritic puanı boş (``NaN``) veya ``<= 0`` olan kayıtları filtreler."""
    prepared = _ensure_derived_features(df)
    mask = (
        prepared["metacritic_score"].notna()
        & (prepared["metacritic_score"] > 0.0)
        & (prepared["metacritic_score"] <= 100.0)
    )
    return prepared.loc[mask].copy().reset_index(drop=True)


def filter_for_paired_metacritic_test(
    df: pd.DataFrame,
    *,
    min_total_reviews: int = 1,
) -> pd.DataFrame:
    """Bağımlı (eşleştirilmiş) t-testi için hem Metacritic hem kullanıcı puanı geçerli alt kümeyi döndürür.

    Tüm veri setinden Metacritic puanı boş olanları en başta silmek yerine yalnızca bağımlı
    t-testinde (``metacritic_score`` vs ``user_review_score``) bu fonksiyon çağrılarak
    diğer 4 hipotez testinde büyük ölçekli veri kaybı önlenir.

    Args:
        df: Temizlenmiş ``pd.DataFrame``.
        min_total_reviews: Kullanıcı puanı hesaplanabilmesi için minimum inceleme sayısı (varsayılan ``1``).

    Returns:
        Hem ``metacritic_score`` (> 0) hem ``user_review_score`` geçerli eşleştirilmiş ``pd.DataFrame``.
    """
    review_valid = filter_valid_reviews(df, min_total_reviews=min_total_reviews)
    return filter_valid_metacritic(review_valid)


def filter_for_paid_price_test(
    df: pd.DataFrame,
    *,
    max_price: float | None = None,
) -> pd.DataFrame:
    """Ücretli oyun fiyat testleri için ücretsiz ve satıştan kalkmış ($0) oyunları filtreler.

    Steam API'de satıştan kaldırılmış oyunlar ``is_free == False`` ve ``price_usd == 0.0``
    döndürdüğünden, ücretli oyun fiyatı testlerinde yalnızca ``(~is_free) & (price_usd > 0)``
    koşulunu sağlayan gerçek fiyatlı oyunlar alınır.

    Args:
        df: Temizlenmiş ``pd.DataFrame``.
        max_price: İsteğe bağlı üst fiyat sınırı (USD).

    Returns:
        Geçerli pozitif fiyata sahip ücretli oyunlar alt kümesi.
    """
    prepared = _ensure_derived_features(df)
    mask = (~prepared["is_free"]) & prepared["price_usd"].notna() & (prepared["price_usd"] > 0.0)
    if max_price is not None:
        mask = mask & (prepared["price_usd"] <= max_price)
    return prepared.loc[mask].copy().reset_index(drop=True)


def filter_for_playtime_test(
    df: pd.DataFrame,
    *,
    column: str = "avg_playtime_forever",
    min_minutes: int = 1,
) -> pd.DataFrame:
    """Oynanma süresi testleri için 0 dakikalık (ölçülmemiş) veya eksik kayıtları filtreler."""
    prepared = _ensure_derived_features(df)
    if column not in prepared.columns:
        raise KeyError(f"Geçersiz oynanma süresi sütunu: {column}")
    mask = prepared[column].notna() & (prepared[column] >= min_minutes)
    return prepared.loc[mask].copy().reset_index(drop=True)


def filter_for_independent_groups_test(
    df: pd.DataFrame,
    *,
    group_col: str = "is_multiplayer",
    target_col: str = "user_review_score",
    min_total_reviews: int = 1,
    paid_only: bool = False,
    positive_target_only: bool = False,
) -> pd.DataFrame:
    """İki bağımsız örneklem ortalama testi için grup ve hedef değişkene göre temiz alt küme üretir.

    Args:
        df: Temizlenmiş ``pd.DataFrame``.
        group_col: İki grubu tanımlayan sütun adı (ör. ``"is_multiplayer"`` veya ``"is_free"``).
        target_col: Karşılaştırılacak sürekli hedef değişken (ör. ``"user_review_score"``,
            ``"price_usd"``, ``"avg_playtime_forever"``).
        min_total_reviews: Hedef ``user_review_score`` ise minimum inceleme eşiği.
        paid_only: ``True`` ise yalnızca pozitif fiyatlı ücretli oyunları tutar.
        positive_target_only: ``True`` ise hedef değişkeni ``> 0`` olan kayıtları tutar.

    Returns:
        İlgili bağımsız grup testi için temizlenmiş ``pd.DataFrame``.
    """
    subset = _ensure_derived_features(df)
    if group_col not in subset.columns:
        raise KeyError(f"Grup sütunu bulunamadı: {group_col}")
    if target_col not in subset.columns:
        raise KeyError(f"Hedef sütun bulunamadı: {target_col}")

    if target_col == "user_review_score":
        subset = filter_valid_reviews(subset, min_total_reviews=min_total_reviews)
    elif target_col == "metacritic_score":
        subset = filter_valid_metacritic(subset)
    elif target_col == "price_usd" or paid_only:
        subset = filter_for_paid_price_test(subset)

    if paid_only and target_col != "price_usd":
        subset = filter_for_paid_price_test(subset)

    mask = subset[group_col].notna() & subset[target_col].notna()
    if positive_target_only:
        mask = mask & (subset[target_col] > 0)

    return subset.loc[mask].copy().reset_index(drop=True)


def filter_for_proportion_test(
    df: pd.DataFrame,
    *,
    target_col: str = "is_very_positive",
    group_col: str | None = None,
    min_total_reviews: int = 1,
) -> pd.DataFrame:
    """Tek örneklem veya iki örneklem oran testleri için geçerli ikili (0/1 veya bool) alt küme döndürür.

    Args:
        df: Temizlenmiş ``pd.DataFrame``.
        target_col: Oranı test edilecek ikili değişken (ör. ``"is_very_positive"``, ``"is_free"``,
            ``"is_multiplayer"``).
        group_col: İki örneklem oran testi için grup sütunu (ör. ``"is_multiplayer"`` veya ``"is_free"``).
            Tek örneklem oran testi için ``None`` bırakılır.
        min_total_reviews: ``target_col == "is_very_positive"`` olduğunda minimum inceleme eşiği.

    Returns:
        Oran testine hazır ``pd.DataFrame``.
    """
    subset = _ensure_derived_features(df)
    if target_col not in subset.columns:
        raise KeyError(f"Hedef oran sütunu bulunamadı: {target_col}")

    if target_col == "is_very_positive":
        subset = filter_valid_reviews(subset, min_total_reviews=min_total_reviews)

    mask = subset[target_col].notna()
    if group_col is not None:
        if group_col not in subset.columns:
            raise KeyError(f"Grup sütunu bulunamadı: {group_col}")
        if group_col == "is_very_positive":
            subset = filter_valid_reviews(subset, min_total_reviews=min_total_reviews)
            mask = subset[target_col].notna()
        mask = mask & subset[group_col].notna()

    return subset.loc[mask].copy().reset_index(drop=True)


def filter_for_test(
    df: pd.DataFrame,
    test_type: str,
    **kwargs: Any,
) -> pd.DataFrame:
    """Test adına göre uygun test bazlı filtre fonksiyonunu çağıran birleşik yönlendirici.

    Desteklenen ``test_type`` anahtarları:
    - ``"paired_metacritic"`` / ``"paired_t"``: ``filter_for_paired_metacritic_test``
    - ``"valid_reviews"`` / ``"one_sample_review"``: ``filter_valid_reviews``
    - ``"paid_price"`` / ``"one_sample_price"``: ``filter_for_paid_price_test``
    - ``"playtime"``: ``filter_for_playtime_test``
    - ``"independent_t"`` / ``"two_sample_mean"``: ``filter_for_independent_groups_test``
    - ``"one_proportion"`` / ``"two_proportion"`` / ``"proportion"``: ``filter_for_proportion_test``
    """
    normalized = test_type.strip().lower()
    if normalized in {"paired_metacritic", "paired_t", "bagimli_t"}:
        return filter_for_paired_metacritic_test(df, **kwargs)
    if normalized in {"valid_reviews", "one_sample_review", "reviews"}:
        return filter_valid_reviews(df, **kwargs)
    if normalized in {"paid_price", "one_sample_price", "price"}:
        return filter_for_paid_price_test(df, **kwargs)
    if normalized in {"playtime", "oynanma_suresi"}:
        return filter_for_playtime_test(df, **kwargs)
    if normalized in {"independent_t", "two_sample_mean", "bagimsiz_t"}:
        return filter_for_independent_groups_test(df, **kwargs)
    if normalized in {"one_proportion", "two_proportion", "proportion", "oran"}:
        return filter_for_proportion_test(df, **kwargs)
    raise ValueError(f"Bilinmeyen test_type değeri: {test_type!r}")


# ---------------------------------------------------------------------------
# Kayıt, Yükleme ve Raporlanabilir Ön İşleme Hattı
# ---------------------------------------------------------------------------


def save_cleaned_data(
    df: pd.DataFrame,
    output_path: str | Path | None = None,
) -> Path:
    """Temizlenmiş DataFrame'i ``data/processed/steam_cleaned.csv`` yoluna kaydeder."""
    target_path = Path(output_path) if output_path is not None else DEFAULT_PROCESSED_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_path, index=False, encoding="utf-8")
    return target_path


def load_cleaned_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Kaydedilmiş ``steam_cleaned.csv`` dosyasını okur ve sütun veri tiplerini geri yükler."""
    target_path = Path(csv_path) if csv_path is not None else DEFAULT_PROCESSED_PATH
    if not target_path.exists():
        raise FileNotFoundError(
            f"Temizlenmiş veri dosyası bulunamadı: {target_path}. "
            "Önce run_preprocessing() fonksiyonunu çalıştırın."
        )
    raw_cleaned = pd.read_csv(target_path)
    typed = standardize_column_types(raw_cleaned)
    for col in INT_COLUMNS:
        if col in typed.columns and typed[col].notna().all():
            typed[col] = typed[col].astype("int64")
    if "total_reviews" in typed.columns:
        typed["total_reviews"] = pd.to_numeric(
            typed["total_reviews"], errors="coerce"
        ).astype("int64")
    if "user_review_score" in typed.columns:
        typed["user_review_score"] = pd.to_numeric(
            typed["user_review_score"], errors="coerce"
        ).astype("float64")
    if "is_multiplayer" in typed.columns:
        typed["is_multiplayer"] = pd.to_numeric(
            typed["is_multiplayer"], errors="coerce"
        ).astype("int64")
    if "is_very_positive" in typed.columns:
        typed["is_very_positive"] = (
            pd.to_numeric(typed["is_very_positive"], errors="coerce")
            .round()
            .astype("Int64")
        )
    if "has_dlc" in typed.columns:
        typed["has_dlc"] = pd.to_numeric(
            typed["has_dlc"], errors="coerce"
        ).astype("int64")
    return typed


def build_preprocessing_summary(
    *,
    input_rows: int,
    cleaned_df: pd.DataFrame,
    eliminated_by_reason: dict[str, int],
    raw_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Ön işleme adımlarının raporlanabilir özet sözlüğünü oluşturur."""
    output_rows = int(len(cleaned_df))
    eliminated_rows = int(input_rows - output_rows)
    retention_rate_pct = (
        round((output_rows / input_rows) * 100.0, 2) if input_rows > 0 else 0.0
    )

    zero_review_rows = int((cleaned_df["total_reviews"] <= 0).sum())
    missing_or_zero_metacritic_rows = int(
        (
            cleaned_df["metacritic_score"].isna()
            | (cleaned_df["metacritic_score"] <= 0)
        ).sum()
    )
    unpriced_non_free_rows = int(
        ((~cleaned_df["is_free"]) & (cleaned_df["price_usd"] <= 0)).sum()
    )
    zero_playtime_rows = int((cleaned_df["avg_playtime_forever"] <= 0).sum())

    valid_reviews_df = filter_valid_reviews(cleaned_df)
    paired_mc_df = filter_for_paired_metacritic_test(cleaned_df)
    paid_price_df = filter_for_paid_price_test(cleaned_df)
    playtime_df = filter_for_playtime_test(cleaned_df)

    return {
        "raw_path": str(raw_path),
        "output_path": str(output_path),
        "input_rows": input_rows,
        "output_rows": output_rows,
        "eliminated_rows": eliminated_rows,
        "retention_rate_pct": retention_rate_pct,
        "eliminated_by_reason": eliminated_by_reason,
        "deferred_to_test_filters": {
            "zero_total_reviews": zero_review_rows,
            "missing_or_zero_metacritic": missing_or_zero_metacritic_rows,
            "unpriced_non_free_games": unpriced_non_free_rows,
            "zero_avg_playtime": zero_playtime_rows,
        },
        "test_subset_sizes": {
            "full_cleaned": output_rows,
            "valid_reviews": int(len(valid_reviews_df)),
            "paired_metacritic_and_reviews": int(len(paired_mc_df)),
            "paid_positive_price": int(len(paid_price_df)),
            "positive_playtime": int(len(playtime_df)),
        },
        "derived_feature_summary": {
            "derived_columns": [
                "total_reviews",
                "user_review_score",
                "is_multiplayer",
                "is_very_positive",
                "has_dlc",
            ],
            "user_review_score_mean": round(
                float(valid_reviews_df["user_review_score"].mean()), 4
            )
            if len(valid_reviews_df) > 0
            else None,
            "multiplayer_count": int((cleaned_df["is_multiplayer"] == 1).sum()),
            "singleplayer_only_count": int((cleaned_df["is_multiplayer"] == 0).sum()),
            "very_positive_count": int((valid_reviews_df["is_very_positive"] == 1).sum()),
            "not_very_positive_count": int(
                (valid_reviews_df["is_very_positive"] == 0).sum()
            ),
        },
    }


def preprocess_dataset(
    raw_path: str | Path | None = None,
    output_path: str | Path | None = None,
    *,
    save: bool = True,
    min_total_reviews: int | None = DEFAULT_MIN_TOTAL_REVIEWS,
    drop_zero_reviews: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ham veriyi okur, tipleri düzenler, temel temizlik ve özellik türetmeyi yapıp kaydeder.

    Args:
        raw_path: Ham CSV dosya yolu (varsayılan ``data/raw/steam_top_games_2026.csv``).
        output_path: Temiz CSV kayıt yolu (varsayılan ``data/processed/steam_cleaned.csv``).
        save: ``True`` ise temiz çıktıyı CSV olarak diske yazar.
        min_total_reviews: Yalnızca ``total_reviews > min_total_reviews`` oyunları tutar
            (varsayılan ``1000``). ``None`` ise eşik uygulanmaz.
        drop_zero_reviews: ``min_total_reviews is None`` iken ``True`` ise yalnızca inceleme
            toplamı 0 olan kayıtları siler.

    Returns:
        ``(cleaned_df, summary_dict)`` ikilisi.
    """
    resolved_raw = Path(raw_path) if raw_path is not None else DEFAULT_RAW_PATH
    resolved_out = (
        Path(output_path) if output_path is not None else DEFAULT_PROCESSED_PATH
    )

    raw_df = load_raw_data(resolved_raw)
    input_rows = int(len(raw_df))

    typed_df = standardize_column_types(raw_df)
    cleaned_base_df, eliminated_by_reason = clean_base_records(
        typed_df,
        min_total_reviews=min_total_reviews,
        drop_zero_reviews=drop_zero_reviews,
    )
    cleaned_df = add_derived_features(cleaned_base_df)

    if save:
        save_cleaned_data(cleaned_df, resolved_out)

    summary = build_preprocessing_summary(
        input_rows=input_rows,
        cleaned_df=cleaned_df,
        eliminated_by_reason=eliminated_by_reason,
        raw_path=resolved_raw,
        output_path=resolved_out,
    )
    return cleaned_df, summary


def run_preprocessing(
    raw_path: str | Path | None = None,
    output_path: str | Path | None = None,
    *,
    min_total_reviews: int | None = DEFAULT_MIN_TOTAL_REVIEWS,
    drop_zero_reviews: bool = False,
) -> dict[str, Any]:
    """Ön işleme hattını çalıştırır, ``steam_cleaned.csv`` dosyasını kaydeder ve özet sözlüğü döndürür."""
    _, summary = preprocess_dataset(
        raw_path=raw_path,
        output_path=output_path,
        save=True,
        min_total_reviews=min_total_reviews,
        drop_zero_reviews=drop_zero_reviews,
    )
    return summary


if __name__ == "__main__":
    report = run_preprocessing()
    print(json.dumps(report, indent=2, ensure_ascii=False))
