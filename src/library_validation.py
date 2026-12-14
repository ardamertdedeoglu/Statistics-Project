"""Manuel hipotez testlerinin hazır kütüphanelerle doğrulandığı ve varsayımların kontrol edildiği modül.

Bu modül:
1. ``src/manual_tests.py`` içindeki beş testi aynı verilerle ``scipy.stats``
   (``ttest_1samp``, ``ttest_ind``, ``ttest_rel``) ve ``statsmodels.stats.proportion``
   (``proportions_ztest``) fonksiyonlarına verir ve sonuçları yan yana koyan bir
   doğrulama (fark) tablosu üretir.
2. Varsayım kontrollerini otomatik hesaplar:
   - Bağımsız t-testi için Levene varyans eşitliği testi (Welch / Student seçimi),
   - Oran testleri için n·p ≥ 10 (veya ≥ 5) normal yaklaşım koşulu,
   - t-testleri için örneklem büyüklüğü, çarpıklık ve Merkezi Limit Teoremi (CLT) notu.
3. Projedeki beş araştırma sorusunun girdilerini ``src/preprocessing.py`` içindeki test bazlı
   filtrelerle hazırlayıp tüm doğrulamaları tek çağrıda çalıştırır (``run_all_validations``).

Kütüphane ayarlarıyla ilgili kritik notlar (manuel formüllerle birebir uyum için):
- ``ttest_ind``: ``equal_var=False`` Welch, ``equal_var=True`` Student (birleştirilmiş varyans).
- ``proportions_ztest`` (tek örneklem): varsayılan ``prop_var=False`` standart hatayı örneklem
  oranı p̂ ile hesaplar; ders formülü H0 altındaki p0'ı kullandığından ``prop_var=p0`` verilir.
- ``proportions_ztest`` (iki örneklem): varsayılan olarak birleştirilmiş oran (p̂_pooled) kullanır.
- Kuyruk adları: scipy ``two-sided / greater / less``, statsmodels ``two-sided / larger / smaller``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from src.manual_tests import (
    DEFAULT_ALPHAS,
    independent_two_sample_t_test,
    normalize_tail,
    one_proportion_z_test,
    one_sample_t_test,
    paired_sample_t_test,
    two_proportion_z_test,
)
from src.preprocessing import (
    filter_for_independent_groups_test,
    filter_for_paired_metacritic_test,
    filter_for_proportion_test,
    filter_valid_metacritic,
    load_cleaned_data,
)

ArrayLike = Sequence[float] | np.ndarray | pd.Series

# Karşılaştırma toleransları: np.isclose(manuel, kütüphane, rtol, atol)
DEFAULT_RTOL: float = 1e-6
DEFAULT_ATOL: float = 1e-9

# Levene testi için anlamlılık düzeyi (Welch / Student seçimi)
LEVENE_ALPHA: float = 0.05

# CLT için pratik alt sınır
CLT_MIN_N: int = 30

_STATSMODELS_TAIL: dict[str, str] = {
    "two-sided": "two-sided",
    "greater": "larger",
    "less": "smaller",
}

METRIC_LABELS_TR: dict[str, str] = {
    "statistic": "Test İstatistiği",
    "p_value": "p-Değeri",
    "df": "Serbestlik Derecesi",
}


# ---------------------------------------------------------------------------
# Yardımcı Fonksiyonlar
# ---------------------------------------------------------------------------


def _clean(data: ArrayLike) -> np.ndarray:
    arr = np.asarray(pd.to_numeric(pd.Series(data), errors="coerce"), dtype=float)
    return arr[~np.isnan(arr)]


def _clean_pairs(x1: ArrayLike, x2: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(pd.to_numeric(pd.Series(x1), errors="coerce"), dtype=float)
    b = np.asarray(pd.to_numeric(pd.Series(x2), errors="coerce"), dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    return a[mask], b[mask]


def _scipy_df(result: Any) -> float | None:
    """scipy sonuç nesnesindeki serbestlik derecesini (varsa) döndürür."""
    df = getattr(result, "df", None)
    return None if df is None else float(df)


def compare_results(
    manual: dict[str, Any],
    library: dict[str, Any],
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> pd.DataFrame:
    """Manuel ve kütüphane sonuçlarını metrik bazında yan yana koyan fark tablosu üretir.

    Sütunlar: Metrik, Manuel, Kütüphane, Mutlak Fark, Uyumlu (np.isclose).
    """
    rows = []
    for key in ("statistic", "p_value", "df"):
        manual_value = manual.get(key)
        library_value = library.get(key)
        if manual_value is None or library_value is None:
            continue
        diff = abs(float(manual_value) - float(library_value))
        rows.append(
            {
                "Metrik": METRIC_LABELS_TR[key],
                "Manuel": float(manual_value),
                "Kütüphane": float(library_value),
                "Mutlak Fark": diff,
                "Uyumlu": bool(np.isclose(manual_value, library_value, rtol=rtol, atol=atol)),
            }
        )
    return pd.DataFrame(rows)


def _package(
    test_key: str,
    manual: dict[str, Any],
    library: dict[str, Any],
    assumptions: dict[str, Any],
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    comparison = compare_results(manual, library, rtol=rtol, atol=atol)
    return {
        "test": test_key,
        "test_label": manual["test_label"],
        "manual": manual,
        "library": library,
        "comparison": comparison,
        "all_match": bool(comparison["Uyumlu"].all()),
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# Varsayım Kontrolleri
# ---------------------------------------------------------------------------


def check_sample_size_and_shape(data: ArrayLike, name: str = "örneklem") -> dict[str, Any]:
    """t-testleri için örneklem büyüklüğü, çarpıklık ve CLT değerlendirmesi.

    Shapiro–Wilk testi bilgi amaçlı raporlanır; büyük n'de küçük sapmaları bile
    reddettiği için karar CLT (n ≥ 30) üzerinden verilir.
    """
    x = _clean(data)
    n = int(x.size)
    skewness = float(stats.skew(x, bias=False)) if n > 2 else float("nan")
    shapiro_p = float(stats.shapiro(x).pvalue) if 3 <= n <= 5000 else float("nan")
    clt_ok = n >= CLT_MIN_N

    if clt_ok:
        note = (
            f"{name}: n = {n} ≥ {CLT_MIN_N} olduğundan Merkezi Limit Teoremi gereği örneklem "
            "ortalamasının dağılımı yaklaşık normal kabul edilir"
        )
        if abs(skewness) > 1:
            note += f" (veri belirgin çarpık, çarpıklık = {skewness:.2f})."
        else:
            note += "."
    else:
        note = (
            f"{name}: n = {n} < {CLT_MIN_N}; normallik varsayımı Q-Q grafiği / Shapiro–Wilk "
            "ile ayrıca değerlendirilmelidir."
        )

    return {
        "name": name,
        "n": n,
        "skewness": skewness,
        "shapiro_p_value": shapiro_p,
        "clt_ok": bool(clt_ok),
        "note": note,
    }


def check_equal_variance(
    group1: ArrayLike,
    group2: ArrayLike,
    *,
    alpha: float = LEVENE_ALPHA,
    center: str = "mean",
) -> dict[str, Any]:
    """Levene varyans eşitliği testi (H0: σ1² = σ2²).

    ``center="mean"`` klasik Levene testidir (``"median"`` Brown–Forsythe varyantı).
    H0 reddedilirse Welch t-testi, reddedilemezse Student t-testi önerilir.
    """
    x1, x2 = _clean(group1), _clean(group2)
    result = stats.levene(x1, x2, center=center)
    var1, var2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))
    equal = bool(result.pvalue >= alpha)
    return {
        "levene_statistic": float(result.statistic),
        "levene_p_value": float(result.pvalue),
        "alpha": alpha,
        "var1": var1,
        "var2": var2,
        "variance_ratio": max(var1, var2) / min(var1, var2) if min(var1, var2) > 0 else float("inf"),
        "equal_variance": equal,
        "recommended_equal_var": equal,
        "recommended_test": "Student t-testi" if equal else "Welch t-testi",
        "note": (
            f"Levene testi p = {result.pvalue:.4g} "
            + (f"≥ {alpha}: varyanslar eşit kabul edilir, Student t-testi uygulanır."
               if equal else
               f"< {alpha}: varyanslar eşit değildir, Welch t-testi uygulanır.")
        ),
    }


def check_one_proportion_conditions(n: int, p0: float, threshold: int = 10) -> dict[str, Any]:
    """Tek oran z-testi için n·p0 ≥ eşik ve n·(1 - p0) ≥ eşik koşulu."""
    np0, nq0 = n * p0, n * (1.0 - p0)
    ok = bool(np0 >= threshold and nq0 >= threshold)
    return {
        "n_p0": np0,
        "n_1_minus_p0": nq0,
        "threshold": threshold,
        "normal_approx_ok": ok,
        "note": (
            f"n·p0 = {np0:.1f}, n·(1 - p0) = {nq0:.1f} "
            + (f"(her ikisi ≥ {threshold}): normal yaklaşım geçerlidir."
               if ok else f"(en az biri < {threshold}): normal yaklaşım şüphelidir.")
        ),
    }


def check_two_proportion_conditions(
    s1: int, n1: int, s2: int, n2: int, threshold: int = 10
) -> dict[str, Any]:
    """İki oran z-testi için her grupta n·p̂ ≥ eşik ve n·(1 - p̂) ≥ eşik koşulu."""
    counts = {
        "n1_p1": float(s1),
        "n1_1_minus_p1": float(n1 - s1),
        "n2_p2": float(s2),
        "n2_1_minus_p2": float(n2 - s2),
    }
    ok = bool(min(counts.values()) >= threshold)
    return {
        **counts,
        "threshold": threshold,
        "normal_approx_ok": ok,
        "note": (
            f"Başarı / başarısızlık sayıları: grup 1 = {s1} / {n1 - s1}, grup 2 = {s2} / {n2 - s2} "
            + (f"(tümü ≥ {threshold}): normal yaklaşım geçerlidir."
               if ok else f"(en az biri < {threshold}): normal yaklaşım şüphelidir.")
        ),
    }


# ---------------------------------------------------------------------------
# Kütüphane Hesaplamaları
# ---------------------------------------------------------------------------


def library_one_sample_t(data: ArrayLike, mu0: float, tail: str = "two-sided") -> dict[str, Any]:
    """``scipy.stats.ttest_1samp`` ile tek örneklem t-testi."""
    x = _clean(data)
    result = stats.ttest_1samp(x, popmean=mu0, alternative=normalize_tail(tail))
    return {
        "function": "scipy.stats.ttest_1samp",
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "df": _scipy_df(result) if _scipy_df(result) is not None else float(x.size - 1),
    }


def library_one_proportion_z(successes: int, n: int, p0: float, tail: str = "two-sided") -> dict[str, Any]:
    """``statsmodels`` ``proportions_ztest`` ile tek oran z-testi (SE için ``prop_var=p0``)."""
    stat, p_value = proportions_ztest(
        count=int(successes),
        nobs=int(n),
        value=p0,
        alternative=_STATSMODELS_TAIL[normalize_tail(tail)],
        prop_var=p0,
    )
    return {
        "function": "statsmodels.stats.proportion.proportions_ztest (prop_var=p0)",
        "statistic": float(stat),
        "p_value": float(p_value),
        "df": None,
    }


def library_independent_t(
    group1: ArrayLike, group2: ArrayLike, tail: str = "two-sided", equal_var: bool = False
) -> dict[str, Any]:
    """``scipy.stats.ttest_ind`` ile bağımsız iki örneklem t-testi (Welch / Student)."""
    result = stats.ttest_ind(
        _clean(group1), _clean(group2), equal_var=equal_var, alternative=normalize_tail(tail)
    )
    return {
        "function": f"scipy.stats.ttest_ind (equal_var={equal_var})",
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "df": _scipy_df(result),
    }


def library_paired_t(
    x1: ArrayLike, x2: ArrayLike, tail: str = "two-sided", *, d0: float = 0.0
) -> dict[str, Any]:
    """``scipy.stats.ttest_rel`` ile bağımlı iki örneklem t-testi (H0: μd = d0)."""
    a, b = _clean_pairs(x1, x2)
    result = stats.ttest_rel(a - float(d0), b, alternative=normalize_tail(tail))
    func_label = (
        "scipy.stats.ttest_rel"
        if d0 == 0.0
        else f"scipy.stats.ttest_rel (d0={d0:g})"
    )
    return {
        "function": func_label,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "df": _scipy_df(result) if _scipy_df(result) is not None else float(a.size - 1),
    }


def library_two_proportion_z(
    s1: int, n1: int, s2: int, n2: int, tail: str = "two-sided"
) -> dict[str, Any]:
    """``statsmodels`` ``proportions_ztest`` ile iki oran z-testi (birleştirilmiş oran)."""
    stat, p_value = proportions_ztest(
        count=np.array([int(s1), int(s2)]),
        nobs=np.array([int(n1), int(n2)]),
        value=0.0,
        alternative=_STATSMODELS_TAIL[normalize_tail(tail)],
    )
    return {
        "function": "statsmodels.stats.proportion.proportions_ztest (pooled)",
        "statistic": float(stat),
        "p_value": float(p_value),
        "df": None,
    }


# ---------------------------------------------------------------------------
# Manuel vs. Kütüphane Doğrulamaları
# ---------------------------------------------------------------------------


def validate_one_sample_t(
    data: ArrayLike,
    mu0: float,
    tail: str = "two-sided",
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    manual = one_sample_t_test(data, mu0, tail, alphas)
    library = library_one_sample_t(data, mu0, tail)
    assumptions = check_sample_size_and_shape(data, "Örneklem")
    return _package("one_sample_t", manual, library, assumptions, rtol=rtol, atol=atol)


def validate_one_proportion_z(
    successes: int,
    n: int,
    p0: float,
    tail: str = "two-sided",
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    manual = one_proportion_z_test(successes, n, p0, tail, alphas)
    library = library_one_proportion_z(successes, n, p0, tail)
    assumptions = check_one_proportion_conditions(n, p0)
    return _package("one_proportion_z", manual, library, assumptions, rtol=rtol, atol=atol)


def validate_independent_t(
    group1: ArrayLike,
    group2: ArrayLike,
    tail: str = "two-sided",
    equal_var: bool | None = None,
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    """Bağımsız t-testi doğrulaması.

    ``equal_var=None`` ise Welch / Student seçimi Levene testinin sonucuna göre otomatik yapılır.
    """
    levene = check_equal_variance(group1, group2)
    chosen_equal_var = levene["recommended_equal_var"] if equal_var is None else bool(equal_var)
    manual = independent_two_sample_t_test(group1, group2, tail, chosen_equal_var, alphas)
    library = library_independent_t(group1, group2, tail, chosen_equal_var)
    assumptions = {
        "equal_variance": levene,
        "equal_var_used": chosen_equal_var,
        "equal_var_source": "Levene testi" if equal_var is None else "Kullanıcı seçimi",
        "group1": check_sample_size_and_shape(group1, "Grup 1"),
        "group2": check_sample_size_and_shape(group2, "Grup 2"),
    }
    return _package("independent_two_sample_t", manual, library, assumptions, rtol=rtol, atol=atol)


def validate_paired_t(
    x1: ArrayLike,
    x2: ArrayLike,
    tail: str = "two-sided",
    *,
    d0: float = 0.0,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    """Bağımlı t-testi doğrulaması; varsayım kontrolü fark serisi (d) üzerinde yapılır."""
    manual = paired_sample_t_test(x1, x2, tail, alphas, d0=d0)
    library = library_paired_t(x1, x2, tail, d0=d0)
    a, b = _clean_pairs(x1, x2)
    assumptions = check_sample_size_and_shape(a - b, "Fark serisi (d)")
    return _package("paired_t", manual, library, assumptions, rtol=rtol, atol=atol)


def validate_two_proportion_z(
    s1: int,
    n1: int,
    s2: int,
    n2: int,
    tail: str = "two-sided",
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    manual = two_proportion_z_test(s1, n1, s2, n2, tail, alphas)
    library = library_two_proportion_z(s1, n1, s2, n2, tail)
    assumptions = check_two_proportion_conditions(s1, n1, s2, n2)
    return _package("two_proportion_z", manual, library, assumptions, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Projedeki 5 Testin Girdileri ve Toplu Doğrulama
# ---------------------------------------------------------------------------


def build_test_inputs(
    df: pd.DataFrame,
    *,
    mu0_metacritic: float = 75.0,
    p0_free: float = 0.50,
    d0_paired: float = 0.0,
    independent_metric: str = "log_playtime",
    two_prop_group: str = "has_dlc",
    tails: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Beş araştırma sorusunun test girdilerini ``preprocessing`` filtreleriyle hazırlar.

    Varsayılan test senaryoları (eşik değerleri veri incelenmeden, dış referanslara göre
    önceden belirlenmiştir; karar çeşitliliği için ayarlanmamıştır):
    1. Tek örneklem t-testi (sağ kuyruk): Metacritic ortalaması 75'ten (Metacritic 'genel olarak
       olumlu' alt sınırı) büyük mü?
    2. Tek örneklem oran z-testi (sol kuyruk): Ücretsiz oyun oranı %50'den (çoğunluk sınırı) küçük mü?
    3. Bağımsız iki örneklem Welch t-testi (çift yönlü): Ücretsiz vs. ücretli oyunların
       ``log(playtime)`` (veya ``user_review_score``) ortalamaları farklı mı?
    4. Bağımlı iki örneklem t-testi (çift yönlü, H0: μd = 0): Aynı oyun için kullanıcı
       puanı ile Metacritic puanı arasında ortalama fark var mı?
    5. İki örneklem oran z-testi (çift yönlü): DLC içeren (``has_dlc``) oyunlarda yüksek
       puanlı (≥ 80) oranı, DLC içermeyenlerden farklı mı? (isteğe bağlı ``is_free``)

    Döndürülen sözlük: ``{test_anahtarı: {"kwargs": ..., "n": ..., "description": ...}}``.
    """
    tail_map = {
        "one_sample_t": "greater",
        "one_proportion_z": "less",
        "independent_two_sample_t": "two-sided",
        "paired_t": "two-sided",
        "two_proportion_z": "two-sided",
    }
    if tails:
        tail_map.update({k: normalize_tail(v) for k, v in tails.items()})

    # 1. Metacritic puanı > 75 mi? (tek yönlü, sağ kuyruk)
    metacritic = filter_valid_metacritic(df)

    # 2. Ücretsiz oyun oranı %50'den küçük mü? (tüm veri, tek yönlü sol kuyruk)
    free_df = filter_for_proportion_test(df, target_col="is_free")
    free_successes = int(free_df["is_free"].astype(bool).sum())

    # 3. Ücretsiz (1) vs. ücretli (2) oyunlar: log(playtime) veya user_review_score (Welch)
    if independent_metric == "user_review_score":
        ind_df = filter_for_independent_groups_test(
            df,
            group_col="is_free",
            target_col="user_review_score",
        )
        ind_free = ind_df.loc[ind_df["is_free"].astype(bool), "user_review_score"].to_numpy()
        ind_paid = ind_df.loc[~ind_df["is_free"].astype(bool), "user_review_score"].to_numpy()
        ind_desc = "Kullanıcı inceleme puanı (user_review_score): ücretsiz (1) vs. ücretli (2)"
    elif independent_metric == "log_playtime":
        ind_df = filter_for_independent_groups_test(
            df,
            group_col="is_free",
            target_col="avg_playtime_forever",
            positive_target_only=True,
        )
        ind_free = np.log(
            ind_df.loc[ind_df["is_free"].astype(bool), "avg_playtime_forever"].to_numpy(dtype=float)
        )
        ind_paid = np.log(
            ind_df.loc[~ind_df["is_free"].astype(bool), "avg_playtime_forever"].to_numpy(dtype=float)
        )
        ind_desc = "Log oynanma süresi ln(avg_playtime_forever): ücretsiz (1) vs. ücretli (2)"
    else:
        raise ValueError(
            f"Geçersiz independent_metric={independent_metric!r}. "
            "'log_playtime' veya 'user_review_score' olmalıdır."
        )

    # 4. Metacritic vs. kullanıcı olumlu inceleme puanı (eşleştirilmiş)
    paired = filter_for_paired_metacritic_test(df)

    # 5. İki örneklem oran z-testi: "Yüksek Puanlı / Çok Olumlu" (≥ 80) oranı
    if two_prop_group == "has_dlc":
        vp = filter_for_proportion_test(df, target_col="is_very_positive", group_col="has_dlc")
        grp1_vp = vp.loc[vp["has_dlc"].astype(bool), "is_very_positive"]
        grp2_vp = vp.loc[~vp["has_dlc"].astype(bool), "is_very_positive"]
        two_prop_desc = "'Yüksek Puanlı' (≥ 80) oranı: DLC'li (1) vs. DLC'siz (2)"
    elif two_prop_group == "is_free":
        vp = filter_for_proportion_test(df, target_col="is_very_positive", group_col="is_free")
        grp1_vp = vp.loc[vp["is_free"].astype(bool), "is_very_positive"]
        grp2_vp = vp.loc[~vp["is_free"].astype(bool), "is_very_positive"]
        two_prop_desc = "'Yüksek Puanlı' (≥ 80) oranı: ücretsiz (1) vs. ücretli (2)"
    else:
        raise ValueError(
            f"Geçersiz two_prop_group={two_prop_group!r}. 'has_dlc' veya 'is_free' olmalıdır."
        )

    return {
        "one_sample_t": {
            "kwargs": {
                "data": metacritic["metacritic_score"].to_numpy(),
                "mu0": mu0_metacritic,
                "tail": tail_map["one_sample_t"],
            },
            "n": int(len(metacritic)),
            "description": f"Metacritic puanı (metacritic_score > 0): ortalama {mu0_metacritic:g} puanından büyük mü?",
        },
        "one_proportion_z": {
            "kwargs": {
                "successes": free_successes,
                "n": int(len(free_df)),
                "p0": p0_free,
                "tail": tail_map["one_proportion_z"],
            },
            "n": int(len(free_df)),
            "description": f"Ücretsiz (is_free) oyunların oranı: %{p0_free * 100:g}'den küçük mü?",
        },
        "independent_two_sample_t": {
            "kwargs": {
                "group1": ind_free,
                "group2": ind_paid,
                "tail": tail_map["independent_two_sample_t"],
                "equal_var": False,
            },
            "n": int(len(ind_free) + len(ind_paid)),
            "description": ind_desc,
        },
        "paired_t": {
            "kwargs": {
                "x1": paired["user_review_score"].to_numpy(),
                "x2": paired["metacritic_score"].to_numpy(),
                "tail": tail_map["paired_t"],
                "d0": d0_paired,
            },
            "n": int(len(paired)),
            "description": (
                f"Kullanıcı puanı (1) − Metacritic puanı (2): ortalama fark {d0_paired:g} puandan farklı mı?"
            ),
        },
        "two_proportion_z": {
            "kwargs": {
                "s1": int(grp1_vp.sum()),
                "n1": int(len(grp1_vp)),
                "s2": int(grp2_vp.sum()),
                "n2": int(len(grp2_vp)),
                "tail": tail_map["two_proportion_z"],
            },
            "n": int(len(vp)),
            "description": two_prop_desc,
        },
    }


_VALIDATORS = {
    "one_sample_t": validate_one_sample_t,
    "one_proportion_z": validate_one_proportion_z,
    "independent_two_sample_t": validate_independent_t,
    "paired_t": validate_paired_t,
    "two_proportion_z": validate_two_proportion_z,
}


def run_all_validations(
    df: pd.DataFrame | None = None,
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    **input_kwargs: Any,
) -> dict[str, dict[str, Any]]:
    """Beş testin tamamı için manuel vs. kütüphane doğrulamasını çalıştırır.

    Args:
        df: Temizlenmiş veri; ``None`` ise ``data/processed/steam_cleaned.csv`` okunur.
        alphas: Karar verilecek anlamlılık düzeyleri.
        **input_kwargs: ``build_test_inputs`` parametreleri (``mu0_metacritic``, ``p0_free``, ``d0_paired``, ``independent_metric``, ``two_prop_group``, ``tails``).
    """
    data = load_cleaned_data() if df is None else df
    inputs = build_test_inputs(data, **input_kwargs)
    results: dict[str, dict[str, Any]] = {}
    for key, spec in inputs.items():
        result = _VALIDATORS[key](**spec["kwargs"], alphas=alphas)
        result["description"] = spec["description"]
        results[key] = result
    return results


def build_validation_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Tüm testlerin manuel vs. kütüphane karşılaştırmasını tek tabloda birleştirir."""
    frames = []
    for result in results.values():
        frame = result["comparison"].copy()
        frame.insert(0, "Test", result["test_label"])
        frame.insert(1, "Kütüphane Fonksiyonu", result["library"]["function"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_decision_matrix(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Beş testin α = 0.01 / 0.05 / 0.10 karar matrisini (satır: test, sütun: α) üretir."""
    rows = []
    for result in results.values():
        manual = result["manual"]
        row: dict[str, Any] = {
            "Test": manual["test_label"],
            "Yön": manual["tail_label"],
            "İstatistik": round(manual["statistic"], 4),
            "p-Değeri": manual["p_value"],
        }
        for item in manual["decisions"]:
            row[f"α = {item['alpha']:.2f}"] = item["decision"]
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "compare_results",
    "check_sample_size_and_shape",
    "check_equal_variance",
    "check_one_proportion_conditions",
    "check_two_proportion_conditions",
    "library_one_sample_t",
    "library_one_proportion_z",
    "library_independent_t",
    "library_paired_t",
    "library_two_proportion_z",
    "validate_one_sample_t",
    "validate_one_proportion_z",
    "validate_independent_t",
    "validate_paired_t",
    "validate_two_proportion_z",
    "build_test_inputs",
    "run_all_validations",
    "build_validation_table",
    "build_decision_matrix",
]
