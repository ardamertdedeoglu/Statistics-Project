"""Beş hipotez testinin ders formülleriyle sıfırdan (manuel) kodlandığı modül.

Bu modüldeki fonksiyonlar test istatistiğini, standart hatayı ve serbestlik derecesini
tamamen ders formülleriyle hesaplar. Kütüphane yalnızca dağılım tablolarının yerine
kullanılır: kritik değerler için ``ppf`` (ters birikimli dağılım), p-değeri için ``cdf`` / ``sf``
(``scipy.stats.t`` ve ``scipy.stats.norm``).

Uygulanan testler:
1. ``one_sample_t_test``             : Tek örneklem ortalama t-testi
2. ``one_proportion_z_test``         : Tek örneklem oran z-testi
3. ``independent_two_sample_t_test`` : Bağımsız iki örneklem ortalama t-testi (Welch / Student)
4. ``paired_sample_t_test``          : Bağımlı (eşleştirilmiş) iki örneklem ortalama t-testi
5. ``two_proportion_z_test``         : İki örneklem oran z-testi (birleştirilmiş oran ile)

Her fonksiyon aynı yapıda bir sonuç sözlüğü döndürür:
    {
        "test": str,                 # testin kısa adı
        "test_label": str,           # testin Türkçe adı
        "distribution": "t" | "z",   # test istatistiğinin dağılımı
        "statistic": float,          # t_hesap veya z_hesap
        "std_error": float,          # standart hata
        "df": float | None,          # serbestlik derecesi (z testlerinde None)
        "p_value": float,
        "tail": "two-sided" | "greater" | "less",
        "decisions": [               # her anlamlılık düzeyi için ayrı karar
            {"alpha", "critical_values", "reject", "decision"}, ...
        ],
        "details": {...},            # n, ortalamalar, oranlar, varsayım kontrolleri vb.
    }

Kuyruk (``tail``) değerleri: ``"two-sided"`` (H1: ≠), ``"greater"`` (H1: >), ``"less"`` (H1: <).
Türkçe kısaltmalar da kabul edilir: ``"cift"``, ``"sag"``, ``"sol"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

TailKind = Literal["two-sided", "greater", "less"]

DEFAULT_ALPHAS: tuple[float, ...] = (0.01, 0.05, 0.10)

DECISION_REJECT_TR: str = "H0 Reddedilir"
DECISION_FAIL_TO_REJECT_TR: str = "H0 Reddedilemez"

TAIL_LABELS_TR: dict[str, str] = {
    "two-sided": "Çift Yönlü (≠)",
    "greater": "Tek Yönlü - Sağ Kuyruk (>)",
    "less": "Tek Yönlü - Sol Kuyruk (<)",
}

_TAIL_ALIASES: dict[str, TailKind] = {
    "two-sided": "two-sided",
    "two_sided": "two-sided",
    "two": "two-sided",
    "cift": "two-sided",
    "çift": "two-sided",
    "greater": "greater",
    "right": "greater",
    "sag": "greater",
    "sağ": "greater",
    "less": "less",
    "left": "less",
    "sol": "less",
}


# ---------------------------------------------------------------------------
# Yardımcı Fonksiyonlar
# ---------------------------------------------------------------------------


def normalize_tail(tail: str) -> TailKind:
    """Kuyruk ifadesini standart forma (``two-sided`` / ``greater`` / ``less``) çevirir."""
    key = str(tail).strip().lower()
    if key not in _TAIL_ALIASES:
        raise ValueError(
            f"Geçersiz tail değeri: {tail!r}. "
            "Kullanılabilir değerler: 'two-sided', 'greater', 'less'."
        )
    return _TAIL_ALIASES[key]


def _to_clean_array(data: Sequence[float] | np.ndarray | pd.Series, name: str) -> np.ndarray:
    """Girdiyi float dizisine çevirir ve eksik (NaN) değerleri atar."""
    arr = np.asarray(pd.to_numeric(pd.Series(data), errors="coerce"), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 2:
        raise ValueError(f"'{name}' için en az 2 geçerli gözlem gerekir (bulunan: {arr.size}).")
    return arr


def _sample_mean(x: np.ndarray) -> float:
    """Aritmetik ortalama: x̄ = Σxᵢ / n."""
    return float(np.sum(x) / x.size)


def _sample_variance(x: np.ndarray) -> float:
    """Örneklem varyansı: s² = Σ(xᵢ - x̄)² / (n - 1)."""
    mean = _sample_mean(x)
    return float(np.sum((x - mean) ** 2) / (x.size - 1))


def _validate_alphas(alphas: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(a) for a in alphas)
    if not values or any(not 0.0 < a < 1.0 for a in values):
        raise ValueError("Anlamlılık düzeyleri (alpha) 0 ile 1 arasında olmalıdır.")
    return values


def _get_distribution(distribution: str, df: float | None) -> Any:
    """Teorik dağılım nesnesini döndürür (t için serbestlik dereceli, z için standart normal)."""
    if distribution == "t":
        if df is None:
            raise ValueError("t dağılımı için serbestlik derecesi (df) gereklidir.")
        return stats.t(df)
    return stats.norm(0.0, 1.0)


def compute_p_value(statistic: float, tail: str, distribution: str, df: float | None = None) -> float:
    """Test istatistiğine karşılık gelen p-değerini hesaplar.

    - Çift yönlü: p = 2 · P(T ≥ |t_hesap|)
    - Sağ kuyruk: p = P(T ≥ t_hesap)
    - Sol kuyruk: p = P(T ≤ t_hesap)
    """
    tail_norm = normalize_tail(tail)
    dist = _get_distribution(distribution, df)
    if tail_norm == "two-sided":
        p_value = 2.0 * dist.sf(abs(statistic))
    elif tail_norm == "greater":
        p_value = dist.sf(statistic)
    else:
        p_value = dist.cdf(statistic)
    return float(min(max(p_value, 0.0), 1.0))


def compute_critical_values(
    alpha: float, tail: str, distribution: str, df: float | None = None
) -> tuple[float, ...]:
    """Verilen anlamlılık düzeyi için kritik değer(ler)i döndürür.

    - Çift yönlü: (-c, +c), c = F⁻¹(1 - α/2)
    - Sağ kuyruk: (c,),     c = F⁻¹(1 - α)
    - Sol kuyruk: (c,),     c = F⁻¹(α)
    """
    tail_norm = normalize_tail(tail)
    dist = _get_distribution(distribution, df)
    if tail_norm == "two-sided":
        c = float(dist.ppf(1.0 - alpha / 2.0))
        return (-c, c)
    if tail_norm == "greater":
        return (float(dist.ppf(1.0 - alpha)),)
    return (float(dist.ppf(alpha)),)


def is_in_rejection_region(statistic: float, critical_values: tuple[float, ...], tail: str) -> bool:
    """Test istatistiğinin ret bölgesine düşüp düşmediğini kontrol eder."""
    tail_norm = normalize_tail(tail)
    if tail_norm == "two-sided":
        return bool(abs(statistic) >= critical_values[1])
    if tail_norm == "greater":
        return bool(statistic >= critical_values[0])
    return bool(statistic <= critical_values[0])


def build_decisions(
    statistic: float,
    p_value: float,
    tail: str,
    distribution: str,
    df: float | None = None,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> list[dict[str, Any]]:
    """Her α düzeyi için kritik değer ve karar (Red / Reddedilemez) listesini üretir.

    Karar kritik değer yaklaşımıyla verilir; ``p_value < alpha`` ile tutarlılığı
    ``p_value_rule`` alanında ayrıca raporlanır.
    """
    decisions: list[dict[str, Any]] = []
    for alpha in _validate_alphas(alphas):
        critical_values = compute_critical_values(alpha, tail, distribution, df)
        reject = is_in_rejection_region(statistic, critical_values, tail)
        decisions.append(
            {
                "alpha": alpha,
                "critical_values": critical_values,
                "reject": reject,
                "p_value_rule": bool(p_value < alpha),
                "decision": DECISION_REJECT_TR if reject else DECISION_FAIL_TO_REJECT_TR,
            }
        )
    return decisions


def _build_result(
    *,
    test: str,
    test_label: str,
    distribution: Literal["t", "z"],
    statistic: float,
    std_error: float,
    df: float | None,
    tail: str,
    alphas: Sequence[float],
    details: dict[str, Any],
) -> dict[str, Any]:
    tail_norm = normalize_tail(tail)
    p_value = compute_p_value(statistic, tail_norm, distribution, df)
    return {
        "test": test,
        "test_label": test_label,
        "distribution": distribution,
        "statistic": float(statistic),
        "std_error": float(std_error),
        "df": None if df is None else float(df),
        "p_value": p_value,
        "tail": tail_norm,
        "tail_label": TAIL_LABELS_TR[tail_norm],
        "decisions": build_decisions(statistic, p_value, tail_norm, distribution, df, alphas),
        "details": details,
    }


def _check_nonzero_se(std_error: float) -> None:
    if not np.isfinite(std_error) or std_error <= 0.0:
        raise ValueError("Standart hata sıfır veya tanımsız; test istatistiği hesaplanamaz.")


# ---------------------------------------------------------------------------
# 1. Tek Örneklem Ortalama t-Testi
# ---------------------------------------------------------------------------


def one_sample_t_test(
    data: Sequence[float] | np.ndarray | pd.Series,
    mu0: float,
    tail: str = "two-sided",
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> dict[str, Any]:
    """Tek örneklem ortalama t-testi.

    H0: μ = μ0
    t = (x̄ - μ0) / (s / √n),  sd = n - 1
    """
    x = _to_clean_array(data, "data")
    n = x.size
    mean = _sample_mean(x)
    variance = _sample_variance(x)
    std = float(np.sqrt(variance))
    std_error = std / np.sqrt(n)
    _check_nonzero_se(std_error)

    t_stat = (mean - mu0) / std_error
    return _build_result(
        test="one_sample_t",
        test_label="Tek Örneklem Ortalama t-Testi",
        distribution="t",
        statistic=t_stat,
        std_error=std_error,
        df=n - 1,
        tail=tail,
        alphas=alphas,
        details={
            "n": int(n),
            "mean": mean,
            "std": std,
            "variance": variance,
            "mu0": float(mu0),
        },
    )


# ---------------------------------------------------------------------------
# 2. Tek Örneklem Oran z-Testi
# ---------------------------------------------------------------------------


def one_proportion_z_test(
    successes: int,
    n: int,
    p0: float,
    tail: str = "two-sided",
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> dict[str, Any]:
    """Tek örneklem oran z-testi.

    H0: p = p0
    p̂ = x / n,  z = (p̂ - p0) / √(p0 (1 - p0) / n)

    Standart hata H0 altındaki p0 ile hesaplanır. Normal yaklaşım varsayımı için
    n·p0 ≥ 10 ve n·(1 - p0) ≥ 10 koşulu ``details`` içinde raporlanır.
    """
    successes, n = int(successes), int(n)
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Geçersiz başarı sayısı / örneklem büyüklüğü.")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 0 ile 1 arasında olmalıdır.")

    p_hat = successes / n
    std_error = float(np.sqrt(p0 * (1.0 - p0) / n))
    _check_nonzero_se(std_error)
    z_stat = (p_hat - p0) / std_error

    np0, nq0 = n * p0, n * (1.0 - p0)
    return _build_result(
        test="one_proportion_z",
        test_label="Tek Örneklem Oran z-Testi",
        distribution="z",
        statistic=z_stat,
        std_error=std_error,
        df=None,
        tail=tail,
        alphas=alphas,
        details={
            "successes": successes,
            "n": n,
            "p_hat": p_hat,
            "p0": float(p0),
            "n_p0": np0,
            "n_1_minus_p0": nq0,
            "normal_approx_ok": bool(np0 >= 10 and nq0 >= 10),
        },
    )


# ---------------------------------------------------------------------------
# 3. Bağımsız İki Örneklem Ortalama t-Testi
# ---------------------------------------------------------------------------


def welch_satterthwaite_df(var1: float, n1: int, var2: float, n2: int) -> float:
    """Welch–Satterthwaite serbestlik derecesi.

    sd = (s1²/n1 + s2²/n2)² / [ (s1²/n1)² / (n1 - 1) + (s2²/n2)² / (n2 - 1) ]
    """
    a, b = var1 / n1, var2 / n2
    return float((a + b) ** 2 / (a**2 / (n1 - 1) + b**2 / (n2 - 1)))


def independent_two_sample_t_test(
    group1: Sequence[float] | np.ndarray | pd.Series,
    group2: Sequence[float] | np.ndarray | pd.Series,
    tail: str = "two-sided",
    equal_var: bool = False,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> dict[str, Any]:
    """Bağımsız iki örneklem ortalama t-testi.

    H0: μ1 - μ2 = 0

    equal_var=False (Welch t-testi):
        SE = √(s1²/n1 + s2²/n2),  sd = Welch–Satterthwaite
    equal_var=True (Student t-testi, birleştirilmiş varyans):
        sp² = [(n1 - 1)s1² + (n2 - 1)s2²] / (n1 + n2 - 2)
        SE  = √(sp² (1/n1 + 1/n2)),  sd = n1 + n2 - 2

    t = (x̄1 - x̄2) / SE
    """
    x1 = _to_clean_array(group1, "group1")
    x2 = _to_clean_array(group2, "group2")
    n1, n2 = x1.size, x2.size
    mean1, mean2 = _sample_mean(x1), _sample_mean(x2)
    var1, var2 = _sample_variance(x1), _sample_variance(x2)

    details: dict[str, Any] = {
        "n1": int(n1),
        "n2": int(n2),
        "mean1": mean1,
        "mean2": mean2,
        "var1": var1,
        "var2": var2,
        "std1": float(np.sqrt(var1)),
        "std2": float(np.sqrt(var2)),
        "mean_diff": mean1 - mean2,
        "equal_var": bool(equal_var),
    }

    if equal_var:
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        std_error = float(np.sqrt(pooled_var * (1.0 / n1 + 1.0 / n2)))
        df = float(n1 + n2 - 2)
        details["pooled_var"] = float(pooled_var)
        label = "Bağımsız İki Örneklem t-Testi (Student, Birleştirilmiş Varyans)"
    else:
        std_error = float(np.sqrt(var1 / n1 + var2 / n2))
        df = welch_satterthwaite_df(var1, n1, var2, n2)
        label = "Bağımsız İki Örneklem t-Testi (Welch)"

    _check_nonzero_se(std_error)
    t_stat = (mean1 - mean2) / std_error
    return _build_result(
        test="independent_two_sample_t",
        test_label=label,
        distribution="t",
        statistic=t_stat,
        std_error=std_error,
        df=df,
        tail=tail,
        alphas=alphas,
        details=details,
    )


# ---------------------------------------------------------------------------
# 4. Bağımlı (Eşleştirilmiş) İki Örneklem Ortalama t-Testi
# ---------------------------------------------------------------------------


def paired_sample_t_test(
    x1: Sequence[float] | np.ndarray | pd.Series,
    x2: Sequence[float] | np.ndarray | pd.Series,
    tail: str = "two-sided",
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    *,
    d0: float = 0.0,
) -> dict[str, Any]:
    """Bağımlı iki örneklem (eşleştirilmiş) t-testi.

    H0: μd = d0,  dᵢ = x1ᵢ - x2ᵢ
    t = (d̄ - d0) / (s_d / √n),  sd = n - 1

    İki seriden herhangi birinde eksik olan çiftler birlikte atılır.
    """
    a = np.asarray(pd.to_numeric(pd.Series(x1), errors="coerce"), dtype=float)
    b = np.asarray(pd.to_numeric(pd.Series(x2), errors="coerce"), dtype=float)
    if a.size != b.size:
        raise ValueError("Eşleştirilmiş testte iki serinin uzunluğu aynı olmalıdır.")
    mask = ~(np.isnan(a) | np.isnan(b))
    d = _to_clean_array(a[mask] - b[mask], "d (fark serisi)")

    n = d.size
    mean_d = _sample_mean(d)
    var_d = _sample_variance(d)
    std_d = float(np.sqrt(var_d))
    std_error = std_d / np.sqrt(n)
    _check_nonzero_se(std_error)

    t_stat = (mean_d - float(d0)) / std_error
    return _build_result(
        test="paired_t",
        test_label="Bağımlı İki Örneklem (Eşleştirilmiş) t-Testi",
        distribution="t",
        statistic=t_stat,
        std_error=std_error,
        df=n - 1,
        tail=tail,
        alphas=alphas,
        details={
            "n": int(n),
            "mean_x1": _sample_mean(a[mask]),
            "mean_x2": _sample_mean(b[mask]),
            "mean_diff": mean_d,
            "d0": float(d0),
            "std_diff": std_d,
            "var_diff": var_d,
        },
    )


# ---------------------------------------------------------------------------
# 5. İki Örneklem Oran z-Testi
# ---------------------------------------------------------------------------


def two_proportion_z_test(
    s1: int,
    n1: int,
    s2: int,
    n2: int,
    tail: str = "two-sided",
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> dict[str, Any]:
    """İki örneklem oran z-testi (birleştirilmiş oran ile).

    H0: p1 = p2
    p̂1 = s1/n1,  p̂2 = s2/n2,  p̂_pooled = (s1 + s2) / (n1 + n2)
    SE = √(p̂_pooled (1 - p̂_pooled) (1/n1 + 1/n2))
    z  = (p̂1 - p̂2) / SE

    Normal yaklaşım için her grupta n·p̂ ≥ 5 ve n·(1 - p̂) ≥ 5 (tercihen ≥ 10)
    koşulu ``details`` içinde raporlanır.
    """
    s1, n1, s2, n2 = int(s1), int(n1), int(s2), int(n2)
    if n1 <= 0 or n2 <= 0 or not 0 <= s1 <= n1 or not 0 <= s2 <= n2:
        raise ValueError("Geçersiz başarı sayısı / örneklem büyüklüğü.")

    p1, p2 = s1 / n1, s2 / n2
    p_pooled = (s1 + s2) / (n1 + n2)
    std_error = float(np.sqrt(p_pooled * (1.0 - p_pooled) * (1.0 / n1 + 1.0 / n2)))
    _check_nonzero_se(std_error)
    z_stat = (p1 - p2) / std_error

    counts = {
        "n1_p1": n1 * p1,
        "n1_1_minus_p1": n1 * (1.0 - p1),
        "n2_p2": n2 * p2,
        "n2_1_minus_p2": n2 * (1.0 - p2),
    }
    return _build_result(
        test="two_proportion_z",
        test_label="İki Örneklem Oran z-Testi",
        distribution="z",
        statistic=z_stat,
        std_error=std_error,
        df=None,
        tail=tail,
        alphas=alphas,
        details={
            "s1": s1,
            "n1": n1,
            "s2": s2,
            "n2": n2,
            "p1_hat": p1,
            "p2_hat": p2,
            "p_diff": p1 - p2,
            "p_pooled": p_pooled,
            **counts,
            "normal_approx_ok_5": bool(min(counts.values()) >= 5),
            "normal_approx_ok_10": bool(min(counts.values()) >= 10),
        },
    )


# ---------------------------------------------------------------------------
# Raporlama Yardımcıları
# ---------------------------------------------------------------------------


def decisions_to_frame(result: dict[str, Any]) -> pd.DataFrame:
    """Bir test sonucunun α karşılaştırma tablosunu DataFrame olarak döndürür.

    Sütunlar: α, Kritik Değer(ler), Test İstatistiği, p-Değeri, Karar.
    """
    symbol = "t" if result["distribution"] == "t" else "z"
    rows = []
    for item in result["decisions"]:
        crit = item["critical_values"]
        crit_text = (
            f"±{crit[1]:.4f}" if len(crit) == 2 else f"{crit[0]:.4f}"
        )
        rows.append(
            {
                "α": item["alpha"],
                f"Kritik Değer ({symbol}_kritik)": crit_text,
                f"Test İstatistiği ({symbol}_hesap)": round(result["statistic"], 4),
                "p-Değeri": result["p_value"],
                "Karar": item["decision"],
            }
        )
    return pd.DataFrame(rows)


def summarize_result(result: dict[str, Any]) -> str:
    """Test sonucunu tek satırlık okunabilir bir metne çevirir (konsol / log için)."""
    symbol = "t" if result["distribution"] == "t" else "z"
    df_text = f", sd={result['df']:.2f}" if result["df"] is not None else ""
    decisions = "; ".join(
        f"α={d['alpha']:.2f}: {d['decision']}" for d in result["decisions"]
    )
    return (
        f"{result['test_label']} [{result['tail_label']}] -> "
        f"{symbol}={result['statistic']:.4f}{df_text}, p={result['p_value']:.6g} | {decisions}"
    )


__all__ = [
    "DEFAULT_ALPHAS",
    "DECISION_REJECT_TR",
    "DECISION_FAIL_TO_REJECT_TR",
    "normalize_tail",
    "compute_p_value",
    "compute_critical_values",
    "is_in_rejection_region",
    "build_decisions",
    "welch_satterthwaite_df",
    "one_sample_t_test",
    "one_proportion_z_test",
    "independent_two_sample_t_test",
    "paired_sample_t_test",
    "two_proportion_z_test",
    "decisions_to_frame",
    "summarize_result",
]
