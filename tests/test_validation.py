"""Manuel hipotez testi formüllerinin kütüphane sonuçlarıyla örtüştüğünü doğrulayan pytest testleri.

Çalıştırma (proje kök dizininde):
    pytest

Testler iki gruba ayrılır:
1. Sentetik veri: sabit ``random_state`` ile üretilen verilerde her test, her kuyruk yönü
   (çift / sağ / sol) ve Welch / Student seçenekleri için manuel sonuç ile
   ``scipy.stats`` / ``statsmodels`` sonucu karşılaştırılır.
2. Gerçek veri: ``data/processed/steam_cleaned.csv`` üzerinde projedeki 5 araştırma sorusu
   ``run_all_validations`` ile çalıştırılır (dosya yoksa atlanır).

``ddof``, ``equal_var`` veya birleştirilmiş oran gibi ayar hataları burada, arayüze
geçmeden önce yakalanır.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.library_validation import (  # noqa: E402
    build_decision_matrix,
    build_validation_table,
    check_equal_variance,
    run_all_validations,
    validate_independent_t,
    validate_one_proportion_z,
    validate_one_sample_t,
    validate_paired_t,
    validate_two_proportion_z,
)
from src.manual_tests import (  # noqa: E402
    DECISION_FAIL_TO_REJECT_TR,
    DECISION_REJECT_TR,
    compute_critical_values,
    independent_two_sample_t_test,
    normalize_tail,
    one_proportion_z_test,
    one_sample_t_test,
    paired_sample_t_test,
    two_proportion_z_test,
)
from src.preprocessing import DEFAULT_PROCESSED_PATH  # noqa: E402

ATOL = 1e-6
TAILS = ("two-sided", "greater", "less")
SM_TAIL = {"two-sided": "two-sided", "greater": "larger", "less": "smaller"}


@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture(scope="module")
def skewed_sample(rng: np.random.Generator) -> np.ndarray:
    """Fiyat benzeri sağa çarpık örneklem."""
    return rng.lognormal(mean=2.5, sigma=0.8, size=300)


@pytest.fixture(scope="module")
def two_groups(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Varyansları ve boyutları farklı iki bağımsız grup."""
    return rng.normal(50, 12, size=120), rng.normal(46, 20, size=85)


@pytest.fixture(scope="module")
def paired_scores(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Aynı birimlere ait iki ölçüm (eleştirmen vs. kullanıcı puanı benzeri)."""
    critic = rng.normal(75, 8, size=150)
    user = critic + rng.normal(3, 10, size=150)
    return critic, user


def _close(a: float, b: float) -> bool:
    return bool(np.isclose(a, b, atol=ATOL, rtol=1e-6))


# ---------------------------------------------------------------------------
# 1. Tek Örneklem t-Testi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail", TAILS)
def test_one_sample_t_matches_scipy(skewed_sample: np.ndarray, tail: str) -> None:
    manual = one_sample_t_test(skewed_sample, mu0=14.0, tail=tail)
    lib = stats.ttest_1samp(skewed_sample, popmean=14.0, alternative=tail)
    assert _close(manual["statistic"], lib.statistic)
    assert _close(manual["p_value"], lib.pvalue)
    assert manual["df"] == skewed_sample.size - 1


def test_one_sample_t_uses_sample_std_ddof1(skewed_sample: np.ndarray) -> None:
    manual = one_sample_t_test(skewed_sample, mu0=14.0)
    assert _close(manual["details"]["std"], np.std(skewed_sample, ddof=1))
    assert _close(
        manual["std_error"], np.std(skewed_sample, ddof=1) / np.sqrt(skewed_sample.size)
    )


def test_one_sample_t_ignores_nan(skewed_sample: np.ndarray) -> None:
    with_nan = np.append(skewed_sample, [np.nan, np.nan])
    assert _close(
        one_sample_t_test(with_nan, 14.0)["statistic"],
        one_sample_t_test(skewed_sample, 14.0)["statistic"],
    )


# ---------------------------------------------------------------------------
# 2. Tek Örneklem Oran z-Testi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail", TAILS)
def test_one_proportion_z_matches_statsmodels(tail: str) -> None:
    successes, n, p0 = 248, 1492, 0.15
    manual = one_proportion_z_test(successes, n, p0, tail=tail)
    stat, p_value = proportions_ztest(successes, n, value=p0, alternative=SM_TAIL[tail], prop_var=p0)
    assert _close(manual["statistic"], stat)
    assert _close(manual["p_value"], p_value)


def test_one_proportion_z_uses_p0_in_standard_error() -> None:
    manual = one_proportion_z_test(248, 1492, 0.15)
    assert _close(manual["std_error"], np.sqrt(0.15 * 0.85 / 1492))
    assert manual["details"]["normal_approx_ok"] is True


# ---------------------------------------------------------------------------
# 3. Bağımsız İki Örneklem t-Testi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("equal_var", [False, True])
@pytest.mark.parametrize("tail", TAILS)
def test_independent_t_matches_scipy(
    two_groups: tuple[np.ndarray, np.ndarray], tail: str, equal_var: bool
) -> None:
    g1, g2 = two_groups
    manual = independent_two_sample_t_test(g1, g2, tail=tail, equal_var=equal_var)
    lib = stats.ttest_ind(g1, g2, equal_var=equal_var, alternative=tail)
    assert _close(manual["statistic"], lib.statistic)
    assert _close(manual["p_value"], lib.pvalue)
    if hasattr(lib, "df"):
        assert _close(manual["df"], lib.df)


def test_student_df_is_pooled(two_groups: tuple[np.ndarray, np.ndarray]) -> None:
    g1, g2 = two_groups
    manual = independent_two_sample_t_test(g1, g2, equal_var=True)
    assert manual["df"] == g1.size + g2.size - 2


def test_levene_selects_welch_for_unequal_variances(
    two_groups: tuple[np.ndarray, np.ndarray],
) -> None:
    g1, g2 = two_groups
    levene = check_equal_variance(g1, g2)
    assert _close(levene["levene_p_value"], stats.levene(g1, g2, center="mean").pvalue)
    assert levene["recommended_equal_var"] is False
    assert validate_independent_t(g1, g2)["assumptions"]["equal_var_used"] is False


# ---------------------------------------------------------------------------
# 4. Bağımlı İki Örneklem t-Testi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail", TAILS)
def test_paired_t_matches_scipy(paired_scores: tuple[np.ndarray, np.ndarray], tail: str) -> None:
    x1, x2 = paired_scores
    manual = paired_sample_t_test(x1, x2, tail=tail)
    lib = stats.ttest_rel(x1, x2, alternative=tail)
    assert _close(manual["statistic"], lib.statistic)
    assert _close(manual["p_value"], lib.pvalue)
    assert manual["df"] == x1.size - 1


def test_paired_t_drops_incomplete_pairs(paired_scores: tuple[np.ndarray, np.ndarray]) -> None:
    x1, x2 = paired_scores
    x1_nan, x2_nan = x1.copy(), x2.copy()
    x1_nan[0], x2_nan[1] = np.nan, np.nan
    manual = paired_sample_t_test(x1_nan, x2_nan)
    lib = stats.ttest_rel(x1[2:], x2[2:])
    assert manual["details"]["n"] == x1.size - 2
    assert _close(manual["statistic"], lib.statistic)


def test_paired_t_rejects_unequal_lengths() -> None:
    with pytest.raises(ValueError):
        paired_sample_t_test([1.0, 2.0, 3.0], [1.0, 2.0])


@pytest.mark.parametrize("tail", TAILS)
def test_paired_t_with_nonzero_d0_matches_scipy(
    paired_scores: tuple[np.ndarray, np.ndarray], tail: str
) -> None:
    x1, x2 = paired_scores
    d0 = -2.5
    manual = paired_sample_t_test(x1, x2, tail=tail, d0=d0)
    lib_rel = stats.ttest_rel(x1 - d0, x2, alternative=tail)
    lib_1samp = stats.ttest_1samp(x1 - x2, popmean=d0, alternative=tail)
    assert _close(manual["statistic"], lib_rel.statistic)
    assert _close(manual["p_value"], lib_rel.pvalue)
    assert _close(manual["statistic"], lib_1samp.statistic)
    assert _close(manual["p_value"], lib_1samp.pvalue)
    assert validate_paired_t(x1, x2, tail=tail, d0=d0)["all_match"]


# ---------------------------------------------------------------------------
# 5. İki Örneklem Oran z-Testi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail", TAILS)
def test_two_proportion_z_matches_statsmodels(tail: str) -> None:
    s1, n1, s2, n2 = 778, 1238, 129, 246
    manual = two_proportion_z_test(s1, n1, s2, n2, tail=tail)
    stat, p_value = proportions_ztest([s1, s2], [n1, n2], alternative=SM_TAIL[tail])
    assert _close(manual["statistic"], stat)
    assert _close(manual["p_value"], p_value)


def test_two_proportion_z_uses_pooled_proportion() -> None:
    manual = two_proportion_z_test(778, 1238, 129, 246)
    p_pool = (778 + 129) / (1238 + 246)
    assert _close(manual["details"]["p_pooled"], p_pool)
    assert _close(manual["std_error"], np.sqrt(p_pool * (1 - p_pool) * (1 / 1238 + 1 / 246)))


# ---------------------------------------------------------------------------
# Kritik Değerler, Kararlar ve Girdi Kontrolleri
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alpha", "tail", "expected"),
    [
        (0.05, "two-sided", (-1.959964, 1.959964)),
        (0.05, "greater", (1.644854,)),
        (0.01, "less", (-2.326348,)),
        (0.10, "two-sided", (-1.644854, 1.644854)),
    ],
)
def test_z_critical_values(alpha: float, tail: str, expected: tuple[float, ...]) -> None:
    assert np.allclose(compute_critical_values(alpha, tail, "z"), expected, atol=1e-6)


def test_t_critical_value_matches_table() -> None:
    # t tablosu: sd = 10, çift yönlü α = 0.05 -> 2.228
    assert np.isclose(compute_critical_values(0.05, "two-sided", "t", df=10)[1], 2.228139, atol=1e-6)


@pytest.mark.parametrize(
    "result_factory",
    [
        lambda: one_sample_t_test(np.linspace(10, 30, 50), 19.0, "greater"),
        lambda: one_proportion_z_test(248, 1492, 0.15, "greater"),
        lambda: two_proportion_z_test(778, 1238, 129, 246, "less"),
    ],
)
def test_critical_value_decision_agrees_with_p_value(result_factory) -> None:
    result = result_factory()
    assert len(result["decisions"]) == 3
    for item in result["decisions"]:
        assert item["reject"] == item["p_value_rule"]
        expected = DECISION_REJECT_TR if item["reject"] else DECISION_FAIL_TO_REJECT_TR
        assert item["decision"] == expected


def test_larger_alpha_never_rejects_less() -> None:
    result = one_proportion_z_test(248, 1492, 0.15, "greater")
    rejects = [d["reject"] for d in sorted(result["decisions"], key=lambda d: d["alpha"])]
    assert rejects == sorted(rejects)


def test_tail_aliases() -> None:
    assert normalize_tail("cift") == "two-sided"
    assert normalize_tail("sag") == "greater"
    assert normalize_tail("sol") == "less"
    with pytest.raises(ValueError):
        normalize_tail("yukari")


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        one_sample_t_test([5.0], 3.0)
    with pytest.raises(ValueError):
        one_proportion_z_test(10, 5, 0.5)
    with pytest.raises(ValueError):
        one_proportion_z_test(3, 10, 1.5)


# ---------------------------------------------------------------------------
# Doğrulama Modülü (Sentetik Veri)
# ---------------------------------------------------------------------------


def test_validate_functions_report_full_match(
    skewed_sample: np.ndarray,
    two_groups: tuple[np.ndarray, np.ndarray],
    paired_scores: tuple[np.ndarray, np.ndarray],
) -> None:
    results = [
        validate_one_sample_t(skewed_sample, 14.0),
        validate_one_proportion_z(248, 1492, 0.15, "greater"),
        validate_independent_t(*two_groups, tail="greater"),
        validate_paired_t(*paired_scores),
        validate_two_proportion_z(778, 1238, 129, 246),
    ]
    for result in results:
        assert result["all_match"], result["comparison"]


# ---------------------------------------------------------------------------
# Gerçek Veri: Projedeki 5 Araştırma Sorusu
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not DEFAULT_PROCESSED_PATH.exists(), reason="steam_cleaned.csv bulunamadı")
def test_project_tests_match_libraries_on_real_data() -> None:
    results = run_all_validations()
    assert set(results) == {
        "one_sample_t",
        "one_proportion_z",
        "independent_two_sample_t",
        "paired_t",
        "two_proportion_z",
    }
    table = build_validation_table(results)
    assert table["Uyumlu"].all(), table[~table["Uyumlu"]]

    matrix = build_decision_matrix(results)
    assert len(matrix) == 5
    assert {"α = 0.01", "α = 0.05", "α = 0.10"} <= set(matrix.columns)

    # Örneklem büyüklükleri 100 gözlem şartını ve normal yaklaşım koşullarını sağlamalı
    assert results["one_sample_t"]["manual"]["details"]["mu0"] == 76.0
    assert results["one_sample_t"]["manual"]["tail"] == "greater"
    assert results["one_sample_t"]["manual"]["details"]["n"] >= 100

    assert results["one_proportion_z"]["manual"]["details"]["p0"] == 0.20
    assert results["one_proportion_z"]["manual"]["tail"] == "less"
    assert results["one_proportion_z"]["assumptions"]["normal_approx_ok"]

    assert results["independent_two_sample_t"]["manual"]["tail"] == "two-sided"
    assert results["independent_two_sample_t"]["manual"]["details"]["equal_var"] is False

    assert results["paired_t"]["manual"]["details"]["n"] >= 100
    assert results["paired_t"]["manual"]["details"]["d0"] == 7.0
    assert abs(results["paired_t"]["manual"]["statistic"]) < 4.0
    assert results["two_proportion_z"]["assumptions"]["normal_approx_ok"]

    # Alternatif grup/metrik seçenekleri de kütüphaneyle tam uyumlu olmalı
    alt_results = run_all_validations(
        independent_metric="user_review_score",
        two_prop_group="is_free",
    )
    assert alt_results["independent_two_sample_t"]["all_match"]
    assert alt_results["two_proportion_z"]["all_match"]
