"""Projedeki beş hipotez testi senaryosunun 11 adımlık yapısal tanımları ve dinamik yorumlayıcıları.

BLM2011 proje yönergesindeki Bölüm 5 (11 adım) ve Bölüm 7 (α = 0.01 / 0.05 / 0.10
karşılaştırmalı yorumlama) gereksinimlerini tek bir merkezi modülde toplar; hem
``app.py`` arayüzü hem de rapor/çıktı betikleri aynı tutarlı metin ve hesaplamaları kullanır.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.library_validation import run_all_validations
from src.manual_tests import (
    DEFAULT_ALPHAS,
    DECISION_REJECT_TR,
    normalize_tail,
)
from src.preprocessing import DEFAULT_MIN_TOTAL_REVIEWS, load_cleaned_data

SCENARIO_ORDER: tuple[str, ...] = (
    "one_sample_t",
    "one_proportion_z",
    "independent_two_sample_t",
    "paired_t",
    "two_proportion_z",
)

DATASET_METADATA: dict[str, Any] = {
    "title": "Steam Top Games 2026 Veri Seti",
    "raw_file": "data/raw/steam_top_games_2026.csv",
    "cleaned_file": "data/processed/steam_cleaned.csv",
    "source_url": "https://www.kaggle.com/datasets/patelris/steam-top-1495-games-dataset",
    "source_description": (
        "Steam Store API ve SteamSpy verilerinden derlenen popüler Steam oyunları veri seti."
    ),
    "preprocessing_notes": (
        f"Ham veri setindeki tekrarlı kayıtlar, kaldırılmış/yer tutucu isimli oyunlar, "
        f"ücretsiz-pozitif fiyat çelişkileri, satıştan kalkmış ($0.00 ve is_free=False) kayıtlar "
        f"ve toplam incelemesi {DEFAULT_MIN_TOTAL_REVIEWS} veya daha az olan düşük hacimli "
        f"oyunlar elenmiştir. Metacritic puanı boş olan satırlar diğer testlerde veri kaybı "
        f"yaratmaması için yalnızca ilgili testlerde filtrelenir."
    ),
    "variables": [
        {"name": "price_usd", "type": "Nicel (Sürekli)", "role": "Oyun satış fiyatı (USD)"},
        {"name": "metacritic_score", "type": "Nicel (Sürekli, 0-100)", "role": "Eleştirmen puanı (Test 1 & Test 4)"},
        {"name": "user_review_score", "type": "Nicel (Türetilmiş, 0-100)", "role": "Olumlu kullanıcı inceleme yüzdesi (Test 4 & alternatif Test 3)"},
        {"name": "avg_playtime_forever", "type": "Nicel (Sürekli, dk)", "role": "Ortalama toplam oynanma süresi; ln dönüşümü Test 3'te kullanılır"},
        {"name": "peak_ccu", "type": "Nicel (Kesikli)", "role": "Zirve eşzamanlı oyuncu sayısı"},
        {"name": "is_free", "type": "Kategorik (İkili, bool)", "role": "Ücretsiz (Free-to-Play) göstergesi (Test 2 & Test 3)"},
        {"name": "has_dlc", "type": "Kategorik (Türetilmiş, 0/1)", "role": "En az bir DLC içeriğine sahip olma durumu (Test 5)"},
        {"name": "is_very_positive", "type": "Kategorik (Türetilmiş, 0/1)", "role": "Yüksek puanlı / Çok Olumlu (user_review_score ≥ 80) göstergesi (Test 5)"},
        {"name": "is_multiplayer", "type": "Kategorik (Türetilmiş, 0/1)", "role": "Çok oyunculu destek göstergesi"},
        {"name": "genres / platforms_*", "type": "Kategorik (Çoklu etiket / İkili)", "role": "Oyun türleri ve Windows/macOS/Linux platform desteği"},
    ],
}

_TAIL_SYMBOLS: dict[str, tuple[str, str, str, str, str]] = {
    # tail -> (H0 sembolü, H1 sembolü, soru ifadesi, olumlu bildirim, karşılaştırma sıfatı)
    "two-sided": ("=", r"\neq", "farklı mıdır", "farklıdır", "farklı"),
    "greater": (r"\leq", ">", "büyük müdür", "büyüktür", "büyük"),
    "less": (r"\geq", "<", "küçük müdür", "küçüktür", "küçük"),
}


def format_rejection_region(
    critical_values: tuple[float, ...],
    tail: str,
    distribution: str,
) -> str:
    """Kritik değer(ler) ve kuyruk yönüne göre ret bölgesi eşitsizliğini metin olarak döndürür."""
    symbol = "t" if distribution == "t" else "z"
    t_norm = normalize_tail(tail)
    if t_norm == "two-sided":
        c = critical_values[1]
        return f"{symbol} ≤ -{c:.4f} veya {symbol} ≥ {c:.4f} (|{symbol}| ≥ {c:.4f})"
    if t_norm == "greater":
        return f"{symbol} ≥ {critical_values[0]:.4f}"
    return f"{symbol} ≤ {critical_values[0]:.4f}"


def _find_decision_for_alpha(result: dict[str, Any], alpha: float) -> dict[str, Any]:
    """Sonuç sözlüğündeki kararlar listesinden istenen α düzeyinin kaydını bulur."""
    manual = result["manual"] if "manual" in result else result
    for item in manual["decisions"]:
        if np.isclose(item["alpha"], alpha, atol=1e-9):
            return item
    # Listede yoksa p-değeriyle uyumlu karar sözlüğü üret
    reject = bool(manual["p_value"] < alpha)
    return {
        "alpha": float(alpha),
        "critical_values": (),
        "reject": reject,
        "p_value_rule": reject,
        "decision": DECISION_REJECT_TR if reject else "H0 Reddedilemez",
    }


def get_scenario_metadata(
    key: str,
    *,
    tail: str | None = None,
    mu0_metacritic: float = 75.0,
    p0_free: float = 0.50,
    d0_paired: float = 0.0,
    independent_metric: str = "log_playtime",
    two_prop_group: str = "has_dlc",
) -> dict[str, Any]:
    """Seçilen hipotez testi için 11 adımlık raporlama ve arayüz meta verilerini döndürür."""
    if key == "one_sample_t":
        t_norm = normalize_tail(tail or "greater")
        h0_op, h1_op, verb, stmt, _ = _TAIL_SYMBOLS[t_norm]
        return {
            "key": key,
            "number": 1,
            "title": "1. Tek Örneklem Ortalama t-Testi",
            "short_name": "Tek Örneklem t",
            "tail": t_norm,
            "research_question": (
                f"Metacritic puanı bulunan popüler Steam oyunlarının (toplam inceleme > 1000) ortalama Metacritic "
                f"eleştirmen puanı {mu0_metacritic:g} puanından {verb}?"
            ),
            "h0_latex": rf"H_0: \mu {h0_op} {mu0_metacritic:g}",
            "h1_latex": rf"H_1: \mu {h1_op} {mu0_metacritic:g}",
            "h0_text": f"Metacritic puanı bulunan popüler Steam oyunlarının ortalama Metacritic puanı {mu0_metacritic:g} değerine eşittir (veya yönün tersindedir).",
            "h1_text": f"Metacritic puanı bulunan popüler Steam oyunlarının ortalama Metacritic puanı {mu0_metacritic:g} puanından {stmt}.",
            "formula_latex": r"t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \quad \text{sd} = n - 1",
            "test_rationale": (
                "Tek bir nicel değişkenin (metacritic_score) kitle ortalaması belirli bir eşik "
                f"değeriyle (μ₀ = {mu0_metacritic:g}) karşılaştırılmaktadır. Kitle standart sapması (σ) "
                "bilinmediği ve örneklem standart sapması (s) kullanıldığı için z-testi yerine "
                "Tek Örneklem Ortalama t-Testi seçilmiştir. Örneklem büyüklüğü n ≥ 30 olduğundan "
                "Merkezi Limit Teoremi (CLT) gereği örneklem ortalaması yaklaşık normal dağılır. "
                "Varsayılan μ₀ = 75, Metacritic'in oyunlar için 'genel olarak olumlu' (yeşil) "
                "bandının alt sınırıdır; veriden bağımsız, önceden belirlenmiş bir referanstır."
            ),
            "variables_used": "metacritic_score (nicel, 0–100; geçerli Metacritic puanına sahip alt küme)",
        }

    if key == "one_proportion_z":
        t_norm = normalize_tail(tail or "less")
        h0_op, h1_op, verb, stmt, _ = _TAIL_SYMBOLS[t_norm]
        pct_text = f"%{p0_free * 100:g}"
        return {
            "key": key,
            "number": 2,
            "title": "2. Tek Örneklem Oran z-Testi",
            "short_name": "Tek Örneklem Oran z",
            "tail": t_norm,
            "research_question": (
                f"Popüler Steam oyunları arasında ücretsiz (Free-to-Play) oyunların oranı "
                f"{pct_text} değerinden {verb}?"
            ),
            "h0_latex": rf"H_0: p {h0_op} {p0_free:g}",
            "h1_latex": rf"H_1: p {h1_op} {p0_free:g}",
            "h0_text": f"Ücretsiz oyun oranı p₀ = {p0_free:g} ({pct_text}) eşiğine eşit veya bu yönün tersindedir.",
            "h1_text": f"Ücretsiz oyun oranı {pct_text} değerinden {stmt}.",
            "formula_latex": r"z = \frac{\hat{p} - p_0}{\sqrt{\frac{p_0(1 - p_0)}{n}}}, \quad \hat{p} = \frac{x}{n}",
            "test_rationale": (
                "İkili (Bernoulli) kategorik bir değişkenin (is_free: Ücretsiz / Ücretli) kitle "
                f"oranı sabit bir referans oranla (p₀ = {p0_free:g}) karşılaştırılmaktadır. "
                "n·p₀ ≥ 10 ve n·(1 − p₀) ≥ 10 normal yaklaşım koşulları sağlandığından "
                "Tek Örneklem Oran z-Testi uygulanmıştır. Varsayılan p₀ = 0.50, 'ücretsiz oyunlar "
                "çoğunluk mu?' sorusunun doğal referansıdır ve veriden bağımsız seçilmiştir."
            ),
            "variables_used": "is_free (ikili kategorik; tüm temiz veri seti)",
        }

    if key == "independent_two_sample_t":
        t_norm = normalize_tail(tail or "two-sided")
        h0_op, h1_op, verb, stmt, _ = _TAIL_SYMBOLS[t_norm]
        if independent_metric == "log_playtime":
            metric_tr = "log dönüşümlü ortalama oynanma süresi (ln(avg_playtime_forever))"
            extra_note = (
                "Ham oynanma süresi aşırı sağa çarpık (çarpıklık > 8) olduğundan Bölüm 12 "
                "doğrultusunda doğal logaritma dönüşümü ln(avg_playtime_forever) uygulanmış ve "
                "0 dakikalık ölçülmemiş kayıtlar dışlanmıştır. "
            )
            vars_used = "is_free (grup: Ücretsiz vs. Ücretli) ve ln(avg_playtime_forever) (nicel, dk > 0)"
        else:
            metric_tr = "kullanıcı olumlu inceleme puanı (user_review_score)"
            extra_note = ""
            vars_used = "is_free (grup: Ücretsiz vs. Ücretli) ve user_review_score (nicel, 0–100)"
        return {
            "key": key,
            "number": 3,
            "title": "3. Bağımsız İki Örneklem Ortalama t-Testi (Welch)",
            "short_name": "Bağımsız İki Örneklem t",
            "tail": t_norm,
            "research_question": (
                f"Ücretsiz (Grup 1) ve ücretli (Grup 2) Steam oyunlarının {metric_tr} "
                f"ortalaması ücretli oyunlara göre {verb}?"
                if t_norm != "two-sided"
                else f"Ücretsiz (Grup 1) ve ücretli (Grup 2) Steam oyunlarının {metric_tr} ortalamaları birbirinden {verb}?"
            ),
            "h0_latex": rf"H_0: \mu_1 - \mu_2 {h0_op} 0",
            "h1_latex": rf"H_1: \mu_1 - \mu_2 {h1_op} 0",
            "h0_text": f"Ücretsiz ve ücretli oyunların {metric_tr} ortalamaları arasında fark yoktur (veya yönün tersindedir).",
            "h1_text": f"Ücretsiz oyunların {metric_tr} ortalaması ücretli oyunlarınkinden {stmt}.",
            "formula_latex": (
                r"t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}, \quad "
                r"\text{sd} = \frac{(s_1^2/n_1 + s_2^2/n_2)^2}{\frac{(s_1^2/n_1)^2}{n_1-1} + \frac{(s_2^2/n_2)^2}{n_2-1}}"
            ),
            "test_rationale": (
                "Birbirinden bağımsız iki oyun grubunun (ücretsiz ve ücretli) sürekli bir değişkendeki "
                "ortalamaları karşılaştırılmaktadır. "
                + extra_note
                + "Grup büyüklükleri dengesiz olduğu ve varyans eşitliği Levene testiyle sınandığı için "
                "varyans eşitliği varsaymayan Welch t-testi (Welch–Satterthwaite serbestlik derecesi ile) "
                "seçilmiştir."
            ),
            "variables_used": vars_used,
        }

    if key == "paired_t":
        t_norm = normalize_tail(tail or "two-sided")
        h0_op, h1_op, verb, stmt, _ = _TAIL_SYMBOLS[t_norm]
        d0_str = f"{d0_paired:g}"
        q_text = (
            "Aynı oyun için kullanıcı inceleme puanı (user_review_score) ile Metacritic eleştirmen "
            "puanı (metacritic_score) arasında anlamlı bir fark var mıdır?"
            if d0_paired == 0.0 and t_norm == "two-sided"
            else (
                f"Aynı oyun için kullanıcı inceleme puanı ile Metacritic eleştirmen puanı arasındaki "
                f"ortalama fark (d = kullanıcı − Metacritic) {d0_str} puanından {verb}?"
            )
        )
        d0_rationale = (
            ""
            if d0_paired == 0.0
            else (
                f" Steam'in ikili tavsiye oranının Metacritic 0–100 puanlamasına kıyasla doğal bir "
                f"pozitiflik sapması taşıdığı bilindiğinden, yalnızca sıfır fark yerine d₀ = {d0_str} "
                f"puanlık fark eşiği test edilerek bu makasın büyüklüğü sınanmıştır."
            )
        )
        return {
            "key": key,
            "number": 4,
            "title": "4. Bağımlı (Eşleştirilmiş) İki Örneklem Ortalama t-Testi",
            "short_name": "Bağımlı İki Örneklem t",
            "tail": t_norm,
            "research_question": q_text,
            "h0_latex": rf"H_0: \mu_d {h0_op} {d0_str} \quad (d_i = \text{{user}}_i - \text{{metacritic}}_i)",
            "h1_latex": rf"H_1: \mu_d {h1_op} {d0_str}",
            "h0_text": f"Aynı oyunlarda kullanıcı puanı ile Metacritic puanı arasındaki ortalama fark {d0_str} puana eşittir (veya yönün tersindedir).",
            "h1_text": f"Aynı oyunlarda kullanıcı puanı ile Metacritic puanı arasındaki ortalama fark {d0_str} puandan {stmt}.",
            "formula_latex": r"t = \frac{\bar{d} - d_0}{s_d / \sqrt{n}}, \quad d_i = x_{1i} - x_{2i}, \quad \text{sd} = n - 1",
            "test_rationale": (
                "Aynı gözlem birimi (aynı oyun) üzerinde ortak 0–100 ölçeğinde ölçülmüş iki bağımlı "
                "puan (kullanıcı inceleme puanı ve Metacritic eleştirmen puanı) karşılaştırıldığından "
                "Bağımlı (Eşleştirilmiş) İki Örneklem t-Testi kullanılmıştır. Diğer 4 testte veri kaybını "
                "önlemek için yalnızca bu testte her iki puanı da geçerli olan oyunlar filtrelenmiştir."
                + d0_rationale
            ),
            "variables_used": "user_review_score (0–100) ve metacritic_score (0–100; eşleştirilmiş alt küme)",
        }

    if key == "two_proportion_z":
        t_norm = normalize_tail(tail or "two-sided")
        h0_op, h1_op, verb, stmt, _ = _TAIL_SYMBOLS[t_norm]
        if two_prop_group == "has_dlc":
            g1_cap, g2_label = "DLC içeren (has_dlc = 1)", "DLC içermeyen (has_dlc = 0)"
            vars_used = "has_dlc (grup: DLC'li vs. DLC'siz) ve is_very_positive (user_review_score ≥ 80)"
        else:
            g1_cap, g2_label = "Ücretsiz (is_free = True)", "ücretli (is_free = False)"
            vars_used = "is_free (grup: Ücretsiz vs. Ücretli) ve is_very_positive (user_review_score ≥ 80)"
        return {
            "key": key,
            "number": 5,
            "title": "5. İki Örneklem Oran z-Testi",
            "short_name": "İki Örneklem Oran z",
            "tail": t_norm,
            "research_question": (
                f"{g1_cap} oyunlarda 'Yüksek Puanlı / Çok Olumlu' (≥ %80) olma oranı, "
                f"{g2_label} oyunlardaki orandan {verb}?"
            ),
            "h0_latex": rf"H_0: p_1 - p_2 {h0_op} 0",
            "h1_latex": rf"H_1: p_1 - p_2 {h1_op} 0",
            "h0_text": f"{g1_cap} ve {g2_label} oyunların 'Yüksek Puanlı (≥ 80)' oranları eşittir (veya yönün tersindedir).",
            "h1_text": f"{g1_cap} oyunların 'Yüksek Puanlı (≥ 80)' oranı {g2_label} oyunlardakinden {stmt}.",
            "formula_latex": (
                r"z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1 - \hat{p})\left(\frac{1}{n_1} + \frac{1}{n_2}\right)}}, "
                r"\quad \hat{p} = \frac{s_1 + s_2}{n_1 + n_2}"
            ),
            "test_rationale": (
                "İki bağımsız grupta ikili bir başarı göstergesinin (is_very_positive: kullanıcı puanı ≥ 80) "
                "oranları karşılaştırılmaktadır. Her iki grupta da başarı ve başarısızlık sayıları ≥ 10 "
                "normal yaklaşım koşulunu sağladığından birleştirilmiş oran (pooled proportion) ile "
                "İki Örneklem Oran z-Testi uygulanmıştır."
            ),
            "variables_used": vars_used,
        }

    raise KeyError(f"Bilinmeyen senaryo anahtarı: {key!r}")


def get_all_scenarios(**kwargs: Any) -> dict[str, dict[str, Any]]:
    """Beş test senaryosunun tamamı için meta veri sözlüğü döndürür."""
    return {key: get_scenario_metadata(key, **kwargs) for key in SCENARIO_ORDER}


def interpret_alpha_sensitivity(validation_result: dict[str, Any]) -> str:
    """α = 0.01, 0.05 ve 0.10 düzeyleri arasındaki karar değişimini özetler (Bölüm 7)."""
    manual = validation_result["manual"] if "manual" in validation_result else validation_result
    ordered = sorted(manual["decisions"], key=lambda item: item["alpha"])
    rejected_alphas = [item["alpha"] for item in ordered if item["reject"]]
    kept_alphas = [item["alpha"] for item in ordered if not item["reject"]]

    if len(rejected_alphas) == len(ordered):
        return (
            "Test istatistiği en katı düzey olan α = 0.01 dahil tüm anlamlılık düzeylerinde "
            "(0.01, 0.05, 0.10) ret bölgesine düşmektedir; dolayısıyla H₀ kararı α seçiminden "
            "bağımsız olarak istikrarlı biçimde reddedilmektedir."
        )
    if not rejected_alphas:
        return (
            "Test istatistiği en esnek düzey olan α = 0.10 dahil hiçbir anlamlılık düzeyinde "
            "ret bölgesine ulaşamamaktadır; dolayısıyla H₀ tüm düzeylerde (0.01, 0.05, 0.10) "
            "istikrarlı biçimde reddedilemez."
        )

    kept_str = ", ".join(f"α = {a:.2f}" for a in kept_alphas)
    rej_str = ", ".join(f"α = {a:.2f}" for a in rejected_alphas)
    return (
        f"Anlamlılık düzeyinin büyütülmesi ret bölgesini genişlettiğinden karar α'ya duyarlıdır: "
        f"{kept_str} düzeyinde H₀ reddedilemezken, {rej_str} düzeyinde p = {manual['p_value']:.4f} < α "
        f"olduğu için H₀ reddedilmektedir."
    )


def interpret_test_result(
    key: str,
    validation_result: dict[str, Any],
    *,
    alpha: float = 0.05,
    two_prop_group: str = "has_dlc",
    independent_metric: str = "log_playtime",
) -> str:
    """Test sonucunu seçili α düzeyinde araştırma sorusu bağlamında Türkçe olarak yorumlar (Adım 11)."""
    manual = validation_result["manual"] if "manual" in validation_result else validation_result
    details = manual["details"]
    decision_row = _find_decision_for_alpha(manual, alpha)
    reject = bool(decision_row["reject"])
    stat = float(manual["statistic"])
    p_val = float(manual["p_value"])
    p_text = f"{p_val:.4f}" if p_val >= 1e-4 else f"{p_val:.2e}"
    _, _, _, _, tail_adj = _TAIL_SYMBOLS[manual["tail"]]

    if key == "one_sample_t":
        mean_val = float(details["mean"])
        mu0 = float(details["mu0"])
        n = int(details["n"])
        if reject:
            return (
                f"Metacritic puanı bulunan n = {n} oyunda ortalama puan {mean_val:.2f} olarak ölçülmüştür. "
                f"t = {stat:.4f} ve p = {p_text} < {alpha:.2f} olduğundan H₀ reddedilir: Metacritic puanı bulunan popüler Steam "
                f"oyunlarının ortalama eleştirmen puanının {mu0:g} eşiğinden istatistiksel olarak "
                f"anlamlı düzeyde {tail_adj} olduğu sonucuna varılır."
            )
        return (
            f"n = {n} oyunda ortalama Metacritic puanı {mean_val:.2f} olmasına karşın "
            f"t = {stat:.4f} ve p = {p_text} ≥ {alpha:.2f} olduğundan H₀ reddedilemez: ortalamanın "
            f"{mu0:g} eşiğinden {tail_adj} olduğuna dair yeterli istatistiksel kanıt yoktur."
        )

    if key == "one_proportion_z":
        p_hat = float(details["p_hat"])
        p0 = float(details["p0"])
        n = int(details["n"])
        succ = int(details["successes"])
        if reject:
            return (
                f"n = {n} oyun içinde {succ} ücretsiz oyun (p̂ = %{p_hat * 100:.2f}) gözlenmiştir. "
                f"z = {stat:.4f} ve p = {p_text} < {alpha:.2f} olduğundan H₀ reddedilir: popüler Steam "
                f"oyunlarındaki ücretsiz oyun oranının %{p0 * 100:g} referansından istatistiksel olarak "
                f"anlamlı biçimde {tail_adj} olduğu görülür."
            )
        return (
            f"n = {n} oyun içinde {succ} ücretsiz oyun (p̂ = %{p_hat * 100:.2f}) gözlenmiştir. "
            f"z = {stat:.4f} ve p = {p_text} ≥ {alpha:.2f} olduğundan α = {alpha:.2f} düzeyinde H₀ "
            f"reddedilemez: örneklemdeki %{p_hat * 100:.2f} oranı %{p0 * 100:g} eşiğinden {tail_adj} "
            f"olduğuna dair kesin bir kanıt sunmamaktadır."
        )

    if key == "independent_two_sample_t":
        m1, m2 = float(details["mean1"]), float(details["mean2"])
        n1, n2 = int(details["n1"]), int(details["n2"])
        metric_name = (
            "log oynanma süresi (ln dk)"
            if independent_metric == "log_playtime"
            else "kullanıcı inceleme puanı"
        )
        if reject:
            return (
                f"Ücretsiz oyunların (n₁ = {n1}, ort = {m1:.2f}) ve ücretli oyunların "
                f"(n₂ = {n2}, ort = {m2:.2f}) {metric_name} karşılaştırmasında Welch t = {stat:.4f}, "
                f"p = {p_text} < {alpha:.2f} bulunduğundan H₀ reddedilir; ücretsiz oyunların ortalaması "
                f"ücretli oyunlardan istatistiksel olarak anlamlı düzeyde {tail_adj} bulunmuştur."
            )
        return (
            f"Ücretsiz oyunların (n₁ = {n1}, ort = {m1:.2f}) ve ücretli oyunların "
            f"(n₂ = {n2}, ort = {m2:.2f}) {metric_name} ortalamaları birbirine oldukça yakındır. "
            f"Welch t = {stat:.4f} ve p = {p_text} ≥ {alpha:.2f} olduğundan H₀ reddedilemez; "
            f"oyunun ücretsiz veya ücretli olması {metric_name} üzerinde anlamlı bir fark yaratmamaktadır."
        )

    if key == "paired_t":
        m1, m2 = float(details["mean_x1"]), float(details["mean_x2"])
        mdiff = float(details["mean_diff"])
        d0 = float(details.get("d0", 0.0))
        n = int(details["n"])
        if reject:
            return (
                f"n = {n} eşleştirilmiş oyunda kullanıcı puanı ortalaması {m1:.2f}, Metacritic "
                f"ortalaması {m2:.2f} olup ortalama fark d̄ = {mdiff:.2f} puandır. H₀: μ_d = {d0:g} "
                f"testinde t = {stat:.4f}, p = {p_text} < {alpha:.2f} elde edildiğinden H₀ reddedilir: "
                f"kullanıcıların eleştirmenlere kıyasla verdiği ekstra puan farkı {d0:g} puandan "
                f"istatistiksel olarak anlamlı düzeyde {tail_adj} (ortalama {mdiff:.2f} puan) bulunmuştur."
            )
        return (
            f"n = {n} eşleştirilmiş oyunda ortalama fark d̄ = {mdiff:.2f} puan (kullanıcı {m1:.2f} "
            f"vs. Metacritic {m2:.2f}) olup H₀: μ_d = {d0:g} için t = {stat:.4f}, p = {p_text} ≥ {alpha:.2f} "
            f"bulunmuştur. α = {alpha:.2f} düzeyinde H₀ reddedilemez; farkın {d0:g} puandan {tail_adj} "
            f"olduğuna dair yeterli kanıt yoktur."
        )

    if key == "two_proportion_z":
        p1, p2 = float(details["p1_hat"]), float(details["p2_hat"])
        n1, n2 = int(details["n1"]), int(details["n2"])
        g1_name, g2_name = (
            ("DLC içeren oyunlarda", "DLC içermeyen oyunlarda")
            if two_prop_group == "has_dlc"
            else ("ücretsiz oyunlarda", "ücretli oyunlarda")
        )
        if reject:
            return (
                f"Yüksek puanlı (≥ %80) oranı {g1_name} %{p1 * 100:.2f} (n₁ = {n1}), "
                f"{g2_name} %{p2 * 100:.2f} (n₂ = {n2}) bulunmuştur. z = {stat:.4f} ve "
                f"p = {p_text} < {alpha:.2f} olduğundan H₀ reddedilir: birinci gruptaki oran "
                f"ikinci gruptakinden istatistiksel olarak anlamlı düzeyde {tail_adj} bulunmuştur."
            )
        return (
            f"Yüksek puanlı (≥ %80) oranı {g1_name} %{p1 * 100:.2f} (n₁ = {n1}), "
            f"{g2_name} %{p2 * 100:.2f} (n₂ = {n2}) olmakla birlikte z = {stat:.4f} ve "
            f"p = {p_text} ≥ {alpha:.2f} olduğundan α = {alpha:.2f} düzeyinde H₀ reddedilemez."
        )

    raise KeyError(f"Bilinmeyen senaryo anahtarı: {key!r}")


def run_scenario_suite(
    df: pd.DataFrame | None = None,
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    mu0_metacritic: float = 75.0,
    p0_free: float = 0.50,
    d0_paired: float = 0.0,
    independent_metric: str = "log_playtime",
    two_prop_group: str = "has_dlc",
    tails: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Beş senaryoyu meta verileri, doğrulama sonuçları ve α bazlı yorumlarıyla birlikte çalıştırır."""
    dataset = load_cleaned_data() if df is None else df
    validations = run_all_validations(
        dataset,
        alphas=alphas,
        mu0_metacritic=mu0_metacritic,
        p0_free=p0_free,
        d0_paired=d0_paired,
        independent_metric=independent_metric,
        two_prop_group=two_prop_group,
        tails=tails,
    )

    suite: dict[str, dict[str, Any]] = {}
    for key in SCENARIO_ORDER:
        val = validations[key]
        active_tail = val["manual"]["tail"]
        meta = get_scenario_metadata(
            key,
            tail=active_tail,
            mu0_metacritic=mu0_metacritic,
            p0_free=p0_free,
            d0_paired=d0_paired,
            independent_metric=independent_metric,
            two_prop_group=two_prop_group,
        )
        suite[key] = {
            **val,
            "metadata": meta,
            "alpha_sensitivity": interpret_alpha_sensitivity(val),
            "interpretations_by_alpha": {
                float(a): interpret_test_result(
                    key,
                    val,
                    alpha=float(a),
                    two_prop_group=two_prop_group,
                    independent_metric=independent_metric,
                )
                for a in alphas
            },
        }
    return suite


__all__ = [
    "DATASET_METADATA",
    "SCENARIO_ORDER",
    "format_rejection_region",
    "get_scenario_metadata",
    "get_all_scenarios",
    "interpret_alpha_sensitivity",
    "interpret_test_result",
    "run_scenario_suite",
]
