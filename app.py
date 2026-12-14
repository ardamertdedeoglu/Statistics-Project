"""BLM2011 İstatistik ve Olasılık Hesapları Projesi — Etkileşimli Streamlit Arayüzü.

Çalıştırma (proje kök dizininde):
    streamlit run app.py
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

matplotlib.use("Agg")

from src.descriptive_stats import (  # noqa: E402
    SELECTED_QUANTITATIVE_COLUMNS,
    VARIABLE_LABELS_TR,
    compute_covariance_matrix,
    compute_descriptive_summary,
    detect_iqr_outliers,
    format_summary_for_report,
    interpret_numeric_distribution,
)
from src.library_validation import (  # noqa: E402
    build_decision_matrix,
    build_validation_table,
)
from src.manual_tests import (  # noqa: E402
    DECISION_REJECT_TR,
    DEFAULT_ALPHAS,
    TAIL_LABELS_TR,
    decisions_to_frame,
)
from src.preprocessing import (  # noqa: E402
    DEFAULT_PROCESSED_PATH,
    load_cleaned_data,
    preprocess_dataset,
)
from src.scenarios import (  # noqa: E402
    DATASET_METADATA,
    SCENARIO_ORDER,
    format_rejection_region,
    run_scenario_suite,
)
from src.visualizations import (  # noqa: E402
    plot_alpha_comparison,
    plot_has_dlc_distribution,
    plot_is_free_distribution,
    plot_log_playtime_transformation,
    plot_numeric_distribution,
    plot_platform_distribution,
    plot_test_result_distribution,
    plot_top_genres,
)

st.set_page_config(
    page_title="BLM2011 — Steam 2026 Hipotez Testleri",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_TAILS: dict[str, str] = {
    "one_sample_t": "greater",
    "one_proportion_z": "less",
    "independent_two_sample_t": "two-sided",
    "paired_t": "two-sided",
    "two_proportion_z": "two-sided",
}


@st.cache_data(show_spinner=False)
def _load_data_and_summary() -> tuple[pd.DataFrame, dict]:
    """Temiz veri setini ve ön işleme özetini önbellekli olarak yükler."""
    _, summary = preprocess_dataset(save=not DEFAULT_PROCESSED_PATH.exists())
    df = load_cleaned_data()
    return df, summary


def _render_fig(fig: plt.Figure) -> None:
    """Matplotlib figürünü Streamlit'te gösterir ve bellek sızıntısını önlemek için kapatır."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _format_p_value(p_val: float) -> str:
    return f"{p_val:.4f}" if p_val >= 1e-4 else f"{p_val:.2e}"


def _format_critical_values(crit: tuple[float, ...]) -> str:
    if not crit:
        return "-"
    if len(crit) == 2:
        return f"±{crit[1]:.4f}"
    return f"{crit[0]:.4f}"


def _render_sidebar(n_rows: int) -> dict:
    """Kenar çubuğundaki etkileşimli analiz parametrelerini oluşturur."""
    st.sidebar.title("Analiz Parametreleri")
    st.sidebar.caption(f"Aktif temiz veri seti: **{n_rows:,} oyun** (`total_reviews > 1000`)")

    alpha = st.sidebar.select_slider(
        "Anlamlılık Düzeyi (α)",
        options=[0.01, 0.05, 0.10],
        value=0.05,
        format_func=lambda a: f"α = {a:.2f}",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Hipotez Eşik ve Senaryo Ayarları")

    mu0_metacritic = st.sidebar.number_input(
        "Test 1 — Metacritic eşiği (μ₀)",
        min_value=50.0,
        max_value=95.0,
        value=76.0,
        step=0.5,
    )
    p0_free = st.sidebar.slider(
        "Test 2 — Ücretsiz oyun oranı eşiği (p₀)",
        min_value=0.05,
        max_value=0.50,
        value=0.20,
        step=0.01,
        format="%.2f",
    )
    independent_metric = st.sidebar.radio(
        "Test 3 — Bağımsız Welch t-testi değişkeni",
        options=["log_playtime", "user_review_score"],
        index=0,
        format_func=lambda m: (
            "ln(avg_playtime_forever)" if m == "log_playtime" else "user_review_score (0-100)"
        ),
    )
    d0_paired = st.sidebar.number_input(
        "Test 4 — Bağımlı t-testi fark eşiği (d₀)",
        min_value=0.0,
        max_value=15.0,
        value=7.0,
        step=0.5,
        help="d = user_review_score − metacritic_score",
    )
    two_prop_group = st.sidebar.radio(
        "Test 5 — İki oran z-testi gruplaması",
        options=["has_dlc", "is_free"],
        index=0,
        format_func=lambda g: (
            "DLC İçeren vs. DLC İçermeyen (has_dlc)"
            if g == "has_dlc"
            else "Ücretsiz vs. Ücretli (is_free)"
        ),
    )

    return {
        "alpha": float(alpha),
        "mu0_metacritic": float(mu0_metacritic),
        "p0_free": float(p0_free),
        "independent_metric": str(independent_metric),
        "d0_paired": float(d0_paired),
        "two_prop_group": str(two_prop_group),
    }


def _render_tab_dataset(df: pd.DataFrame, summary: dict) -> None:
    """Sekme 1: Veri seti tanıtımı, ön işleme özeti ve temiz veri önizlemesi."""
    st.subheader(DATASET_METADATA["title"])
    st.markdown(
        f"{DATASET_METADATA['source_description']}  \n"
        f"**Veri Seti Erişim Bağlantısı:** [{DATASET_METADATA['source_url']}]({DATASET_METADATA['source_url']})"
    )
    st.info(DATASET_METADATA["preprocessing_notes"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ham Gözlem Sayısı", f"{summary['input_rows']:,}")
    c2.metric("Elenen Kayıt Sayısı", f"{summary['eliminated_rows']:,}")
    c3.metric("Temiz Gözlem Sayısı", f"{summary['output_rows']:,}")
    c4.metric("Veri Korunum Oranı", f"%{summary['retention_rate_pct']:.2f}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Ön İşlemede Elenen Kayıt Dağılımı")
        reason_labels = {
            "missing_or_invalid_core_fields": "Eksik/geçersiz temel alanlar",
            "duplicate_app_id": "Tekrarlayan app_id kayıtları",
            "unreleased_coming_soon": "Henüz çıkmamış oyunlar (coming_soon)",
            "removed_or_placeholder_name": "Kaldırılmış / yer tutucu isimli kayıtlar",
            "out_of_range_numeric_values": "Aralık dışı / negatif sayısal değerler",
            "contradictory_free_with_positive_price": "Ücretsiz işaretli pozitif fiyatlı çelişki",
            "delisted_non_free_zero_price": "Satıştan kalkmış ($0.00 ve is_free=False)",
            "total_reviews_le_1000": "Toplam inceleme sayısı ≤ 1000",
        }
        elim_rows = [
            {
                "Elenme Nedeni": reason_labels.get(k, k),
                "Elenen Satır": v,
            }
            for k, v in summary["eliminated_by_reason"].items()
        ]
        st.dataframe(pd.DataFrame(elim_rows), hide_index=True, width="stretch")

    with col_right:
        st.markdown("#### Test Bazlı Temiz Alt Küme Büyüklükleri")
        subset_labels = {
            "full_cleaned": "Tam temiz veri seti (Test 2 & Test 5)",
            "valid_reviews": "Geçerli kullanıcı incelemesi olanlar",
            "paired_metacritic_and_reviews": "Metacritic & kullanıcı puanı olanlar (Test 1 & Test 4)",
            "paid_positive_price": "Pozitif fiyatlı ücretli oyunlar",
            "positive_playtime": "Pozitif oynanma süreli oyunlar (Test 3)",
        }
        sub_rows = [
            {"Alt Küme": subset_labels.get(k, k), "Gözlem Sayısı (n)": v}
            for k, v in summary["test_subset_sizes"].items()
        ]
        st.dataframe(pd.DataFrame(sub_rows), hide_index=True, width="stretch")

    st.markdown("#### Analizde Kullanılan Değişkenler ve Türleri")
    st.dataframe(
        pd.DataFrame(DATASET_METADATA["variables"]).rename(
            columns={"name": "Değişken", "type": "Tür", "role": "Açıklama / Rol"}
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("#### Temiz Veri Seti Önizlemesi")
    search = st.text_input("Oyun adına göre filtrele", placeholder="Örn: Witcher, Portal, Hades...")
    preview = df[df["name"].str.contains(search, case=False, na=False)] if search else df
    st.caption(f"Gösterilen kayıt: {min(len(preview), 50)} / {len(preview):,}")
    display_cols = [
        "app_id",
        "name",
        "price_usd",
        "is_free",
        "metacritic_score",
        "user_review_score",
        "total_reviews",
        "avg_playtime_forever",
        "peak_ccu",
        "has_dlc",
        "is_very_positive",
    ]
    st.dataframe(preview[display_cols].head(50), hide_index=True, width="stretch")


def _render_tab_descriptive(df: pd.DataFrame) -> None:
    """Sekme 2: Betimsel istatistik tabloları, IQR aykırı değer analizi, kovaryans ve grafikler."""
    st.subheader("Seçili Nicel Değişkenler İçin Betimsel İstatistikler")
    summary_df = compute_descriptive_summary(df, include_outliers=True)
    st.dataframe(format_summary_for_report(summary_df, decimals=3), width="stretch")

    c_out, c_cov = st.columns(2)
    with c_out:
        st.markdown("#### IQR (1.5×IQR) Aykırı Değer Analizi")
        st.dataframe(detect_iqr_outliers(df, round_digits=3), width="stretch")
    with c_cov:
        st.markdown("#### Örneklem Kovaryans Matrisi (ddof = 1)")
        st.dataframe(compute_covariance_matrix(df, round_digits=3), width="stretch")

    st.divider()
    st.subheader("Nicel Değişken Grafikleri (Yan Yana Histogram + Boxplot)")
    col_var, col_scale = st.columns([2, 1])
    with col_var:
        selected_var = st.selectbox(
            "Nicel değişken seçin",
            options=list(SELECTED_QUANTITATIVE_COLUMNS),
            format_func=lambda c: f"{VARIABLE_LABELS_TR.get(c, c)} ({c})",
        )
    with col_scale:
        scale_choice = st.selectbox(
            "Eksen ölçeği",
            options=["auto", "linear", "symlog"],
            format_func=lambda s: {
                "auto": "Otomatik (çarpıkta symlog)",
                "linear": "Doğrusal",
                "symlog": "Simetrik Log (symlog)",
            }[s],
        )

    _render_fig(plot_numeric_distribution(df, selected_var, scale=scale_choice))
    st.info(interpret_numeric_distribution(df, selected_var))

    with st.expander("Oynanma Süresi Logaritma Dönüşümü Karşılaştırması (Test 3 Varsayım Desteği)"):
        st.caption(
            "Aşırı sağa çarpık avg_playtime_forever değişkenine doğal logaritma dönüşümü "
            "uygulandığında çarpıklık katsayısının normale yakınlaştığı görülmektedir."
        )
        _render_fig(plot_log_playtime_transformation(df))

    st.divider()
    st.subheader("Kategorik Değişken Grafikleri")
    cat_c1, cat_c2, cat_c3 = st.columns([2, 1, 1])
    with cat_c1:
        cat_choice = st.selectbox(
            "Kategorik değişken seçin",
            options=["is_free", "genres", "platforms", "has_dlc"],
            format_func=lambda k: {
                "is_free": "Fiyatlandırma Modeli (is_free)",
                "genres": "En Sık Görülen Oyun Türleri (genres)",
                "platforms": "İşletim Sistemi Desteği (platforms_*)",
                "has_dlc": "DLC İçerik Durumu (has_dlc)",
            }[k],
        )
    with cat_c2:
        chart_type = st.selectbox(
            "Grafik türü",
            options=["both", "bar", "pie"],
            format_func=lambda c: {"both": "Yan Yana (Çubuk + Pasta)", "bar": "Çubuk", "pie": "Pasta"}[c],
        )
    with cat_c3:
        top_n = st.slider(
            "İlk kaç tür?",
            min_value=5,
            max_value=15,
            value=10,
            disabled=(cat_choice != "genres"),
        )

    if cat_choice == "is_free":
        _render_fig(plot_is_free_distribution(df, chart_type=chart_type))
    elif cat_choice == "genres":
        _render_fig(plot_top_genres(df, top_n=top_n, chart_type=chart_type))
    elif cat_choice == "platforms":
        _render_fig(plot_platform_distribution(df, chart_type=chart_type))
    else:
        _render_fig(plot_has_dlc_distribution(df, chart_type=chart_type))


def _render_tab_hypothesis(df: pd.DataFrame, params: dict) -> None:
    """Sekme 3: Seçili hipotez testinin 11 adımlık etkileşimli analizi ve doğrulaması."""
    st.subheader("5 Hipotez Testi — 11 Adımlık İnceleme")

    title_map = {
        "one_sample_t": "1. Tek Örneklem Ortalama t-Testi (Metacritic)",
        "one_proportion_z": "2. Tek Örneklem Oran z-Testi (Ücretsiz Oyun Oranı)",
        "independent_two_sample_t": "3. Bağımsız İki Örneklem Welch t-Testi (Ücretsiz vs. Ücretli)",
        "paired_t": "4. Bağımlı İki Örneklem t-Testi (Kullanıcı − Metacritic)",
        "two_proportion_z": "5. İki Örneklem Oran z-Testi (Yüksek Puanlı ≥ 80 Oranı)",
    }

    col_sel, col_tail = st.columns([2, 1])
    with col_sel:
        selected_key = st.selectbox(
            "İncelenecek hipotez testini seçin",
            options=list(SCENARIO_ORDER),
            format_func=lambda k: title_map[k],
        )
    with col_tail:
        tail_options = ["two-sided", "greater", "less"]
        default_idx = tail_options.index(DEFAULT_TAILS[selected_key])
        selected_tail = st.selectbox(
            "Test yönü (kuyruk)",
            options=tail_options,
            index=default_idx,
            key=f"tail_{selected_key}",
            format_func=lambda t: TAIL_LABELS_TR[t],
        )

    suite = run_scenario_suite(
        df,
        alphas=DEFAULT_ALPHAS,
        mu0_metacritic=params["mu0_metacritic"],
        p0_free=params["p0_free"],
        d0_paired=params["d0_paired"],
        independent_metric=params["independent_metric"],
        two_prop_group=params["two_prop_group"],
        tails={selected_key: selected_tail},
    )
    item = suite[selected_key]
    meta = item["metadata"]
    manual = item["manual"]
    alpha = params["alpha"]
    decision_entry = next(d for d in manual["decisions"] if abs(d["alpha"] - alpha) < 1e-9)

    # Adım 1-4: Araştırma Sorusu, Hipotezler, Yön ve Test Seçim Gerekçesi
    st.markdown(f"### {meta['title']}")
    st.markdown(f"**1. Araştırma Sorusu:** {meta['research_question']}")

    h_col1, h_col2 = st.columns(2)
    with h_col1:
        st.markdown("**2. Hipotezler (H₀ ve H₁):**")
        st.latex(meta["h0_latex"])
        st.latex(meta["h1_latex"])
    with h_col2:
        st.markdown("**Kullanılan Ders Formülü:**")
        st.latex(meta["formula_latex"])
        st.caption(f"**3. Test Yönü:** {manual['tail_label']}  |  **Değişkenler:** {meta['variables_used']}")

    st.markdown(f"**4. Test Seçim Gerekçesi:** {meta['test_rationale']}")

    # Adım 5: Varsayım Kontrolleri
    st.markdown("**5. Varsayım Kontrolleri:**")
    assumptions = item["assumptions"]
    if "equal_variance" in assumptions:
        st.write(f"- {assumptions['equal_variance']['note']}")
        st.write(f"- {assumptions['group1']['note']}")
        st.write(f"- {assumptions['group2']['note']}")
    else:
        st.write(f"- {assumptions['note']}")

    # Adım 6-10: Sayısal Sonuçlar, Ret Bölgesi ve Karar
    st.divider()
    symbol = "t" if manual["distribution"] == "t" else "z"
    rej_region_text = format_rejection_region(
        decision_entry["critical_values"], manual["tail"], manual["distribution"]
    )
    st.markdown(
        f"**6. Anlamlılık Düzeyi:** `α = {alpha:.2f}`  |  "
        f"**8. Ret Bölgesi:** `{rej_region_text}`"
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"7. Test İstatistiği ({symbol}_hesap)", f"{manual['statistic']:.4f}")
    m2.metric(f"8. Kritik Değer ({symbol}_kritik)", _format_critical_values(decision_entry["critical_values"]))
    m3.metric("9. p-Değeri", _format_p_value(manual["p_value"]))
    m4.metric("Serbestlik Derecesi", "-" if manual["df"] is None else f"{manual['df']:.2f}")
    m5.metric(f"10. Karar (α = {alpha:.2f})", decision_entry["decision"])

    crit_rule_text = (
        f"{symbol}_hesap = {manual['statistic']:.4f} ret bölgesinde ({rej_region_text})"
        if decision_entry["reject"]
        else f"{symbol}_hesap = {manual['statistic']:.4f} ret bölgesi dışında ({rej_region_text})"
    )
    p_cmp = "<" if manual["p_value"] < alpha else "≥"
    st.caption(
        f"**10. Karar Doğrulaması:** Kritik değer yöntemi ({crit_rule_text}) ve "
        f"p-değeri yöntemi (`p = {_format_p_value(manual['p_value'])} {p_cmp} α = {alpha:.2f}`) "
        f"aynı sonucu vermektedir → **{decision_entry['decision']}**."
    )

    # Teorik dağılım grafiği
    _render_fig(
        plot_test_result_distribution(
            manual,
            alpha=alpha,
            title=f"{meta['title']} ({manual['tail_label']}, α = {alpha:.2f})",
        )
    )

    # Karar tablosu + Kütüphane doğrulama tablosu
    t_left, t_right = st.columns(2)
    with t_left:
        st.markdown("#### α = 0.01 / 0.05 / 0.10 Kritik Değer ve Karar Tablosu")
        st.dataframe(decisions_to_frame(manual), hide_index=True, width="stretch")
    with t_right:
        st.markdown("#### Manuel Formül vs. Hazır Kütüphane Doğrulaması")
        st.caption(f"Doğrulama fonksiyonu: `{item['library']['function']}`")
        st.dataframe(item["comparison"], hide_index=True, width="stretch")
        if item["all_match"]:
            st.success("Manuel hesaplama ile kütüphane sonucu tolerans dahilinde birebir uyumlu.")
        else:
            st.error("Manuel hesaplama ile kütüphane sonucu arasında fark tespit edildi.")

    # Adım 11: Yorumlama ve α duyarlılığı
    st.markdown(f"**11. Araştırma Sorusu Kapsamında Yorum (α = {alpha:.2f}):**")
    interp = item["interpretations_by_alpha"][alpha]
    if decision_entry["decision"] == DECISION_REJECT_TR:
        st.success(interp)
    else:
        st.info(interp)
    st.caption(f"**α Duyarlılık Notu:** {item['alpha_sensitivity']}")

    with st.expander("α = 0.01, 0.05 ve 0.10 Ret Bölgeleri Karşılaştırma Grafiği"):
        _render_fig(plot_alpha_comparison(manual))


def _render_tab_comparison(df: pd.DataFrame, params: dict) -> None:
    """Sekme 4: 5 testin toplu α karar matrisi, kütüphane doğrulaması ve duyarlılık özeti."""
    suite = run_scenario_suite(
        df,
        alphas=DEFAULT_ALPHAS,
        mu0_metacritic=params["mu0_metacritic"],
        p0_free=params["p0_free"],
        d0_paired=params["d0_paired"],
        independent_metric=params["independent_metric"],
        two_prop_group=params["two_prop_group"],
    )

    st.subheader("Karşılaştırmalı α Karar Matrisi (α = 0.01 / 0.05 / 0.10)")
    st.dataframe(build_decision_matrix(suite), hide_index=True, width="stretch")

    st.markdown("#### Anlamlılık Düzeyinin (α) Kararlara Etkisi")
    sens_rows = [
        {
            "Test": suite[k]["metadata"]["title"],
            "p-Değeri": _format_p_value(suite[k]["manual"]["p_value"]),
            "α Duyarlılık Değerlendirmesi": suite[k]["alpha_sensitivity"],
        }
        for k in SCENARIO_ORDER
    ]
    st.dataframe(pd.DataFrame(sens_rows), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Manuel Formüller vs. Hazır Kütüphaneler — Toplu Doğrulama Tablosu")
    val_table = build_validation_table(suite)
    if bool(val_table["Uyumlu"].all()):
        st.success("5 hipotez testinin tamamında manuel hesaplamalar `scipy.stats` ve `statsmodels` ile birebir uyumludur.")
    else:
        st.error("Bazı metriklerde uyumsuzluk tespit edildi; tabloyu inceleyin.")
    st.dataframe(val_table, hide_index=True, width="stretch")


def main() -> None:
    st.title("📊 BLM2011 — Steam 2026 Veri Seti Üzerinde Hipotez Testleri")
    st.caption(
        "Ders formülleriyle manuel hesaplanan 5 hipotez testi, kütüphane doğrulamaları, "
        "betimsel istatistikler ve α = 0.01 / 0.05 / 0.10 karşılaştırmalı analizi"
    )

    df, summary = _load_data_and_summary()
    params = _render_sidebar(len(df))

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Veri Seti & Ön İşleme",
            "2. Betimsel İstatistikler & Grafikler",
            "3. Hipotez Testleri (11 Adım)",
            "4. Karşılaştırmalı Analiz & Doğrulama",
        ]
    )

    with tab1:
        _render_tab_dataset(df, summary)
    with tab2:
        _render_tab_descriptive(df)
    with tab3:
        _render_tab_hypothesis(df, params)
    with tab4:
        _render_tab_comparison(df, params)


if __name__ == "__main__":
    main()
