"""Steam 2026 veri seti için betimsel istatistik görselleştirme modülü.

Bu modül:
1. Seçili her nicel değişken için yan yana **Histogram (Ortalama ve Medyan çizgileriyle) + Boxplot**
   çizen fonksiyonlar sunar (``plot_numeric_distribution``, ``plot_all_numeric_distributions``,
   ``plot_numeric_distributions_grid``).
2. Kategorik değişkenler için **Çubuk (Bar)** ve **Pasta (Pie/Donut)** grafiği fonksiyonları sunar:
   - ``is_free`` (Ücretsiz / Ücretli dağılımı): ``plot_is_free_distribution``
   - En sık görülen oyun türleri (``genres``): ``plot_top_genres``
   - İşletim sistemi desteği ve kombinasyonları (``platforms_win``, ``platforms_mac``,
     ``platforms_linux``): ``plot_platform_distribution``
   - Genel amaçlı kategorik çubuk/pasta çizici: ``plot_categorical_bar_or_pie``
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.descriptive_stats import (
    SELECTED_QUANTITATIVE_COLUMNS,
    VARIABLE_LABELS_TR,
    _prepare_quantitative_frame,
    detect_series_outliers,
)
from src.preprocessing import PROJECT_ROOT, load_cleaned_data

DEFAULT_FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"

# Renk körü dostu akademik renk paleti
COLOR_PRIMARY: str = "#2563EB"
COLOR_MEAN: str = "#DC2626"
COLOR_MEDIAN: str = "#059669"
COLOR_BOX_FILL: str = "#93C5FD"
COLOR_OUTLIER: str = "#475569"
CATEGORICAL_PALETTE: tuple[str, ...] = (
    "#2563EB",
    "#059669",
    "#F59E0B",
    "#7C3AED",
    "#DC2626",
    "#0891B2",
    "#EA580C",
    "#4F46E5",
    "#0D9488",
    "#BE185D",
    "#65A30D",
    "#64748B",
)

ChartKind = Literal["bar", "pie", "both"]
ScaleKind = Literal["auto", "linear", "symlog"]


def apply_plot_theme() -> None:
    """Tüm grafikler için okunaklı, Türkçe karakter uyumlu akademik görsel temayı uygular."""
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        },
    )


def _save_figure(fig: Figure, save_path: str | Path | None, dpi: int = 300) -> None:
    """Belirtilmişse figürü hedef yola yüksek çözünürlüklü olarak kaydeder."""
    if save_path is None:
        return
    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")


def _resolve_scale(series: pd.Series, scale: ScaleKind) -> Literal["linear", "symlog"]:
    """Aşırı sağa çarpık (güç yasası) değişkenlerde otomatik olarak symlog ölçeğini seçer."""
    if scale in ("linear", "symlog"):
        return scale
    q3 = float(series.quantile(0.75))
    max_val = float(series.max())
    skew_val = abs(float(series.skew())) if len(series) > 2 else 0.0
    if skew_val > 5.0 and max_val > max(q3, 1.0) * 20.0:
        return "symlog"
    return "linear"


def _build_histogram_bins(
    clean: pd.Series,
    bins: int | str,
    resolved_scale: Literal["linear", "symlog"],
    linthresh: float = 10.0,
) -> int | str | np.ndarray:
    """Doğrusal veya simetrik logaritmik eksen için uygun histogram aralıklarını üretir."""
    if resolved_scale == "linear":
        return bins

    n_bins = bins if isinstance(bins, int) else 32
    max_val = float(clean.max())
    min_val = float(clean.min())
    if max_val <= linthresh:
        return n_bins

    linear_part = np.linspace(min(0.0, min_val), linthresh, 5, endpoint=False)
    log_part = np.geomspace(linthresh, max_val * 1.02, max(n_bins - 4, 12))
    return np.unique(np.concatenate([linear_part, log_part]))


def _draw_hist_and_box_on_axes(
    clean: pd.Series,
    *,
    ax_hist: Axes,
    ax_box: Axes,
    var_label: str,
    bins: int | str = 30,
    scale: ScaleKind = "auto",
    show_kde: bool = True,
) -> None:
    """Verilen eksen çifti üzerine yan yana Histogram (Ortalama/Medyan çizgili) ve Boxplot çizer."""
    mean_val = float(clean.mean())
    median_val = float(clean.median())
    std_val = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    skew_val = float(clean.skew()) if len(clean) > 2 else 0.0
    outlier_info = detect_series_outliers(clean)

    resolved_scale = _resolve_scale(clean, scale)
    linthresh = 10.0
    hist_bins = _build_histogram_bins(clean, bins, resolved_scale, linthresh=linthresh)

    # 1. Sol Panel: Histogram + Ortalama & Medyan Çizgileri
    sns.histplot(
        x=clean,
        bins=hist_bins,
        kde=(show_kde and resolved_scale == "linear"),
        color=COLOR_PRIMARY,
        alpha=0.55,
        edgecolor="white",
        linewidth=0.7,
        ax=ax_hist,
    )

    ax_hist.axvline(
        mean_val,
        color=COLOR_MEAN,
        linestyle="--",
        linewidth=2.1,
        label=f"Ortalama: {mean_val:,.2f}",
    )
    ax_hist.axvline(
        median_val,
        color=COLOR_MEDIAN,
        linestyle="-.",
        linewidth=2.1,
        label=f"Medyan: {median_val:,.2f}",
    )

    scale_suffix = " [Simetrik Log Ölçek]" if resolved_scale == "symlog" else ""
    if resolved_scale == "symlog":
        ax_hist.set_xscale("symlog", linthresh=linthresh)
        if float(clean.min()) >= 0.0:
            ax_hist.set_xlim(left=0.0)

    ax_hist.set_ylim(top=ax_hist.get_ylim()[1] * 1.26)
    ax_hist.set_title(f"{var_label} — Histogram")
    ax_hist.set_xlabel(f"{var_label}{scale_suffix}")
    ax_hist.set_ylabel("Oyun Sayısı (Frekans)")
    ax_hist.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    stats_badge = (
        f"n = {len(clean):,}\n"
        f"Std (s) = {std_val:,.2f}\n"
        f"IQR = {outlier_info['iqr']:,.2f}\n"
        f"Çarpıklık = {skew_val:.2f}\n"
        f"Aykırı = {outlier_info['outlier_count']} (%{outlier_info['outlier_pct']:.1f})"
    )
    ax_hist.text(
        0.03,
        0.96,
        stats_badge,
        transform=ax_hist.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
            "alpha": 0.92,
        },
    )

    # 2. Sağ Panel: Boxplot (Q1, Medyan, Q3, Bıyıklar, Aykırı Değerler ve Ortalama İşareti)
    ax_box.boxplot(
        clean.to_numpy(),
        vert=False,
        widths=0.42,
        patch_artist=True,
        showmeans=True,
        boxprops={"facecolor": COLOR_BOX_FILL, "edgecolor": COLOR_PRIMARY, "linewidth": 1.4},
        medianprops={"color": COLOR_MEDIAN, "linewidth": 2.3},
        meanprops={
            "marker": "D",
            "markerfacecolor": COLOR_MEAN,
            "markeredgecolor": "white",
            "markersize": 7.5,
        },
        whiskerprops={"color": COLOR_PRIMARY, "linewidth": 1.3, "linestyle": "-"},
        capprops={"color": COLOR_PRIMARY, "linewidth": 1.3},
        flierprops={
            "marker": "o",
            "markerfacecolor": COLOR_OUTLIER,
            "markeredgecolor": "none",
            "markersize": 4.2,
            "alpha": 0.45,
        },
    )

    if resolved_scale == "symlog":
        ax_box.set_xscale("symlog", linthresh=linthresh)
        if float(clean.min()) >= 0.0:
            ax_box.set_xlim(left=-0.5)

    ax_box.set_title(f"{var_label} — Kutu Grafiği (Boxplot)")
    ax_box.set_xlabel(f"{var_label}{scale_suffix}")
    ax_box.set_yticks([])

    # Boxplot üzerine Q1, Medyan, Q3 ve Ortalama özet lejandı
    box_handles = [
        plt.Line2D([0], [0], color=COLOR_MEDIAN, lw=2.3, label=f"Medyan (Q2): {median_val:,.2f}"),
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=COLOR_MEAN,
            markersize=7.5,
            label=f"Ortalama: {mean_val:,.2f}",
        ),
        plt.Line2D(
            [0],
            [0],
            color=COLOR_PRIMARY,
            lw=1.4,
            label=f"Q1: {outlier_info['q1']:,.2f} | Q3: {outlier_info['q3']:,.2f}",
        ),
    ]
    ax_box.legend(
        handles=box_handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )


# ---------------------------------------------------------------------------
# Nicel Değişken Grafikleri (Yan Yana Histogram + Boxplot)
# ---------------------------------------------------------------------------


def plot_numeric_distribution(
    df: pd.DataFrame,
    column: str,
    *,
    bins: int | str = 30,
    scale: ScaleKind = "auto",
    show_kde: bool = True,
    figsize: tuple[float, float] = (13.5, 4.8),
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Tek bir nicel değişken için yan yana Histogram (Ortalama/Medyan çizgili) + Boxplot çizer.

    Args:
        df: Analiz veri seti (``pd.DataFrame``).
        column: Çizilecek nicel sütun adı (ör. ``"price_usd"``, ``"user_review_score"``).
        bins: Histogram dilim sayısı veya kural adı (varsayılan ``30``).
        scale: ``"auto"`` (aşırı çarpık değişkenlerde ``symlog``), ``"linear"`` veya ``"symlog"``.
        show_kde: Doğrusal ölçekli histogramda yoğunluk eğrisi gösterilsin mi.
        figsize: Figür boyutu ``(genişlik, yükseklik)``.
        title: Özel üst başlık. Belirtilmezse değişkenin Türkçe etiketi kullanılır.
        save_path: Belirtilirse figür bu dosya yoluna (300 DPI) kaydedilir.

    Returns:
        Oluşturulan ``matplotlib.figure.Figure`` nesnesi.
    """
    apply_plot_theme()
    prepared = _prepare_quantitative_frame(df, [column])
    clean = prepared[column].dropna()
    if clean.empty:
        raise ValueError(f"{column!r} sütununda çizilebilecek geçerli gözlem bulunamadı.")

    var_label = VARIABLE_LABELS_TR.get(column, column)
    fig, (ax_hist, ax_box) = plt.subplots(
        1,
        2,
        figsize=figsize,
        gridspec_kw={"width_ratios": [1.3, 1.0]},
    )

    _draw_hist_and_box_on_axes(
        clean,
        ax_hist=ax_hist,
        ax_box=ax_box,
        var_label=var_label,
        bins=bins,
        scale=scale,
        show_kde=show_kde,
    )

    fig.suptitle(title or f"{var_label} Dağılım Analizi", y=1.02)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_all_numeric_distributions(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    bins: int | str = 30,
    scale: ScaleKind = "auto",
    save_dir: str | Path | None = None,
) -> dict[str, Figure]:
    """Seçili tüm nicel değişkenler için ayrı ayrı yan yana Histogram + Boxplot figürleri üretir.

    Args:
        df: Analiz veri seti.
        columns: Çizilecek nicel sütun listesi (varsayılan ``SELECTED_QUANTITATIVE_COLUMNS``).
        bins: Histogram dilim sayısı.
        scale: Eksen ölçeklendirme modu (``"auto"``, ``"linear"``, ``"symlog"``).
        save_dir: Belirtilirse her figürü ``<save_dir>/numeric_<column>.png`` olarak kaydeder.

    Returns:
        ``{sütun_adı: Figure}`` sözlüğü.
    """
    target_cols = list(columns) if columns is not None else list(SELECTED_QUANTITATIVE_COLUMNS)
    out_dir = Path(save_dir) if save_dir is not None else None
    figures: dict[str, Figure] = {}

    for col in target_cols:
        file_path = out_dir / f"numeric_{col}.png" if out_dir is not None else None
        figures[col] = plot_numeric_distribution(
            df,
            col,
            bins=bins,
            scale=scale,
            save_path=file_path,
        )
    return figures


def plot_numeric_distributions_grid(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    bins: int | str = 30,
    scale: ScaleKind = "auto",
    row_height: float = 3.8,
    save_path: str | Path | None = None,
) -> Figure:
    """Seçili tüm nicel değişkenleri tek bir ``N x 2`` (Histogram | Boxplot) ızgara figüründe çizer."""
    apply_plot_theme()
    target_cols = list(columns) if columns is not None else list(SELECTED_QUANTITATIVE_COLUMNS)
    prepared = _prepare_quantitative_frame(df, target_cols)

    n_rows = len(target_cols)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(14.0, row_height * n_rows),
        gridspec_kw={"width_ratios": [1.3, 1.0]},
        squeeze=False,
    )

    for idx, col in enumerate(target_cols):
        clean = prepared[col].dropna()
        var_label = VARIABLE_LABELS_TR.get(col, col)
        _draw_hist_and_box_on_axes(
            clean,
            ax_hist=axes[idx, 0],
            ax_box=axes[idx, 1],
            var_label=var_label,
            bins=bins,
            scale=scale,
        )

    fig.suptitle(
        "Seçili Nicel Değişkenlerin Dağılımı (Histogram ve Kutu Grafikleri)",
        y=1.005,
        fontsize=14.5,
    )
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Kategorik Değişken Grafikleri (Çubuk ve Pasta Grafikleri)
# ---------------------------------------------------------------------------


def _draw_bar_chart(
    ax: Axes,
    labels: Sequence[str],
    counts: Sequence[int],
    percentages: Sequence[float],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    horizontal: bool = False,
    colors: Sequence[str] | None = None,
) -> None:
    """Tek bir eksen üzerine sayı + yüzde etiketli dikey veya yatay çubuk grafiği çizer."""
    palette = list(colors) if colors is not None else list(CATEGORICAL_PALETTE[: len(labels)])
    max_count = max(counts) if counts else 1

    if horizontal:
        y_pos = np.arange(len(labels))
        bars = ax.barh(
            y_pos,
            counts,
            color=palette,
            edgecolor="white",
            height=0.66,
            alpha=0.9,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max_count * 1.24)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        for bar, cnt, pct in zip(bars, counts, percentages):
            ax.text(
                bar.get_width() + max_count * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{cnt:,} (%{pct:.1f})",
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="normal",
            )
    else:
        x_pos = np.arange(len(labels))
        bars = ax.bar(
            x_pos,
            counts,
            color=palette,
            edgecolor="white",
            width=0.56,
            alpha=0.9,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, max_count * 1.18)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        for bar, cnt, pct in zip(bars, counts, percentages):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_count * 0.018,
                f"{cnt:,}\n(%{pct:.1f})",
                va="bottom",
                ha="center",
                fontsize=9.2,
                fontweight="normal",
            )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _draw_pie_chart(
    ax: Axes,
    labels: Sequence[str],
    counts: Sequence[int],
    *,
    title: str,
    donut: bool = True,
    colors: Sequence[str] | None = None,
) -> None:
    """Tek bir eksen üzerine sayı + yüzde etiketli pasta (veya halka/donut) grafiği çizer."""
    palette = list(colors) if colors is not None else list(CATEGORICAL_PALETTE[: len(labels)])
    total = sum(counts)

    def _autopct(pct: float) -> str:
        if pct < 4.5:
            return ""
        count_val = int(round(pct * total / 100.0))
        return f"%{pct:.1f}\n({count_val:,})"

    wedge_props = {"edgecolor": "white", "linewidth": 1.8}
    if donut:
        wedge_props["width"] = 0.52

    wedges, _, autotexts = ax.pie(
        counts,
        labels=None,
        autopct=_autopct,
        startangle=140,
        pctdistance=0.73 if donut else 0.62,
        colors=palette,
        wedgeprops=wedge_props,
    )
    for autotext in autotexts:
        autotext.set_fontsize(8.8)
        autotext.set_fontweight("bold")
        autotext.set_color("#0F172A")

    legend_labels = [
        f"{lbl}: {cnt:,} (%{cnt / total * 100.0:.1f})" if total > 0 else lbl
        for lbl, cnt in zip(labels, counts)
    ]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.96, 0.5),
        frameon=True,
        facecolor="white",
        fontsize=9.0,
    )
    ax.set_title(title)


def plot_categorical_bar_or_pie(
    counts_series: pd.Series,
    *,
    chart_type: ChartKind = "bar",
    denominator: int | None = None,
    title: str = "Kategorik Dağılım",
    xlabel: str = "Kategori",
    ylabel: str = "Oyun Sayısı",
    horizontal: bool = False,
    donut: bool = True,
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Frekans serisinden çubuk grafiği, pasta grafiği veya her ikisini yan yana üretir.

    Args:
        counts_series: İndeksi kategori etiketleri, değerleri frekans olan ``pd.Series``.
        chart_type: ``"bar"``, ``"pie"`` veya ``"both"``.
        denominator: Yüzde hesabı için payda (belirtilmezse ``counts_series.sum()`` kullanılır).
        title: Grafik başlığı.
        xlabel: Çubuk grafiği X ekseni etiketi.
        ylabel: Çubuk grafiği Y ekseni etiketi.
        horizontal: Çubuk grafiğinin yatay çizilip çizilmeyeceği.
        donut: Pasta grafiğinin halka (donut) stilinde çizilip çizilmeyeceği.
        figsize: Özel figür boyutu.
        save_path: Belirtilirse figür diske kaydedilir.

    Returns:
        Oluşturulan ``matplotlib.figure.Figure`` nesnesi.
    """
    apply_plot_theme()
    labels = [str(idx) for idx in counts_series.index]
    counts = [int(val) for val in counts_series.to_numpy()]
    total = int(denominator) if denominator is not None else max(sum(counts), 1)
    percentages = [(cnt / total) * 100.0 for cnt in counts]
    colors = [CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i in range(len(labels))]

    if chart_type == "bar":
        fig, ax = plt.subplots(figsize=figsize or (8.5, 5.0))
        _draw_bar_chart(
            ax,
            labels,
            counts,
            percentages,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            horizontal=horizontal,
            colors=colors,
        )
    elif chart_type == "pie":
        fig, ax = plt.subplots(figsize=figsize or (8.0, 5.2))
        _draw_pie_chart(ax, labels, counts, title=title, donut=donut, colors=colors)
    elif chart_type == "both":
        fig, (ax_bar, ax_pie) = plt.subplots(
            1,
            2,
            figsize=figsize or (14.2, 5.2),
            gridspec_kw={"width_ratios": [1.15, 1.0]},
        )
        _draw_bar_chart(
            ax_bar,
            labels,
            counts,
            percentages,
            title="Çubuk Grafiği (Frekans)",
            xlabel=xlabel,
            ylabel=ylabel,
            horizontal=horizontal,
            colors=colors,
        )
        _draw_pie_chart(
            ax_pie,
            labels,
            counts,
            title="Pasta Grafiği (Oransal Dağılım)",
            donut=donut,
            colors=colors,
        )
        fig.suptitle(title, y=1.02)
    else:
        raise ValueError(f"Geçersiz chart_type={chart_type!r}. 'bar', 'pie' veya 'both' olmalıdır.")

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_is_free_distribution(
    df: pd.DataFrame,
    *,
    chart_type: ChartKind = "both",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """``is_free`` (Ücretli vs Ücretsiz oyunlar) değişkeni için çubuk ve/veya pasta grafiği çizer."""
    if "is_free" not in df.columns:
        raise KeyError("'is_free' sütunu veri setinde bulunamadı.")

    mapped = (
        df["is_free"]
        .astype(bool)
        .map({False: "Ücretli (Paid)", True: "Ücretsiz (Free-to-Play)"})
    )
    counts = mapped.value_counts().reindex(
        ["Ücretli (Paid)", "Ücretsiz (Free-to-Play)"], fill_value=0
    )

    return plot_categorical_bar_or_pie(
        counts,
        chart_type=chart_type,
        title="Oyunların Fiyatlandırma Modeli Dağılımı (is_free)",
        xlabel="Fiyatlandırma Modeli",
        ylabel="Oyun Sayısı",
        horizontal=False,
        figsize=figsize,
        save_path=save_path,
    )


def extract_top_genres(
    df: pd.DataFrame,
    *,
    top_n: int = 10,
) -> pd.DataFrame:
    """Virgülle ayrılmış ``genres`` sütununu ayrıştırarak en sık görülen oyun türlerini özetler.

    Returns:
        ``genre``, ``game_count``, ``pct_of_games`` ve ``pct_of_genre_tags`` sütunlu ``pd.DataFrame``.
    """
    if top_n < 1:
        raise ValueError("top_n en az 1 olmalıdır.")
    if "genres" not in df.columns:
        raise KeyError("'genres' sütunu veri setinde bulunamadı.")

    n_games = max(int(df["genres"].notna().sum()), 1)
    exploded = (
        df["genres"]
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    exploded = exploded[exploded != ""]
    total_tags = max(int(len(exploded)), 1)

    value_counts = exploded.value_counts().head(top_n)
    return pd.DataFrame(
        {
            "genre": value_counts.index.astype(str),
            "game_count": value_counts.to_numpy(dtype="int64"),
            "pct_of_games": (value_counts.to_numpy(dtype="float64") / n_games) * 100.0,
            "pct_of_genre_tags": (value_counts.to_numpy(dtype="float64") / total_tags) * 100.0,
        }
    )


def plot_top_genres(
    df: pd.DataFrame,
    *,
    top_n: int = 10,
    chart_type: ChartKind = "bar",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """En sık görülen ``top_n`` oyun türü (``genres``) için çubuk ve/veya pasta grafiği çizer.

    Not:
        Bir oyun birden fazla türe sahip olabildiği için çubuk grafiğinde yüzdeler türü barındıran
        oyun oranını (``oyun_sayısı / toplam_oyun``), pasta grafiğinde ise toplam tür etiketleri
        içindeki payı (ilk ``top_n`` tür + ``Diğer``) gösterir.
    """
    apply_plot_theme()
    top_df = extract_top_genres(df, top_n=top_n)
    n_games = max(int(df["genres"].notna().sum()), 1)

    exploded = (
        df["genres"]
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    exploded = exploded[exploded != ""]
    all_tag_counts = exploded.value_counts()
    top_tag_counts = all_tag_counts.head(top_n)
    other_count = int(all_tag_counts.iloc[top_n:].sum())
    pie_series = top_tag_counts.copy()
    if other_count > 0:
        pie_series["Diğer Türler"] = other_count

    bar_labels = top_df["genre"].tolist()
    bar_counts = top_df["game_count"].astype(int).tolist()
    bar_pcts = top_df["pct_of_games"].astype(float).tolist()
    bar_colors = [CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i in range(len(bar_labels))]
    pie_colors = [
        CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i in range(len(pie_series))
    ]

    if chart_type == "bar":
        fig, ax = plt.subplots(figsize=figsize or (9.8, 5.8))
        _draw_bar_chart(
            ax,
            bar_labels,
            bar_counts,
            bar_pcts,
            title=f"En Sık Görülen İlk {top_n} Oyun Türü (n = {n_games:,} Oyun)",
            xlabel="Oyun Sayısı (ve Oyunların Yüzdesi)",
            ylabel="Oyun Türü (Genre)",
            horizontal=True,
            colors=bar_colors,
        )
    elif chart_type == "pie":
        fig, ax = plt.subplots(figsize=figsize or (9.0, 5.8))
        _draw_pie_chart(
            ax,
            [str(k) for k in pie_series.index],
            [int(v) for v in pie_series.to_numpy()],
            title=f"Oyun Türü Etiketlerinin Pay Dağılımı (İlk {top_n} + Diğer)",
            donut=True,
            colors=pie_colors,
        )
    elif chart_type == "both":
        fig, (ax_bar, ax_pie) = plt.subplots(
            1,
            2,
            figsize=figsize or (15.5, 6.0),
            gridspec_kw={"width_ratios": [1.2, 1.0]},
        )
        _draw_bar_chart(
            ax_bar,
            bar_labels,
            bar_counts,
            bar_pcts,
            title=f"En Sık Görülen İlk {top_n} Oyun Türü",
            xlabel="Oyun Sayısı (ve Oyunların %'si)",
            ylabel="Oyun Türü",
            horizontal=True,
            colors=bar_colors,
        )
        _draw_pie_chart(
            ax_pie,
            [str(k) for k in pie_series.index],
            [int(v) for v in pie_series.to_numpy()],
            title="Toplam Tür Etiketleri İçindeki Pay",
            donut=True,
            colors=pie_colors,
        )
    else:
        raise ValueError(f"Geçersiz chart_type={chart_type!r}. 'bar', 'pie' veya 'both' olmalıdır.")

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_platform_distribution(
    df: pd.DataFrame,
    *,
    chart_type: ChartKind = "both",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """``platforms_win``, ``platforms_mac``, ``platforms_linux`` için çubuk ve/veya pasta grafiği çizer.

    - Çubuk grafiği: Her işletim sistemini destekleyen oyun sayısını ve tüm oyunlar içindeki
      destek oranını (%) karşılaştırır.
    - Pasta grafiği: Birbirini dışlayan (ayrık) işletim sistemi kombinasyonlarının
      (``Yalnızca Windows``, ``Win + macOS + Linux``, ``Win + macOS``, ``Win + Linux`` vb.)
      %100'e tamamlanan dağılımını gösterir.
    """
    apply_plot_theme()
    platform_cols = ("platforms_win", "platforms_mac", "platforms_linux")
    missing = [c for c in platform_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Eksik platform sütunları: {missing}")

    n_total = max(int(len(df)), 1)
    win = df["platforms_win"].astype(bool)
    mac = df["platforms_mac"].astype(bool)
    linux = df["platforms_linux"].astype(bool)

    support_labels = ["Windows", "macOS", "Linux"]
    support_counts = [int(win.sum()), int(mac.sum()), int(linux.sum())]
    support_pcts = [(cnt / n_total) * 100.0 for cnt in support_counts]
    support_colors = [CATEGORICAL_PALETTE[0], CATEGORICAL_PALETTE[1], CATEGORICAL_PALETTE[2]]

    # Ayrık platform kombinasyonları
    def _combo_label(row_win: bool, row_mac: bool, row_linux: bool) -> str:
        active: list[str] = []
        if row_win:
            active.append("Windows")
        if row_mac:
            active.append("macOS")
        if row_linux:
            active.append("Linux")
        if not active:
            return "Belirtilmemiş"
        if len(active) == 1:
            return f"Yalnızca {active[0]}"
        return " + ".join(active)

    combo_series = pd.Series(
        [
            _combo_label(w, m, l)
            for w, m, l in zip(win.to_numpy(), mac.to_numpy(), linux.to_numpy())
        ]
    ).value_counts()
    combo_labels = [str(k) for k in combo_series.index]
    combo_counts = [int(v) for v in combo_series.to_numpy()]
    combo_colors = [
        CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i in range(len(combo_labels))
    ]

    if chart_type == "bar":
        fig, ax = plt.subplots(figsize=figsize or (8.5, 5.0))
        _draw_bar_chart(
            ax,
            support_labels,
            support_counts,
            support_pcts,
            title=f"İşletim Sistemi Desteği (n = {n_total:,} Oyun)",
            xlabel="İşletim Sistemi",
            ylabel="Destekleyen Oyun Sayısı",
            horizontal=False,
            colors=support_colors,
        )
    elif chart_type == "pie":
        fig, ax = plt.subplots(figsize=figsize or (8.8, 5.4))
        _draw_pie_chart(
            ax,
            combo_labels,
            combo_counts,
            title="Platform Desteği Kombinasyonları",
            donut=True,
            colors=combo_colors,
        )
    elif chart_type == "both":
        fig, (ax_bar, ax_pie) = plt.subplots(
            1,
            2,
            figsize=figsize or (14.8, 5.3),
            gridspec_kw={"width_ratios": [1.05, 1.1]},
        )
        _draw_bar_chart(
            ax_bar,
            support_labels,
            support_counts,
            support_pcts,
            title=f"İşletim Sistemi Desteği (n = {n_total:,})",
            xlabel="İşletim Sistemi",
            ylabel="Destekleyen Oyun Sayısı",
            horizontal=False,
            colors=support_colors,
        )
        _draw_pie_chart(
            ax_pie,
            combo_labels,
            combo_counts,
            title="Ayrık Platform Kombinasyonları Dağılımı",
            donut=True,
            colors=combo_colors,
        )
    else:
        raise ValueError(f"Geçersiz chart_type={chart_type!r}. 'bar', 'pie' veya 'both' olmalıdır.")

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def create_all_descriptive_figures(
    df: pd.DataFrame | None = None,
    *,
    save_dir: str | Path | None = None,
    top_n_genres: int = 10,
) -> dict[str, Figure]:
    """Tüm betimsel nicel ve kategorik grafikleri tek seferde üretir ve isteğe bağlı kaydeder.

    Args:
        df: Temizlenmiş veri seti. ``None`` ise ``load_cleaned_data()`` ile otomatik yüklenir.
        save_dir: Belirtilirse üretilen tüm figürleri PNG olarak bu dizine kaydeder.
        top_n_genres: Tür grafiğinde gösterilecek en sık tür sayısı.

    Returns:
        Anahtarları grafik adları, değerleri ``Figure`` nesneleri olan sözlük.
    """
    dataset = df if df is not None else load_cleaned_data()
    out_dir = Path(save_dir) if save_dir is not None else None

    figures: dict[str, Figure] = {}
    numeric_figs = plot_all_numeric_distributions(dataset, save_dir=out_dir)
    for col, fig in numeric_figs.items():
        figures[f"numeric_{col}"] = fig

    figures["numeric_grid"] = plot_numeric_distributions_grid(
        dataset,
        save_path=(out_dir / "numeric_distributions_grid.png") if out_dir else None,
    )
    figures["categorical_is_free"] = plot_is_free_distribution(
        dataset,
        chart_type="both",
        save_path=(out_dir / "categorical_is_free.png") if out_dir else None,
    )
    figures["categorical_top_genres"] = plot_top_genres(
        dataset,
        top_n=top_n_genres,
        chart_type="both",
        save_path=(out_dir / "categorical_top_genres.png") if out_dir else None,
    )
    figures["categorical_platforms"] = plot_platform_distribution(
        dataset,
        chart_type="both",
        save_path=(out_dir / "categorical_platforms.png") if out_dir else None,
    )
    figures["categorical_has_dlc"] = plot_has_dlc_distribution(
        dataset,
        chart_type="both",
        save_path=(out_dir / "categorical_has_dlc.png") if out_dir else None,
    )
    figures["transform_log_playtime"] = plot_log_playtime_transformation(
        dataset,
        save_path=(out_dir / "transform_log_playtime.png") if out_dir else None,
    )
    return figures


def plot_has_dlc_distribution(
    df: pd.DataFrame,
    *,
    chart_type: ChartKind = "both",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """``has_dlc`` (DLC içeren vs. DLC içermeyen oyunlar) için çubuk ve/veya pasta grafiği çizer."""
    if "has_dlc" in df.columns:
        flag = df["has_dlc"].astype(bool)
    elif "dlc_count" in df.columns:
        flag = pd.to_numeric(df["dlc_count"], errors="coerce").fillna(0) > 0
    else:
        raise KeyError("'has_dlc' veya 'dlc_count' sütunu veri setinde bulunamadı.")

    mapped = flag.map({True: "DLC İçeren (has_dlc = 1)", False: "DLC İçermeyen (has_dlc = 0)"})
    counts = mapped.value_counts().reindex(
        ["DLC İçeren (has_dlc = 1)", "DLC İçermeyen (has_dlc = 0)"], fill_value=0
    )
    return plot_categorical_bar_or_pie(
        counts,
        chart_type=chart_type,
        title="DLC İçeriğine Sahip Oyunların Dağılımı (has_dlc)",
        xlabel="DLC Durumu",
        ylabel="Oyun Sayısı",
        horizontal=False,
        figsize=figsize,
        save_path=save_path,
    )


def plot_log_playtime_transformation(
    df: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (13.5, 4.8),
    save_path: str | Path | None = None,
) -> Figure:
    """``avg_playtime_forever`` değişkeninin logaritma dönüşümü öncesi ve sonrası dağılımını karşılaştırır."""
    apply_plot_theme()
    if "avg_playtime_forever" not in df.columns:
        raise KeyError("'avg_playtime_forever' sütunu veri setinde bulunamadı.")

    raw_pt = pd.to_numeric(df["avg_playtime_forever"], errors="coerce").dropna()
    pos_pt = raw_pt[raw_pt > 0]
    log_pt = np.log(pos_pt)

    fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=figsize)

    sns.histplot(pos_pt, bins=35, color=COLOR_PRIMARY, alpha=0.55, edgecolor="white", ax=ax_raw)
    ax_raw.axvline(pos_pt.mean(), color=COLOR_MEAN, linestyle="--", lw=2.0, label=f"Ortalama: {pos_pt.mean():,.1f}")
    ax_raw.axvline(pos_pt.median(), color=COLOR_MEDIAN, linestyle="-.", lw=2.0, label=f"Medyan: {pos_pt.median():,.1f}")
    ax_raw.set_ylim(top=ax_raw.get_ylim()[1] * 1.24)
    ax_raw.set_title(f"Ham Oynanma Süresi (Çarpıklık = {pos_pt.skew():.2f})")
    ax_raw.set_xlabel("avg_playtime_forever (dk)")
    ax_raw.set_ylabel("Oyun Sayısı")
    ax_raw.legend(loc="upper right", frameon=True, facecolor="white")

    sns.histplot(log_pt, bins=30, kde=True, color=COLOR_MEDIAN, alpha=0.5, edgecolor="white", ax=ax_log)
    ax_log.axvline(log_pt.mean(), color=COLOR_MEAN, linestyle="--", lw=2.0, label=f"Ortalama: {log_pt.mean():.2f}")
    ax_log.axvline(log_pt.median(), color=COLOR_PRIMARY, linestyle="-.", lw=2.0, label=f"Medyan: {log_pt.median():.2f}")
    ax_log.set_ylim(top=ax_log.get_ylim()[1] * 1.24)
    ax_log.set_title(f"Log Dönüşümlü Oynanma Süresi (Çarpıklık = {log_pt.skew():.2f})")
    ax_log.set_xlabel("ln(avg_playtime_forever)")
    ax_log.set_ylabel("Oyun Sayısı")
    ax_log.legend(loc="upper right", frameon=True, facecolor="white")

    fig.suptitle(
        f"Veri Dönüşümü Etkisi: avg_playtime_forever > 0 (n = {len(pos_pt):,})",
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


# ===========================================================================
# Hipotez Testleri İçin Teorik Dağılım Grafikleri
# ===========================================================================
# Bu bölüm her hipotez testi için ilgili teorik eğriyi (t_sd veya standart normal Z) çizer:
#   - Seçili α için taralı ret bölgesi ve kritik değer çizgileri,
#   - Hesaplanan test istatistiği (t_hesap / z_hesap) için dikey çizgi,
#   - p-değerine karşılık gelen alan (ret bölgesinden ayırt edilsin diye ayrı renk + tarama).
# Kritik değer ve p-değeri hesapları ``src/manual_tests.py`` ile aynı fonksiyonlardan gelir;
# böylece grafik, tablo ve arayüz her zaman aynı sayıları gösterir.

from typing import Any  # noqa: E402

from matplotlib.patches import Patch  # noqa: E402
from scipy import stats as _stats  # noqa: E402

from src.manual_tests import (  # noqa: E402
    DECISION_FAIL_TO_REJECT_TR,
    DECISION_REJECT_TR,
    TAIL_LABELS_TR,
    compute_critical_values,
    compute_p_value,
    normalize_tail,
)

COLOR_CURVE: str = "#1E293B"
COLOR_REJECTION: str = "#DC2626"
COLOR_P_AREA: str = "#2563EB"
COLOR_STATISTIC: str = "#0F172A"
COLOR_CRITICAL: str = "#B91C1C"

DistKind = Literal["t", "z"]


def _theoretical_distribution(dist_type: str, df: float | None) -> Any:
    kind = str(dist_type).strip().lower()
    if kind == "t":
        if df is None:
            raise ValueError("t dağılımı için serbestlik derecesi (df) gereklidir.")
        return _stats.t(df)
    if kind in {"z", "norm", "normal"}:
        return _stats.norm(0.0, 1.0)
    raise ValueError(f"Geçersiz dist_type={dist_type!r}. 't' veya 'z' olmalıdır.")


def _tail_masks(x: np.ndarray, tail: str, bounds: tuple[float, ...]) -> np.ndarray:
    """Verilen sınır(lar)a göre kuyruk bölgesindeki x noktaları için mantıksal maske üretir.

    Çift yönlü testte ``bounds = (alt, üst)``, tek yönlü testte ``bounds = (sınır,)``.
    """
    if tail == "two-sided":
        return (x <= bounds[0]) | (x >= bounds[-1])
    if tail == "greater":
        return x >= bounds[0]
    return x <= bounds[0]


def plot_hypothesis_distribution(
    dist_type: DistKind,
    df: float | None,
    stat: float,
    tail: str,
    alpha: float = 0.05,
    p_value: float | None = None,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    show_p_area: bool = True,
    show_info_box: bool = True,
    save_path: str | Path | None = None,
) -> Figure:
    """Hipotez testinin teorik dağılım grafiğini çizer.

    Args:
        dist_type: ``"t"`` (Student t, ``df`` gerekli) veya ``"z"`` (standart normal).
        df: Serbestlik derecesi (z için ``None``).
        stat: Hesaplanan test istatistiği (t_hesap / z_hesap).
        tail: ``"two-sided"``, ``"greater"`` veya ``"less"`` (Türkçe kısaltmalar da geçerli).
        alpha: Ret bölgesinin çizileceği anlamlılık düzeyi.
        p_value: ``None`` ise ``stat`` üzerinden hesaplanır.
        ax: Var olan bir eksene çizmek için (ör. alt grafik); ``None`` ise yeni figür açılır.
        title: Grafik başlığı; ``None`` ise otomatik üretilir.
        show_p_area: p-değerine karşılık gelen alanı göster.
        show_info_box: Sağ üstte istatistik / p / karar özet kutusunu göster.
        save_path: Belirtilirse 300 DPI PNG olarak kaydeder.

    Returns:
        Çizimin yapıldığı ``Figure``.

    Not:
        Test istatistiği eksen sınırlarının çok dışındaysa (ör. t = -14) eğri okunaksız
        hâle gelmesin diye eksen ±4.5 civarında tutulur; istatistik eksenin kenarında ok
        ile işaretlenir ve gerçek değeri etiket üzerinde yazılır.
    """
    apply_plot_theme()
    tail_norm = normalize_tail(tail)
    kind = "t" if str(dist_type).strip().lower() == "t" else "z"
    dist = _theoretical_distribution(kind, df)
    critical_values = compute_critical_values(alpha, tail_norm, kind, df)
    if p_value is None:
        p_value = compute_p_value(stat, tail_norm, kind, df)

    reject = (
        abs(stat) >= critical_values[-1]
        if tail_norm == "two-sided"
        else (stat >= critical_values[0] if tail_norm == "greater" else stat <= critical_values[0])
    )

    # Eksen aralığı: kritik değerleri ve (makulse) istatistiği kapsasın
    base_limit = max(4.0, max(abs(c) for c in critical_values) + 1.0)
    stat_visible = abs(stat) <= base_limit + 2.0
    x_limit = max(base_limit, abs(stat) + 0.6) if stat_visible else base_limit + 0.5
    x = np.linspace(-x_limit, x_limit, 2000)
    y = dist.pdf(x)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5.2))
    else:
        fig = ax.figure

    ax.plot(x, y, color=COLOR_CURVE, linewidth=2.0, zorder=3)
    ax.fill_between(x, 0, y, color="#E2E8F0", alpha=0.35, zorder=1, linewidth=0)

    # Ret bölgesi
    rejection_mask = _tail_masks(x, tail_norm, critical_values)
    ax.fill_between(
        x, 0, y, where=rejection_mask, color=COLOR_REJECTION, alpha=0.35,
        zorder=2, linewidth=0, interpolate=True,
    )

    # p-değeri alanı (istatistiğin ötesindeki kuyruk/kuyruklar)
    if show_p_area:
        if tail_norm == "two-sided":
            p_bounds: tuple[float, ...] = (-abs(stat), abs(stat))
        else:
            p_bounds = (stat,)
        p_mask = _tail_masks(x, tail_norm, p_bounds)
        if p_mask.any():
            ax.fill_between(
                x, 0, y, where=p_mask, facecolor="none", edgecolor=COLOR_P_AREA,
                hatch="////", linewidth=0.0, zorder=2.5, interpolate=True,
            )

    # Kritik değer çizgileri ve etiketleri
    y_max = float(y.max())
    for c in critical_values:
        ax.axvline(c, color=COLOR_CRITICAL, linestyle="--", linewidth=1.5, zorder=4)
        ax.annotate(
            f"{kind}_kritik = {c:.3f}",
            xy=(c, y_max * 0.55),
            xytext=(6 if c >= 0 else -6, 0),
            textcoords="offset points",
            ha="left" if c >= 0 else "right",
            va="center",
            fontsize=9,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=6,
        )

    # Test istatistiği
    stat_label = f"{kind}_hesap = {stat:.3f}"
    if stat_visible:
        ax.axvline(stat, color=COLOR_STATISTIC, linewidth=2.4, zorder=5)
        # Etiket eğrinin merkezine doğru (iç tarafa) yazılır; kritik değer etiketleri dış tarafta kalır.
        ax.annotate(
            stat_label,
            xy=(stat, y_max * 0.80),
            xytext=(-6 if stat >= 0 else 6, 0),
            textcoords="offset points",
            ha="right" if stat >= 0 else "left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=6,
        )
    else:
        edge = x_limit if stat > 0 else -x_limit
        inner = edge - np.sign(stat) * 1.3
        ax.annotate(
            f"{stat_label}\n(eksen dışında)",
            xy=(edge, y_max * 0.04),
            xytext=(inner, y_max * 0.30),
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
            arrowprops={"arrowstyle": "-|>", "color": COLOR_STATISTIC, "linewidth": 2.0},
            zorder=6,
        )

    # Eksenler, başlık ve gösterge
    dist_label = f"t dağılımı (sd = {df:.2f})" if kind == "t" else "Standart normal dağılım (Z)"
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(0, y_max * 1.12)
    ax.set_xlabel(f"{kind} değeri")
    ax.set_ylabel("Olasılık yoğunluğu")
    ax.set_title(
        title or f"{dist_label} - {TAIL_LABELS_TR[tail_norm]}, α = {alpha:.2f}",
        loc="left",
        pad=22 if show_info_box else 6,
    )

    legend_handles = [
        Patch(facecolor=COLOR_REJECTION, alpha=0.35, label=f"Ret bölgesi (α = {alpha:.2f})"),
        plt.Line2D([0], [0], color=COLOR_CRITICAL, linestyle="--", linewidth=1.5, label="Kritik değer"),
        plt.Line2D([0], [0], color=COLOR_STATISTIC, linewidth=2.4, label="Test istatistiği"),
    ]
    if show_p_area:
        legend_handles.append(
            Patch(facecolor="none", edgecolor=COLOR_P_AREA, hatch="////", label="p-değeri alanı")
        )
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.95)

    if show_info_box:
        decision = DECISION_REJECT_TR if reject else DECISION_FAIL_TO_REJECT_TR
        p_text = f"{p_value:.4f}" if p_value >= 1e-4 else f"{p_value:.2e}"
        # Özet, eğri / çizgilerle çakışmasın diye başlığın hemen altında tek satır olarak yazılır.
        ax.text(
            0.0,
            1.015,
            f"{kind}_hesap = {stat:.4f}   p = {p_text}   α = {alpha:.2f}   Karar: {decision}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.5,
            fontweight="bold" if reject else "normal",
            color="#0F172A",
        )

    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_test_result_distribution(
    result: dict[str, Any],
    alpha: float = 0.05,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """``manual_tests`` sonuç sözlüğünden doğrudan teorik dağılım grafiği çizer."""
    return plot_hypothesis_distribution(
        result["distribution"],
        result["df"],
        result["statistic"],
        result["tail"],
        alpha=alpha,
        p_value=result["p_value"],
        ax=ax,
        title=title or f"{result['test_label']} - α = {alpha:.2f}",
        save_path=save_path,
    )


def plot_alpha_comparison(
    result: dict[str, Any],
    alphas: Sequence[float] = (0.01, 0.05, 0.10),
    *,
    save_path: str | Path | None = None,
) -> Figure:
    """Aynı test için α = 0.01 / 0.05 / 0.10 ret bölgelerini alt alta karşılaştırır.

    α büyüdükçe ret bölgesinin genişlediğini ve kararın değişip değişmediğini tek figürde gösterir.
    """
    apply_plot_theme()
    fig, axes = plt.subplots(len(alphas), 1, figsize=(10, 3.6 * len(alphas)), sharex=True)
    axes_list = np.atleast_1d(axes)
    for ax, alpha in zip(axes_list, alphas):
        plot_hypothesis_distribution(
            result["distribution"],
            result["df"],
            result["statistic"],
            result["tail"],
            alpha=alpha,
            p_value=result["p_value"],
            ax=ax,
            title=f"α = {alpha:.2f}",
        )
    for ax in axes_list[:-1]:
        ax.set_xlabel("")
    fig.suptitle(f"{result['test_label']} - {TAIL_LABELS_TR[result['tail']]}")
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def create_all_hypothesis_figures(
    results: dict[str, dict[str, Any]],
    *,
    alpha: float = 0.05,
    save_dir: str | Path | None = None,
    include_alpha_comparison: bool = True,
) -> dict[str, Figure]:
    """Tüm hipotez testleri için teorik dağılım (ve isteğe bağlı α karşılaştırma) grafiklerini üretir.

    Args:
        results: Anahtarı test adı olan sözlük. Değerler ``manual_tests`` sonuç sözlükleri
            veya ``library_validation.run_all_validations`` çıktısı (``"manual"`` anahtarlı) olabilir.
        alpha: Tekli grafiklerde kullanılacak anlamlılık düzeyi.
        save_dir: Belirtilirse PNG dosyaları bu dizine kaydedilir.
        include_alpha_comparison: ``True`` ise her test için 3 α'lı karşılaştırma figürü de üretir.
    """
    out_dir = Path(save_dir) if save_dir is not None else None
    figures: dict[str, Figure] = {}
    for idx, (key, value) in enumerate(results.items(), start=1):
        result = value["manual"] if "manual" in value else value
        alpha_tag = f"{int(round(alpha * 100)):02d}"
        figures[f"hypothesis_{key}"] = plot_test_result_distribution(
            result,
            alpha=alpha,
            save_path=(out_dir / f"hypothesis_{idx}_{key}_alpha{alpha_tag}.png") if out_dir else None,
        )
        if include_alpha_comparison:
            figures[f"hypothesis_{key}_alpha_comparison"] = plot_alpha_comparison(
                result,
                save_path=(out_dir / f"hypothesis_{idx}_{key}_alpha_comparison.png") if out_dir else None,
            )
    return figures
