"""Rapor için tüm grafik ve tabloları tek komutla üreten betik.

Arayüzden ekran görüntüsü almak yerine ``src/`` modüllerini doğrudan çağırır ve:
- Betimsel grafikleri (histogram + boxplot, kategorik grafikler) ve 5 hipotez testinin
  teorik dağılım grafiklerini 300 DPI PNG olarak ``outputs/figures/`` altına,
- Betimsel özet, aykırı değer, kovaryans, manuel vs. kütüphane doğrulama, α karar matrisi,
  varsayım kontrolleri ve ön işleme özetini ``outputs/tables/`` altına (CSV + LaTeX) kaydeder.

Kullanım (proje kök dizininde):
    python scripts/export_assets.py
    python scripts/export_assets.py --alpha 0.10
    python scripts/export_assets.py --mu0 75 --p0 0.50 --skip-descriptive
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Ekran gerektirmeyen arka uç (sunucu / CI ortamında da çalışır)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.descriptive_stats import (  # noqa: E402
    compute_covariance_matrix,
    compute_descriptive_summary,
    detect_iqr_outliers,
    format_summary_for_report,
)
from src.library_validation import (  # noqa: E402
    build_decision_matrix,
    build_validation_table,
    run_all_validations,
)
from src.manual_tests import decisions_to_frame  # noqa: E402
from src.preprocessing import load_cleaned_data, preprocess_dataset  # noqa: E402
from src.visualizations import (  # noqa: E402
    create_all_descriptive_figures,
    create_all_hypothesis_figures,
)

DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"


# ---------------------------------------------------------------------------
# Kayıt Yardımcıları
# ---------------------------------------------------------------------------


def save_table(
    df: pd.DataFrame,
    name: str,
    tables_dir: Path,
    *,
    index: bool = False,
    latex: bool = True,
    float_format: str = "%.6g",
) -> list[Path]:
    """Tabloyu CSV (Excel'de Türkçe karakterler için UTF-8 BOM) ve isteğe bağlı LaTeX olarak kaydeder."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    csv_path = tables_dir / f"{name}.csv"
    df.to_csv(csv_path, index=index, encoding="utf-8-sig", float_format=float_format)
    written.append(csv_path)

    if latex:
        tex_path = tables_dir / f"{name}.tex"
        try:
            tex = df.to_latex(index=index, float_format=lambda v: f"{v:.4g}", escape=True)
        except ImportError:
            # pandas'ın LaTeX çıktısı jinja2 paketine ihtiyaç duyar; yoksa yalnızca CSV yazılır.
            print(f"  [uyarı] jinja2 kurulu değil, {tex_path.name} atlandı (pip install jinja2).")
        else:
            tex_path.write_text(tex, encoding="utf-8")
            written.append(tex_path)
    return written


def _close_all(figures: dict[str, Any]) -> None:
    for fig in figures.values():
        plt.close(fig)


# ---------------------------------------------------------------------------
# Tablo Üreticileri
# ---------------------------------------------------------------------------


def build_alpha_tables(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Her testin α = 0.01 / 0.05 / 0.10 kritik değer ve karar tablosunu alt alta birleştirir."""
    frames = []
    for result in results.values():
        frame = decisions_to_frame(result["manual"])
        frame.columns = ["α", "Kritik Değer", "Test İstatistiği", "p-Değeri", "Karar"]
        frame.insert(0, "Test", result["test_label"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_assumption_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Her testin varsayım kontrol notlarını (CLT, Levene, n·p koşulu) tek tabloda toplar."""
    rows = []
    for result in results.values():
        assumptions = result["assumptions"]
        if "equal_variance" in assumptions:  # bağımsız t-testi
            notes = [
                assumptions["equal_variance"]["note"],
                assumptions["group1"]["note"],
                assumptions["group2"]["note"],
            ]
        else:
            notes = [assumptions["note"]]
        for note in notes:
            rows.append({"Test": result["test_label"], "Varsayım Kontrolü": note})
    return pd.DataFrame(rows)


def build_test_overview(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Testlerin veri alt kümesi, örneklem büyüklüğü ve temel özet değerlerini listeler."""
    rows = []
    for result in results.values():
        manual = result["manual"]
        details = manual["details"]
        row: dict[str, Any] = {
            "Test": manual["test_label"],
            "Veri": result.get("description", ""),
            "Yön": manual["tail_label"],
        }
        if "n" in details:
            row["n"] = details["n"]
        else:
            row["n"] = f"{details['n1']} / {details['n2']}"
        for key, label in (
            ("mean", "Örneklem Ortalaması"),
            ("mu0", "μ0"),
            ("p_hat", "p̂"),
            ("p0", "p0"),
            ("mean1", "Ortalama (Grup 1)"),
            ("mean2", "Ortalama (Grup 2)"),
            ("mean_diff", "Ortalama Fark"),
            ("d0", "d0"),
            ("p1_hat", "p̂1"),
            ("p2_hat", "p̂2"),
            ("p_pooled", "p̂ (birleştirilmiş)"),
        ):
            if key in details:
                row[label] = details[key]
        row["Standart Hata"] = manual["std_error"]
        row["Serbestlik Derecesi"] = manual["df"]
        row["İstatistik"] = manual["statistic"]
        row["p-Değeri"] = manual["p_value"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ana Akış
# ---------------------------------------------------------------------------


def export_descriptive(df: pd.DataFrame, figures_dir: Path, tables_dir: Path, latex: bool) -> list[Path]:
    written: list[Path] = []
    print("Betimsel istatistik tabloları...")
    summary = compute_descriptive_summary(df, include_outliers=True)
    written += save_table(summary, "descriptive_summary", tables_dir, index=True, latex=False)
    written += save_table(
        format_summary_for_report(summary), "descriptive_summary_tr", tables_dir, index=True, latex=latex
    )
    written += save_table(detect_iqr_outliers(df), "iqr_outliers", tables_dir, index=True, latex=latex)
    written += save_table(
        compute_covariance_matrix(df), "covariance_matrix", tables_dir, index=True, latex=latex
    )

    print("Betimsel grafikler...")
    figures = create_all_descriptive_figures(df, save_dir=figures_dir)
    _close_all(figures)
    written += sorted(p for p in figures_dir.glob("*.png") if not p.name.startswith("hypothesis_"))
    return written


def export_hypothesis(
    df: pd.DataFrame,
    figures_dir: Path,
    tables_dir: Path,
    *,
    alpha: float,
    mu0: float,
    p0: float,
    d0: float,
    independent_metric: str,
    two_prop_group: str,
    latex: bool,
) -> list[Path]:
    written: list[Path] = []
    print("Hipotez testleri ve kütüphane doğrulaması...")
    results = run_all_validations(
        df,
        mu0_metacritic=mu0,
        p0_free=p0,
        d0_paired=d0,
        independent_metric=independent_metric,
        two_prop_group=two_prop_group,
    )

    mismatched = [r["test_label"] for r in results.values() if not r["all_match"]]
    if mismatched:
        print(f"  [UYARI] Manuel ve kütüphane sonuçları uyuşmuyor: {', '.join(mismatched)}")
    else:
        print("  5 testin tamamında manuel ve kütüphane sonuçları uyumlu.")

    written += save_table(build_test_overview(results), "hypothesis_overview", tables_dir, latex=latex)
    written += save_table(build_validation_table(results), "validation_manual_vs_library", tables_dir, latex=latex)
    written += save_table(build_decision_matrix(results), "decision_matrix", tables_dir, latex=latex)
    written += save_table(build_alpha_tables(results), "alpha_comparison", tables_dir, latex=latex)
    written += save_table(build_assumption_table(results), "assumption_checks", tables_dir, latex=latex)

    print("Teorik dağılım grafikleri...")
    figures = create_all_hypothesis_figures(results, alpha=alpha, save_dir=figures_dir)
    _close_all(figures)
    written += sorted(figures_dir.glob("hypothesis_*.png"))
    return written


def export_preprocessing_summary(tables_dir: Path) -> list[Path]:
    """Ön işleme özetini (girilen / elenen satırlar) JSON olarak kaydeder; temiz CSV'yi yeniden yazmaz."""
    print("Ön işleme özeti...")
    _, summary = preprocess_dataset(save=False)
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / "preprocessing_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return [path]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rapor grafik ve tablolarını outputs/ altına üretir.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Tekli dağılım grafiklerinde α (varsayılan 0.05)")
    parser.add_argument("--mu0", type=float, default=75.0, help="Test 1: Metacritic puanı için μ0 (varsayılan 75)")
    parser.add_argument("--p0", type=float, default=0.50, help="Test 2: ücretsiz oyun oranı için p0 (varsayılan 0.50)")
    parser.add_argument(
        "--d0",
        type=float,
        default=0.0,
        help="Test 4: bağımlı t-testi (kullanıcı − Metacritic) için hipotez farkı d0 (varsayılan 0)",
    )
    parser.add_argument(
        "--independent-metric",
        choices=("log_playtime", "user_review_score"),
        default="log_playtime",
        help="Test 3: bağımsız Welch t-testi metriği (varsayılan log_playtime)",
    )
    parser.add_argument(
        "--two-prop-group",
        choices=("has_dlc", "is_free"),
        default="has_dlc",
        help="Test 5: iki oran z-testi gruplama değişkeni (varsayılan has_dlc)",
    )
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--skip-descriptive", action="store_true", help="Betimsel tablo/grafikleri atla")
    parser.add_argument("--skip-hypothesis", action="store_true", help="Hipotez testi tablo/grafiklerini atla")
    parser.add_argument("--no-latex", action="store_true", help="Yalnızca CSV üret, .tex dosyası yazma")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    latex = not args.no_latex
    figures_dir: Path = args.figures_dir
    tables_dir: Path = args.tables_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = load_cleaned_data()
    written: list[Path] = []
    written += export_preprocessing_summary(tables_dir)
    if not args.skip_descriptive:
        written += export_descriptive(df, figures_dir, tables_dir, latex)
    if not args.skip_hypothesis:
        written += export_hypothesis(
            df,
            figures_dir,
            tables_dir,
            alpha=args.alpha,
            mu0=args.mu0,
            p0=args.p0,
            d0=args.d0,
            independent_metric=args.independent_metric,
            two_prop_group=args.two_prop_group,
            latex=latex,
        )

    print(f"\n{len(written)} dosya yazıldı:")
    for path in written:
        try:
            shown = path.relative_to(PROJECT_ROOT)
        except ValueError:
            shown = path
        print(f"  {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
