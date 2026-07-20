"""Dataset overview visuals: column schema + DuringTime distribution.

Usage:
  python plot_dataset_overview.py
  python plot_dataset_overview.py --max-minutes 10000
"""
import argparse
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT_DIR = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Codes"
OUT_VIS = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Visuals\Analysis"
OUT_PRESENTATION = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Presentation Visuals"

COLUMNS_INFO = [
    ("1. REGION", "10 regions"),
    ("2. REQUEST TYPE", "18 request types"),
    ("3. BRANCH", "Saglik / Elementer"),
    ("4. PERIOD", "1, 2, 3, ..., 6"),
    ("5. DEPARTMENT", "S.K. Cozum Merkezi, Kurumsal Teknik"),
    ("6. RELATIONSHIP TYPE", "Acente / Broker"),
    ("7. CRMRECORDINGSOURCE", "CRM / AXATEK"),
    ("8. ACTIVITY COUNT", "Number of activities per ticket"),
    ("9. DURING TIME", "Business-hours closure time (minutes)"),
    ("10. IS_AXATEK", "0 = CRM, 1 = AXATEK"),
]


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_during_time():
    print("Loading dataset...")
    df = pd.read_excel(PATH, engine="openpyxl")
    dur_col = pick_col(df, ("DuringTime", "During Time", "during_time"))
    if dur_col is None:
        raise ValueError("DuringTime column not found.")
    s = pd.to_numeric(df[dur_col], errors="coerce").dropna()
    return s, len(df)


def plot_columns(fig_path_prefix=None):
    fig, ax = plt.subplots(figsize=(10, 6.5), facecolor="white")
    ax.axis("off")

    ax.text(
        0.0,
        1.0,
        "COLUMNS",
        transform=ax.transAxes,
        fontsize=22,
        fontweight="bold",
        va="top",
        color="#1f3a5f",
    )
    ax.text(
        0.0,
        0.92,
        "Analysis dataset variables (n ~ 330,300 closed tickets)",
        transform=ax.transAxes,
        fontsize=11,
        va="top",
        color="#555555",
    )

    y = 0.84
    row_h = 0.075
    for i, (name, desc) in enumerate(COLUMNS_INFO):
        bg = "#f4f7fa" if i % 2 == 0 else "white"
        ax.add_patch(
            plt.Rectangle(
                (0.0, y - row_h + 0.01),
                1.0,
                row_h - 0.012,
                transform=ax.transAxes,
                facecolor=bg,
                edgecolor="#e2e8ef",
                linewidth=0.8,
                clip_on=False,
            )
        )
        ax.text(0.02, y - row_h / 2, name, transform=ax.transAxes, fontsize=12, fontweight="bold", va="center", color="#1f3a5f")
        ax.text(0.42, y - row_h / 2, desc, transform=ax.transAxes, fontsize=11, va="center", color="#333333")
        y -= row_h

    ax.text(
        0.0,
        0.03,
        "Source: TYS_dataset_outlier.xlsx  |  Nov 2025 - Apr 2026",
        transform=ax.transAxes,
        fontsize=9,
        color="#777777",
    )

    save(fig, "dataset_columns")
    plt.close(fig)


def plot_during_time_hist(series, n_rows, max_minutes=10000, bins=80):
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="white")
    clipped = series[series <= max_minutes]
    pct_clipped = 100 * (1 - len(clipped) / len(series))

    ax.hist(
        clipped,
        bins=bins,
        color="#1f3a5f",
        edgecolor="white",
        linewidth=0.3,
        alpha=0.95,
    )
    ax.set_title("During Time Dist.", loc="left", fontsize=16, fontweight="bold", color="#1f3a5f", pad=12)
    ax.set_xlabel("During Time (minutes)")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, max_minutes)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.grid(axis="x", alpha=0.15, linestyle="--")

    median = series.median()
    mean = series.mean()
    ax.axvline(median, color="#2a9d8f", linestyle="--", linewidth=1.5, label=f"Median = {median:.0f} min")
    ax.axvline(mean, color="#e76f51", linestyle="--", linewidth=1.5, label=f"Mean = {mean:.0f} min")
    ax.legend(loc="upper right", frameon=True, fontsize=9)

    stats = (
        f"n = {len(series):,}  |  "
        f"median = {median:.1f}  |  mean = {mean:.1f}  |  "
        f"max = {series.max():.0f}"
    )
    if pct_clipped > 0:
        stats += f"  |  values > {max_minutes:,} min excluded from plot: {pct_clipped:.2f}%"

    ax.text(
        0.0,
        -0.16,
        stats,
        transform=ax.transAxes,
        fontsize=9,
        color="#555555",
    )
    ax.text(
        0.0,
        -0.24,
        "Extreme right-skewness: distribution exhibits a heavy right tail",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color="#1f3a5f",
    )
    ax.text(
        0.0,
        -0.31,
        "-> Non-parametric tests used for H4 (Mann-Whitney U)",
        transform=ax.transAxes,
        fontsize=10,
        color="#2a9d8f",
    )

    fig.subplots_adjust(bottom=0.28)
    save(fig, "during_time_distribution")
    plt.close(fig)


def plot_combined(series, n_rows, max_minutes=10000):
    fig = plt.figure(figsize=(12, 7.5), facecolor="white")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1.1], hspace=0.45, top=0.92, bottom=0.08, left=0.08, right=0.96)

    # --- top: columns ---
    ax_cols = fig.add_subplot(gs[0, 0])
    ax_cols.axis("off")
    ax_cols.text(0, 1.02, "Dataset Overview", transform=ax_cols.transAxes, fontsize=16, fontweight="bold", color="#1f3a5f", va="bottom")

    ncol = 2
    for i, (name, desc) in enumerate(COLUMNS_INFO):
        col = i % ncol
        row = i // ncol
        x0 = 0.02 + col * 0.5
        y0 = 0.88 - row * 0.17
        ax_cols.text(x0, y0, name, fontsize=10.5, fontweight="bold", color="#1f3a5f", transform=ax_cols.transAxes, va="top")
        ax_cols.text(x0, y0 - 0.05, desc, fontsize=9.5, color="#444444", transform=ax_cols.transAxes, va="top")

    # --- bottom: histogram ---
    ax_hist = fig.add_subplot(gs[1, 0])
    clipped = series[series <= max_minutes]
    ax_hist.hist(clipped, bins=80, color="#1f3a5f", edgecolor="white", linewidth=0.3)
    ax_hist.set_title("During Time distribution (right-skewed)", loc="left", fontweight="bold")
    ax_hist.set_xlabel("During Time (minutes)")
    ax_hist.set_ylabel("Frequency")
    ax_hist.set_xlim(0, max_minutes)
    ax_hist.grid(axis="y", alpha=0.3, linestyle="--")
    ax_hist.axvline(series.median(), color="#2a9d8f", linestyle="--", linewidth=1.3)

    fig.suptitle("Data & Variables", fontsize=14, fontweight="bold", y=0.98)
    save(fig, "dataset_overview_combined")
    plt.close(fig)


def save(fig, stem):
    targets = [
        os.path.join(OUT_DIR, f"{stem}.png"),
        os.path.join(OUT_DIR, f"{stem}.pdf"),
        os.path.join(OUT_VIS, f"{stem}.png"),
        os.path.join(OUT_PRESENTATION, f"{stem}.png"),
        os.path.join(OUT_PRESENTATION, f"{stem}.pdf"),
    ]
    for path in targets:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ext = os.path.splitext(path)[1].lower()
        kw = {"dpi": 200, "facecolor": "white"} if ext == ".png" else {"facecolor": "white"}
        fig.savefig(path, bbox_inches="tight", **kw)
        print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-minutes", type=int, default=10000, help="Histogram x-axis cap")
    parser.add_argument("--combined-only", action="store_true", help="Only save combined slide")
    args = parser.parse_args()
    setup_style()

    series, n_rows = load_during_time()

    if not args.combined_only:
        plot_columns()
        plot_during_time_hist(series, n_rows, max_minutes=args.max_minutes)
    plot_combined(series, n_rows, max_minutes=args.max_minutes)

    print(f"Rows loaded: {n_rows:,} | Valid DuringTime: {len(series):,}")


if __name__ == "__main__":
    main()
