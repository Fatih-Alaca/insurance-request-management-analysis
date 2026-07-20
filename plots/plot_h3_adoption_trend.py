"""H3 visualization: adoption trends over time (region x period, department x period).

Usage:
  python plot_h3_adoption_trend.py          # compute from data (~30-60 sec)
  python plot_h3_adoption_trend.py --fast   # use cached descriptive rates (~3 sec)
"""
import argparse
import os
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
RESULTS_PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Outputs\tys_step4_h3_results.txt"
OUT_DIR = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Codes"
OUT_VIS = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Visuals\Analysis"
OUT_PNG = os.path.join(OUT_DIR, "H3_adoption_trend.png")
OUT_PDF = os.path.join(OUT_DIR, "H3_adoption_trend.pdf")

# Cached descriptive rates from tys_step4_h3_results.txt (fast mode)
REGION_RATES = {
    "ADZ": [47.2, 63.5, 66.5, 67.9, 69.2, 77.5],
    "BKR": [17.7, 20.0, 33.7, 70.5, 73.6, 76.7],
    "EGE": [33.0, 51.9, 51.3, 54.5, 51.5, 52.0],
    "GAB": [16.1, 18.1, 20.0, 20.0, 20.6, 30.4],
    "GMD": [3.3, 6.7, 9.4, 9.6, 9.0, 10.8],
    "KDK": [17.8, 30.0, 42.5, 66.3, 75.5, 80.5],
    "KDZ": [59.6, 82.2, 87.7, 89.2, 88.1, 87.7],
    "MRM": [26.0, 40.6, 41.7, 39.8, 41.1, 46.7],
    "OAB": [26.3, 35.7, 40.3, 43.5, 46.4, 49.1],
    "İST": [21.5, 37.0, 43.2, 42.0, 43.1, 42.5],
}
DEPT_RATES = {
    "Kurumsal Teknik": [14.3, 24.1, 29.1, 39.5, 43.5, 43.6],
    "Satış Kan. Çöz. Merkezi": [32.8, 45.9, 51.6, 59.9, 61.1, 65.3],
}
HIGHLIGHT_REGIONS = ["KDZ", "BKR", "KDK", "GMD", "ADZ"]
PERIODS = list(range(1, 7))
PERIOD_LABELS = [f"P{p}" for p in PERIODS]

H3A_LR = {"chi2": 8827.89, "df": 9, "p": "< .001", "decision": "H3a0 rejected"}
H3B_LR = {"chi2": 7.46, "df": 1, "p": ".006", "or": 0.985, "decision": "H3b0 rejected"}


def get_is_axatek(df):
    for name in ("is_axatek", "Is_Axatek", "IsAxatek", "Is_Axatek"):
        if name in df.columns:
            col = df[name]
            if pd.api.types.is_numeric_dtype(col):
                return col.fillna(0).astype(int)
            s = col.astype(str).str.upper()
            return s.isin(["1", "TRUE", "AXATEK"]).astype(int)
    s = df["CrmRecordCreatingSource"].astype(str).str.upper()
    return s.str.contains("AXATEK", na=False).astype(int)


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_from_data():
    print("Loading data and computing adoption rates by period...")
    df = pd.read_excel(PATH, engine="openpyxl")
    y = get_is_axatek(df)
    region_col = pick_col(df, ("Region", "region"))
    dept_col = pick_col(df, ("Department Name", "Department", "department"))
    period_col = pick_col(df, ("Period", "period", "PERIOD"))

    model_df = pd.DataFrame(
        {
            "region": df[region_col],
            "department": df[dept_col],
            "period": pd.to_numeric(df[period_col], errors="coerce"),
            "is_axatek": y,
        }
    ).dropna()
    model_df["period"] = model_df["period"].astype(int)

    region_rates = {}
    for region, grp in model_df.groupby("region"):
        rates = []
        for p in PERIODS:
            sub = grp[grp["period"] == p]
            rates.append(round(sub["is_axatek"].mean() * 100, 1) if len(sub) else np.nan)
        region_rates[str(region)] = rates

    dept_rates = {}
    for dept, grp in model_df.groupby("department"):
        rates = []
        for p in PERIODS:
            sub = grp[grp["period"] == p]
            rates.append(round(sub["is_axatek"].mean() * 100, 1) if len(sub) else np.nan)
        short = "Satış Kan. Çöz. Merkezi" if "Satış" in str(dept) else str(dept)
        dept_rates[short] = rates

    return region_rates, dept_rates


def parse_rates_from_results():
    if not os.path.isfile(RESULTS_PATH):
        return REGION_RATES, DEPT_RATES
    text = open(RESULTS_PATH, encoding="utf-8").read()
    region_rates = {}
    dept_rates = {}
    section = None
    for line in text.splitlines():
        if "by region" in line:
            section = "region"
            continue
        if "by department" in line:
            section = "dept"
            continue
        m = re.match(r"\s{2}([^:]+):\s*(.+)", line)
        if not m:
            continue
        name = m.group(1).strip()
        pairs = re.findall(r"P(\d+)=([\d.]+)%", m.group(2))
        if not pairs:
            continue
        rates = [0.0] * 6
        for p, val in pairs:
            rates[int(p) - 1] = float(val)
        if section == "region":
            region_rates[name] = rates
        elif section == "dept":
            short = "Satış Kan. Çöz. Merkezi" if "Satış" in name else name
            dept_rates[short] = rates
    return region_rates or REGION_RATES, dept_rates or DEPT_RATES


def plot_region_trends(ax, region_rates):
    palette = {
        "KDZ": "#2a9d8f",
        "BKR": "#e76f51",
        "KDK": "#f4a261",
        "GMD": "#1f3a5f",
        "ADZ": "#6c757d",
    }
    others = [r for r in region_rates if r not in HIGHLIGHT_REGIONS]

    for region in sorted(others):
        if region not in region_rates:
            continue
        ax.plot(
            PERIODS,
            region_rates[region],
            color="#cccccc",
            linewidth=1.2,
            alpha=0.7,
            zorder=1,
        )

    for region in HIGHLIGHT_REGIONS:
        if region not in region_rates:
            continue
        ax.plot(
            PERIODS,
            region_rates[region],
            color=palette.get(region, "#333333"),
            linewidth=2.6,
            marker="o",
            markersize=5,
            label=region,
            zorder=3,
        )

    ax.set_xticks(PERIODS)
    ax.set_xticklabels(PERIOD_LABELS)
    ax.set_xlabel("Period (Nov 2025 – Apr 2026)")
    ax.set_ylabel("AXATEK share (%)")
    ax.set_ylim(0, 100)
    ax.set_title("H3a — Regional adoption paths (highlighted regions)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=9, title="Regions")


def plot_dept_trends(ax, dept_rates):
    colors = ["#1f3a5f", "#2a9d8f"]
    for i, (dept, rates) in enumerate(dept_rates.items()):
        ax.plot(
            PERIODS,
            rates,
            color=colors[i % 2],
            linewidth=2.5,
            marker="o",
            markersize=5,
            label=dept,
        )
    ax.set_xticks(PERIODS)
    ax.set_xticklabels(PERIOD_LABELS)
    ax.set_xlabel("Period")
    ax.set_ylabel("AXATEK share (%)")
    ax.set_ylim(0, 80)
    ax.set_title("H3b — Department adoption paths", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)


def plot_inference_box(ax):
    ax.axis("off")
    ax.set_title("Interaction tests (LR)", loc="left", fontsize=12, fontweight="bold", pad=12)

    ax.text(
        0.03,
        0.82,
        "H3a — Region × Period",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.03,
        0.72,
        f"χ²({H3A_LR['df']}) = {H3A_LR['chi2']:,.0f}   p {H3A_LR['p']}\n"
        f"→ {H3A_LR['decision']}\n"
        "Regions adopt at different speeds\n"
        "(e.g. BKR late jump, KDZ early high)",
        transform=ax.transAxes,
        fontsize=9.8,
        va="top",
        color="#1f3a5f",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef7f5", edgecolor="#b8ddd6"),
    )

    ax.text(
        0.03,
        0.38,
        "H3b — Department × Period",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.03,
        0.28,
        f"χ²({H3B_LR['df']}) = {H3B_LR['chi2']:.2f}   p = {H3B_LR['p']}\n"
        f"Interaction OR = {H3B_LR['or']:.3f}\n"
        f"→ {H3B_LR['decision']}\n"
        "Statistically significant but\n"
        "practically negligible slope gap",
        transform=ax.transAxes,
        fontsize=9.8,
        va="top",
        color="#5c4a1f",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fff8e8", edgecolor="#e8d4a8"),
    )

    ax.text(
        0.03,
        0.04,
        "Gray lines = other regions (all in model).\n"
        "PERIOD, branch, request type & relationship controlled.",
        transform=ax.transAxes,
        fontsize=8.5,
        va="bottom",
        color="#555555",
        style="italic",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Use saved descriptive rates")
    args = parser.parse_args()

    if args.fast:
        print("Fast mode: loading descriptive rates...")
        region_rates, dept_rates = parse_rates_from_results()
    else:
        region_rates, dept_rates = load_from_data()

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig = plt.figure(figsize=(12, 6.2))
    gs = GridSpec(2, 2, width_ratios=[1.65, 1], height_ratios=[1.35, 1], hspace=0.35, wspace=0.28)

    ax_region = fig.add_subplot(gs[0, 0])
    ax_infer = fig.add_subplot(gs[:, 1])
    ax_dept = fig.add_subplot(gs[1, 0])

    plot_region_trends(ax_region, region_rates)
    plot_inference_box(ax_infer)
    plot_dept_trends(ax_dept, dept_rates)

    fig.suptitle(
        "H3: Do adoption trends differ by segment over time?\n"
        "Logistic regression with Region × Period and Department × Period interactions",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    legend_handles = [
        Patch(facecolor="#eef7f5", edgecolor="#b8ddd6", label="H3a: strong regional heterogeneity"),
        Patch(facecolor="#fff8e8", edgecolor="#e8d4a8", label="H3b: significant but tiny dept gap"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(OUT_VIS, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT_VIS, "H3_adoption_trend.png"), dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
