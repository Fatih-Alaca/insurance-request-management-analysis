"""H1 visualization: AXATEK adoption by region and department."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import chi2_contingency

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT_DIR = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Codes"
OUT_PNG = os.path.join(OUT_DIR, "H1_adoption_by_segment.png")
OUT_PDF = os.path.join(OUT_DIR, "H1_adoption_by_segment.pdf")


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


def cramers_v(chi2, n, r, c):
    k = min(r - 1, c - 1)
    if k == 0 or n == 0:
        return np.nan
    return np.sqrt(chi2 / (n * k))


def adoption_stats(df, segment_col, is_ax):
    sub = df[[segment_col]].copy()
    sub["is_axatek"] = is_ax
    sub = sub.dropna(subset=[segment_col])
    ct = pd.crosstab(sub[segment_col], sub["is_axatek"])
    chi2, p, dof, _ = chi2_contingency(ct)
    n = ct.values.sum()
    v = cramers_v(chi2, n, *ct.shape)
    rates = (
        sub.groupby(segment_col)["is_axatek"]
        .agg(axatek_pct=lambda s: s.mean() * 100, n="count")
        .sort_values("axatek_pct", ascending=True)
    )
    return rates, chi2, dof, p, v


def main():
    if not os.path.isfile(PATH):
        raise FileNotFoundError(PATH)

    df = pd.read_excel(PATH, engine="openpyxl")
    is_ax = get_is_axatek(df)
    dept_col = next(
        (c for c in ("Department Name", "Department", "department") if c in df.columns),
        None,
    )
    if dept_col is None:
        raise ValueError("Department column not found.")

    region_rates, r_chi2, r_df, r_p, r_v = adoption_stats(df, "Region", is_ax)
    dept_rates, d_chi2, d_df, d_p, d_v = adoption_stats(df, dept_col, is_ax)
    overall_pct = is_ax.mean() * 100

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.suptitle(
        "H1: AXATEK Adoption Differs by Region and Department",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    navy, teal, gray = "#1f3a5f", "#2a9d8f", "#6c757d"

    # --- Panel A: Region ---
    ax = axes[0]
    y = np.arange(len(region_rates))
    pcts = region_rates["axatek_pct"].values
    colors = [teal if p >= overall_pct else navy for p in pcts]
    ax.barh(y, pcts, color=colors, height=0.65, edgecolor="white")
    ax.axvline(overall_pct, color=gray, linestyle="--", linewidth=1.2, label=f"Overall {overall_pct:.1f}%")
    ax.set_yticks(y)
    ax.set_yticklabels(region_rates.index)
    ax.set_xlabel("AXATEK share (%)")
    ax.set_title("H1a — By Region")
    ax.set_xlim(0, max(pcts) * 1.12)
    for i, (pct, n) in enumerate(zip(pcts, region_rates["n"])):
        ax.text(pct + 0.8, i, f"{pct:.1f}%", va="center", fontsize=9)
    r_p_txt = "p < .001" if r_p < 0.001 else f"p = {r_p:.3f}"
    ax.text(
        0.02,
        0.02,
        f"χ²({int(r_df)}) = {r_chi2:,.0f}\n{r_p_txt}\nCramér's V = {r_v:.2f}",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#dddddd"),
    )

    # --- Panel B: Department ---
    ax = axes[1]
    y = np.arange(len(dept_rates))
    pcts = dept_rates["axatek_pct"].values
    colors = [teal if p >= overall_pct else navy for p in pcts]
    ax.barh(y, pcts, color=colors, height=0.5, edgecolor="white")
    ax.axvline(overall_pct, color=gray, linestyle="--", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(dept_rates.index)
    ax.set_xlabel("AXATEK share (%)")
    ax.set_title("H1b — By Department")
    ax.set_xlim(0, max(pcts) * 1.12)
    for i, pct in enumerate(pcts):
        ax.text(pct + 0.8, i, f"{pct:.1f}%", va="center", fontsize=9)
    d_p_txt = "p < .001" if d_p < 0.001 else f"p = {d_p:.3f}"
    ax.text(
        0.02,
        0.02,
        f"χ²({int(d_df)}) = {d_chi2:,.0f}\n{d_p_txt}\nCramér's V = {d_v:.2f}",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#dddddd"),
    )

    legend_handles = [
        Patch(facecolor=teal, label="Above overall AXATEK %"),
        Patch(facecolor=navy, label="Below overall AXATEK %"),
        plt.Line2D([0], [0], color=gray, linestyle="--", label=f"Overall mean ({overall_pct:.1f}%)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
