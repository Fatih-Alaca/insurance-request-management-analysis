"""H5 visualization: activity-duration link CRM vs AXATEK (Spearman + Fisher z).

Usage:
  python plot_h5_complexity.py          # compute from data (~30-60 sec)
  python plot_h5_complexity.py --fast   # use saved results + binned trends
"""
import argparse
import os
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.stats import norm, spearmanr

warnings.filterwarnings("ignore")

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
RESULTS_PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Outputs\tys_step6_h5_results.txt"
OUT_DIR = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Codes"
OUT_VIS = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Visuals\Analysis"
OUT_PRESENTATION = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Presentation Visuals"

FIELLER_FACTOR = 1.06
ALPHA = 0.05
ACTIVITY_BINS = [0, 1, 2, 3, 5, 10, 25, 1000]
ACTIVITY_LABELS = ["1", "2", "3", "4-5", "6-10", "11-25", "25+"]

CRM_STATS = {"n": 174_871, "r": 0.5164, "p": "< .001", "effect": "large"}
AX_STATS = {"n": 155_372, "r": 0.4540, "p": "< .001", "effect": "medium"}
FISHER = {"z": 22.7432, "p": "< .001", "r_diff": 0.0624}
INTERACTION = {"beta": -55.9988, "p": "< .001", "r2": 0.2331}


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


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


def interpret_r(r):
    a = abs(r)
    if a < 0.10:
        return "negligible"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "medium"
    return "large"


def fisher_z_test_spearman(r1, n1, r2, n2):
    r1 = np.clip(r1, -0.999999, 0.999999)
    r2 = np.clip(r2, -0.999999, 0.999999)
    z1 = np.arctanh(r1)
    z2 = np.arctanh(r2)
    se = np.sqrt(FIELLER_FACTOR / (n1 - 3) + FIELLER_FACTOR / (n2 - 3))
    z_stat = (z1 - z2) / se
    p = 2 * norm.sf(abs(z_stat))
    return z_stat, p


def spearman_block(x, y):
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    r, p = spearmanr(x, y)
    return {
        "n": int(len(x)),
        "r": float(r),
        "p": float(p),
        "effect": interpret_r(r),
    }


def load_work_df():
    df = pd.read_excel(PATH, engine="openpyxl")
    act_col = pick_col(df, ("ActivityCount", "Activity Count", "activity_count"))
    dur_col = pick_col(df, ("DuringTime", "During Time", "during_time"))
    work = pd.DataFrame(
        {
            "is_axatek": get_is_axatek(df),
            "activity_count": pd.to_numeric(df[act_col], errors="coerce"),
            "during_time": pd.to_numeric(df[dur_col], errors="coerce"),
        }
    ).dropna()
    return work


def compute_binned_trends(work):
    work = work.copy()
    work["act_bin"] = pd.cut(
        work["activity_count"],
        bins=ACTIVITY_BINS,
        labels=ACTIVITY_LABELS,
        right=True,
        include_lowest=True,
    )
    trend = (
        work.groupby(["act_bin", "is_axatek"], observed=True)["during_time"]
        .median()
        .reset_index()
    )
    crm = trend[trend["is_axatek"] == 0].set_index("act_bin")["during_time"]
    ax = trend[trend["is_axatek"] == 1].set_index("act_bin")["during_time"]
    x = np.arange(len(ACTIVITY_LABELS))
    return x, crm.reindex(ACTIVITY_LABELS).values, ax.reindex(ACTIVITY_LABELS).values


def load_from_data():
    print("Loading data and computing H5 statistics...")
    work = load_work_df()
    crm_mask = work["is_axatek"] == 0
    ax_mask = work["is_axatek"] == 1

    crm = spearman_block(
        work.loc[crm_mask, "activity_count"].values,
        work.loc[crm_mask, "during_time"].values,
    )
    ax = spearman_block(
        work.loc[ax_mask, "activity_count"].values,
        work.loc[ax_mask, "during_time"].values,
    )
    z_stat, fisher_p = fisher_z_test_spearman(crm["r"], crm["n"], ax["r"], ax["n"])

    crm_stats = {
        "n": crm["n"],
        "r": crm["r"],
        "p": "< .001" if crm["p"] < 0.001 else f"{crm['p']:.3f}",
        "effect": crm["effect"],
    }
    ax_stats = {
        "n": ax["n"],
        "r": ax["r"],
        "p": "< .001" if ax["p"] < 0.001 else f"{ax['p']:.3f}",
        "effect": ax["effect"],
    }
    fisher = {
        "z": z_stat,
        "p": "< .001" if fisher_p < 0.001 else f"{fisher_p:.3f}",
        "r_diff": crm["r"] - ax["r"],
    }
    interaction = INTERACTION.copy()
    x, crm_med, ax_med = compute_binned_trends(work)
    return crm_stats, ax_stats, fisher, interaction, x, crm_med, ax_med


def parse_from_results():
    crm_stats = CRM_STATS.copy()
    ax_stats = AX_STATS.copy()
    fisher = FISHER.copy()
    interaction = INTERACTION.copy()

    if os.path.isfile(RESULTS_PATH):
        text = open(RESULTS_PATH, encoding="utf-8").read()
        m_crm = re.search(r"CRM \(n=([\d,]+)\):\s+r=([\d.]+)", text)
        m_ax = re.search(r"AXATEK \(n=([\d,]+)\):\s+r=([\d.]+)", text)
        m_f = re.search(r"z = ([\d.]+)\s+p = (< \.001|[\d.]+)", text)
        m_diff = re.search(r"r difference \(CRM - AXATEK\) = ([\d.]+)", text)
        m_beta = re.search(r"beta=([-\d.]+).*?p=(< \.001|[\d.]+)", text)
        m_r2 = re.search(r"R-squared = ([\d.]+)", text)
        if m_crm:
            crm_stats.update({"n": int(m_crm.group(1).replace(",", "")), "r": float(m_crm.group(2))})
        if m_ax:
            ax_stats.update({"n": int(m_ax.group(1).replace(",", "")), "r": float(m_ax.group(2))})
        if m_f:
            fisher.update({"z": float(m_f.group(1)), "p": m_f.group(2)})
        if m_diff:
            fisher["r_diff"] = float(m_diff.group(1))
        if m_beta:
            interaction.update({"beta": float(m_beta.group(1)), "p": m_beta.group(2)})
        if m_r2:
            interaction["r2"] = float(m_r2.group(1))

    crm_stats["effect"] = interpret_r(crm_stats["r"])
    ax_stats["effect"] = interpret_r(ax_stats["r"])
    return crm_stats, ax_stats, fisher, interaction


def load_binned_fast():
    print("Computing binned median trends from data...")
    work = load_work_df()
    return compute_binned_trends(work)


def plot_spearman_bars(ax, crm_stats, ax_stats):
    navy, teal = "#1f3a5f", "#2a9d8f"
    labels = ["CRM", "AXATEK"]
    vals = [crm_stats["r"], ax_stats["r"]]
    ymax = 0.65
    bars = ax.bar(labels, vals, color=[navy, teal], width=0.5, edgecolor="white")
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Spearman rho")
    ax.set_title("H5a — Activity vs closure time correlation", loc="left")
    ax.axhline(0, color="#999999", linewidth=0.8)
    for bar, val, stats in zip(bars, vals, [crm_stats, ax_stats]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"r = {val:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            0.03,
            f"n = {stats['n']:,}\n({stats['effect']})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#555555",
        )


def plot_summary(ax, crm_stats, ax_stats, fisher, interaction):
    ax.axis("off")
    ax.set_title("Test summary", loc="left", pad=8)
    summary = (
        "H5a — Fisher z (compare correlations)\n"
        f"  z = {fisher['z']:.2f}  |  p {fisher['p']}\n"
        f"  r diff (CRM - AXATEK) = {fisher['r_diff']:.3f}\n"
        "  -> H5a0 rejected\n\n"
        "Interpretation\n"
        "  Both channels: more activity -> longer closure\n"
        "  CRM link is stronger (steeper association)\n\n"
        "Supporting OLS interaction\n"
        f"  Activity x AXATEK beta = {interaction['beta']:.1f} min\n"
        f"  p {interaction['p']}  |  R-sq = {interaction['r2']:.2f}\n"
        "  -> Extra activity adds less time in AXATEK"
    )
    ax.text(
        0.0,
        1.0,
        summary,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        linespacing=1.45,
        color="#1f3a5f",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f7f9fb", edgecolor="#d0d8e0"),
    )


def plot_binned_trends(ax, x, crm_med, ax_med):
    navy, teal = "#1f3a5f", "#2a9d8f"
    ax.plot(x, crm_med, color=navy, marker="o", linewidth=2.4, label="CRM")
    ax.plot(x, ax_med, color=teal, marker="o", linewidth=2.4, label="AXATEK")
    ax.set_xticks(x)
    ax.set_xticklabels(ACTIVITY_LABELS)
    ax.set_xlabel("Activity count (binned)")
    ax.set_ylabel("Median closure time (min)")
    ax.set_title("Median closure time by activity level", loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    ax.text(
        0.98,
        0.05,
        "AXATEK rises more slowly\nwith activity -> structural advantage\nfor complex tickets",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.8,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#dddddd", alpha=0.95),
    )


def save_figure(fig):
    targets = [
        os.path.join(OUT_DIR, "H5_process_complexity.png"),
        os.path.join(OUT_DIR, "H5_process_complexity.pdf"),
        os.path.join(OUT_VIS, "H5_process_complexity.png"),
        os.path.join(OUT_PRESENTATION, "H5_process_complexity.png"),
        os.path.join(OUT_PRESENTATION, "H5_process_complexity.pdf"),
    ]
    for path in targets:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".png":
            fig.savefig(path, dpi=200, facecolor="white")
        else:
            fig.savefig(path, facecolor="white")
        print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Use saved H5 stats; still loads data for trend panel")
    args = parser.parse_args()
    setup_style()

    if args.fast:
        print("Fast mode: loading H5 summary stats...")
        crm_stats, ax_stats, fisher, interaction = parse_from_results()
    else:
        crm_stats, ax_stats, fisher, interaction, x, crm_med, ax_med = load_from_data()

    if args.fast:
        x, crm_med, ax_med = load_binned_fast()

    fig = plt.figure(figsize=(12, 7.2), facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.05, 1],
        height_ratios=[1, 1.2],
        left=0.07,
        right=0.98,
        top=0.86,
        bottom=0.13,
        hspace=0.42,
        wspace=0.28,
    )

    ax_bars = fig.add_subplot(gs[0, 0])
    ax_summary = fig.add_subplot(gs[0, 1])
    ax_trend = fig.add_subplot(gs[1, :])

    plot_spearman_bars(ax_bars, crm_stats, ax_stats)
    plot_summary(ax_summary, crm_stats, ax_stats, fisher, interaction)
    plot_binned_trends(ax_trend, x, crm_med, ax_med)

    fig.suptitle(
        "H5: Does the activity-duration link differ by system?",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.07,
        0.925,
        "Spearman correlation  |  Fisher z test  |  Supporting OLS interaction (controls included)",
        fontsize=10,
        color="#555555",
        ha="left",
    )

    save_figure(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
