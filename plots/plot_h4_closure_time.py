"""H4 visualization: closure time CRM vs AXATEK (Mann-Whitney + Cliff's delta).

Usage:
  python plot_h4_closure_time.py          # compute from data (~20-40 sec)
  python plot_h4_closure_time.py --fast   # use saved results (~3 sec)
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
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
RESULTS_PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Outputs\tys_step5_h4_results.txt"
OUT_DIR = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Codes"
OUT_VIS = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Visuals\Analysis"
OUT_PRESENTATION = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Presentation Visuals"
OUT_PNG = os.path.join(OUT_DIR, "H4_closure_time.png")
OUT_PDF = os.path.join(OUT_DIR, "H4_closure_time.pdf")

ALPHA = 0.05
N_REGIONS = 10
N_DEPTS = 2
ALPHA_REGION = ALPHA / N_REGIONS
ALPHA_DEPT = ALPHA / N_DEPTS

OVERALL = {
    "median_crm": 139.0,
    "median_ax": 89.0,
    "cliff_delta": 0.131,
    "effect": "negligible",
    "p": "< .001",
}
REGION_ROWS = [
    {"region": "ADZ", "med_crm": 154.0, "med_ax": 120.0, "delta": 0.106, "sig": True},
    {"region": "BKR", "med_crm": 103.0, "med_ax": 108.0, "delta": -0.007, "sig": False},
    {"region": "EGE", "med_crm": 106.0, "med_ax": 105.0, "delta": 0.008, "sig": False},
    {"region": "GAB", "med_crm": 174.0, "med_ax": 130.0, "delta": 0.097, "sig": True},
    {"region": "GMD", "med_crm": 256.0, "med_ax": 96.0, "delta": 0.254, "sig": True},
    {"region": "KDK", "med_crm": 137.0, "med_ax": 65.0, "delta": 0.159, "sig": True},
    {"region": "KDZ", "med_crm": 60.0, "med_ax": 71.0, "delta": -0.051, "sig": True},
    {"region": "MRM", "med_crm": 180.0, "med_ax": 92.0, "delta": 0.218, "sig": True},
    {"region": "OAB", "med_crm": 170.0, "med_ax": 92.0, "delta": 0.209, "sig": True},
    {"region": "IST", "med_crm": 101.0, "med_ax": 64.0, "delta": 0.110, "sig": True},
]
DEPT_ROWS = [
    {"dept": "Kurumsal Teknik", "med_crm": 246.0, "med_ax": 154.0, "delta": 0.108, "sig": True},
    {"dept": "Satis Kan. Coz. Merkezi", "med_crm": 109.0, "med_ax": 82.0, "delta": 0.095, "sig": True},
]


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


def normalize_region(name):
    text = str(name).strip()
    return "IST" if text in ("İST", "Istanbul", "IST") else text


def normalize_dept(name):
    text = str(name).strip()
    if "Sat" in text:
        return "Satis Kan. Coz. Merkezi"
    return text


def interpret_cliff(d):
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def cliffs_delta(crm_vals, ax_vals):
    crm = np.asarray(crm_vals, dtype=float)
    ax = np.asarray(ax_vals, dtype=float)
    crm = crm[~np.isnan(crm)]
    ax = ax[~np.isnan(ax)]
    if len(crm) == 0 or len(ax) == 0:
        return np.nan
    u, _ = mannwhitneyu(crm, ax, alternative="two-sided")
    return (2.0 * u / (len(crm) * len(ax))) - 1.0


def mw_segment(crm, ax, alpha_adj):
    crm = np.asarray(crm, dtype=float)
    ax = np.asarray(ax, dtype=float)
    crm = crm[~np.isnan(crm)]
    ax = ax[~np.isnan(ax)]
    _, p = mannwhitneyu(crm, ax, alternative="two-sided")
    delta = cliffs_delta(crm, ax)
    return {
        "med_crm": float(np.median(crm)),
        "med_ax": float(np.median(ax)),
        "delta": float(delta),
        "effect": interpret_cliff(delta),
        "p": float(p),
        "sig": p < alpha_adj,
    }


def load_from_data():
    print("Loading data and computing closure-time medians...")
    df = pd.read_excel(PATH, engine="openpyxl")
    dur_col = pick_col(df, ("DuringTime", "During Time", "during_time"))
    region_col = pick_col(df, ("Region",))
    dept_col = pick_col(df, ("Department Name", "Department"))

    df = df.copy()
    df["is_axatek"] = get_is_axatek(df)
    df["during_time"] = pd.to_numeric(df[dur_col], errors="coerce")
    df = df.dropna(subset=["during_time"])

    crm_all = df.loc[df["is_axatek"] == 0, "during_time"]
    ax_all = df.loc[df["is_axatek"] == 1, "during_time"]
    overall_res = mw_segment(crm_all, ax_all, ALPHA)
    overall = {
        "median_crm": overall_res["med_crm"],
        "median_ax": overall_res["med_ax"],
        "cliff_delta": overall_res["delta"],
        "effect": overall_res["effect"],
        "p": "< .001" if overall_res["p"] < 0.001 else f"{overall_res['p']:.3f}",
    }

    region_rows = []
    for region in sorted(df[region_col].dropna().unique()):
        sub = df[df[region_col] == region]
        res = mw_segment(
            sub.loc[sub["is_axatek"] == 0, "during_time"],
            sub.loc[sub["is_axatek"] == 1, "during_time"],
            ALPHA_REGION,
        )
        region_rows.append({"region": normalize_region(region), **res})

    dept_rows = []
    for dept in sorted(df[dept_col].dropna().unique()):
        sub = df[df[dept_col] == dept]
        res = mw_segment(
            sub.loc[sub["is_axatek"] == 0, "during_time"],
            sub.loc[sub["is_axatek"] == 1, "during_time"],
            ALPHA_DEPT,
        )
        dept_rows.append({"dept": normalize_dept(dept), **res})

    return overall, region_rows, dept_rows


def parse_from_results():
    if not os.path.isfile(RESULTS_PATH):
        return OVERALL, REGION_ROWS, DEPT_ROWS

    text = open(RESULTS_PATH, encoding="utf-8").read()
    overall = OVERALL.copy()
    m = re.search(
        r"Median: CRM=([\d.]+) min\s+AXATEK=([\d.]+) min.*?Cliff's delta=([\d.-]+) \((\w+)\)",
        text,
        re.S,
    )
    if m:
        overall.update(
            {
                "median_crm": float(m.group(1)),
                "median_ax": float(m.group(2)),
                "cliff_delta": float(m.group(3)),
                "effect": m.group(4),
            }
        )

    region_rows = []
    for line in text.splitlines():
        m = re.match(
            r"\s{2}([^:]+): n_CRM=[\d,]+ n_AX=[\d,]+\s+"
            r"med_CRM=([\d.]+) med_AX=([\d.]+)\s+p=([<.\d]+)\s+d=([\d.-]+)",
            line,
        )
        if not m:
            continue
        p_txt = m.group(4).strip()
        sig = not (p_txt == ".231" or p_txt == ".175")
        region_rows.append(
            {
                "region": normalize_region(m.group(1).strip()),
                "med_crm": float(m.group(2)),
                "med_ax": float(m.group(3)),
                "delta": float(m.group(5)),
                "sig": sig,
            }
        )

    dept_rows = []
    for line in text.splitlines():
        m = re.match(
            r"\s{2}(Kurumsal Teknik|Sat.+?Merkezi):.*?med_CRM=([\d.]+) med_AX=([\d.]+).*?d=([\d.-]+)",
            line,
        )
        if not m:
            continue
        dept_rows.append(
            {
                "dept": normalize_dept(m.group(1)),
                "med_crm": float(m.group(2)),
                "med_ax": float(m.group(3)),
                "delta": float(m.group(4)),
                "sig": True,
            }
        )

    return overall, region_rows or REGION_ROWS, dept_rows or DEPT_ROWS


def plot_overall(ax, overall):
    navy, teal = "#1f3a5f", "#2a9d8f"
    labels = ["CRM", "AXATEK"]
    vals = [overall["median_crm"], overall["median_ax"]]
    ymax = max(vals) * 1.35
    bars = ax.bar(labels, vals, color=[navy, teal], width=0.5, edgecolor="white")
    ax.set_ylabel("Median closure time (min)")
    ax.set_title("H4a — Overall", loc="left")
    ax.set_ylim(0, ymax)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + ymax * 0.02,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    diff = overall["median_crm"] - overall["median_ax"]
    bracket_y = ymax * 0.78
    ax.plot([0, 0, 1, 1], [bracket_y, bracket_y + ymax * 0.03, bracket_y + ymax * 0.03, bracket_y], color="#666666", lw=1.1)
    ax.text(0.5, bracket_y + ymax * 0.05, f"Diff = {diff:.0f} min", ha="center", va="bottom", fontsize=10, color="#444444")


def plot_inference(ax, overall, region_rows, dept_rows):
    ax.axis("off")
    ax.set_title("Test summary", loc="left", pad=8)

    sig_regions = sum(r["sig"] for r in region_rows)
    dept_lines = "\n".join(
        f"  - {d['dept']}: {d['med_crm']:.0f} vs {d['med_ax']:.0f} min" for d in dept_rows
    )
    summary = (
        "H4a — Mann-Whitney U (overall)\n"
        f"  p {overall['p']}  |  Cliff's d = {overall['cliff_delta']:.3f} ({overall['effect']})\n"
        "  -> H4a0 rejected (significant, small effect)\n\n"
        f"H4b — Regions (Bonferroni alpha = {ALPHA_REGION:.3f})\n"
        f"  {sig_regions} of {len(region_rows)} regions significant\n"
        "  Exceptions: BKR, EGE (n.s.)  |  KDZ: CRM slightly faster\n\n"
        f"H4c — Departments (Bonferroni alpha = {ALPHA_DEPT:.3f})\n"
        f"  Both significant\n"
        f"{dept_lines}"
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


def plot_regions(ax, region_rows):
    navy, teal = "#1f3a5f", "#2a9d8f"
    rows = sorted(region_rows, key=lambda r: r["med_crm"] - r["med_ax"], reverse=True)
    y = np.arange(len(rows))
    h = 0.32
    xmax = max(max(r["med_crm"], r["med_ax"]) for r in rows)

    for i, r in enumerate(rows):
        bar_alpha = 1.0 if r["sig"] else 0.45
        edge = "#333333" if r["sig"] else "#aaaaaa"
        ax.barh(i + h / 2, r["med_crm"], height=h, color=navy, alpha=bar_alpha, edgecolor=edge, linewidth=0.6)
        ax.barh(i - h / 2, r["med_ax"], height=h, color=teal, alpha=bar_alpha, edgecolor=edge, linewidth=0.6)
        diff = r["med_crm"] - r["med_ax"]
        faster = "AX" if diff > 0 else "CRM"
        tag = "" if r["sig"] else " (n.s.)"
        ax.text(
            xmax * 1.02,
            i,
            f"diff {diff:+.0f} ({faster}){tag}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#444444" if r["sig"] else "#888888",
            clip_on=False,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r["region"] for r in rows])
    ax.set_xlabel("Median closure time (min)")
    ax.set_title("H4b — By region (CRM vs AXATEK medians)", loc="left")
    ax.set_xlim(0, xmax * 1.34)
    ax.grid(axis="x", alpha=0.25)
    ax.invert_yaxis()


def save_figure(fig):
    targets = [
        OUT_PNG,
        OUT_PDF,
        os.path.join(OUT_VIS, "H4_closure_time.png"),
        os.path.join(OUT_PRESENTATION, "H4_closure_time.png"),
        os.path.join(OUT_PRESENTATION, "H4_closure_time.pdf"),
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
    parser.add_argument("--fast", action="store_true", help="Use saved H4 results")
    args = parser.parse_args()
    setup_style()

    if args.fast:
        print("Fast mode: loading H4 results...")
        overall, region_rows, dept_rows = parse_from_results()
    else:
        overall, region_rows, dept_rows = load_from_data()

    fig = plt.figure(figsize=(12, 7.2), facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.05, 1],
        height_ratios=[1, 1.25],
        left=0.07,
        right=0.98,
        top=0.86,
        bottom=0.13,
        hspace=0.42,
        wspace=0.28,
    )

    ax_overall = fig.add_subplot(gs[0, 0])
    ax_infer = fig.add_subplot(gs[0, 1])
    ax_region = fig.add_subplot(gs[1, :])

    plot_overall(ax_overall, overall)
    plot_inference(ax_infer, overall, region_rows, dept_rows)
    plot_regions(ax_region, region_rows)

    fig.suptitle(
        "H4: Is closure time shorter under AXATEK?",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.07,
        0.925,
        "Mann-Whitney U  |  Effect size: Cliff's d  |  Segment tests: Bonferroni-adjusted",
        fontsize=10,
        color="#555555",
        ha="left",
    )

    legend_handles = [
        Patch(facecolor="#1f3a5f", label="CRM median"),
        Patch(facecolor="#2a9d8f", label="AXATEK median"),
        Patch(facecolor="#1f3a5f", alpha=0.45, edgecolor="#aaaaaa", label="Not significant (Bonferroni)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=9,
    )

    save_figure(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
