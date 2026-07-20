"""H2 visualization: forest plot of key logistic regression odds ratios.

Usage:
  python plot_h2_logistic.py          # fit model from data (~1-2 min)
  python plot_h2_logistic.py --fast   # use saved Table_4_6 CSV (~5 sec)
"""
import argparse
import os
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
CSV_PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Visuals\Analysis\Table_4_6_H2_Logistic_OR.csv"
RESULTS_PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Outputs\tys_step3_h2_results.txt"
OUT_DIR = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Codes"
OUT_VIS = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Visuals\Analysis"
N_OBS = 330_243
PSEUDO_R2 = 0.2208
OUT_PNG = os.path.join(OUT_DIR, "H2_logistic_odds_ratios.png")
OUT_PDF = os.path.join(OUT_DIR, "H2_logistic_odds_ratios.pdf")


def get_is_axatek(df):
    for name in ("is_axatek", "Is_Axatek", "IsAxatek", "Is_Axatek"):
        if name in df.columns:
            col = df[name]
            if pd.api.types.is_numeric_dtype(col):
                return col.fillna(0).astype(int), name
            s = col.astype(str).str.upper()
            return s.isin(["1", "TRUE", "AXATEK"]).astype(int), name
    s = df["CrmRecordCreatingSource"].astype(str).str.upper()
    return s.str.contains("AXATEK", na=False).astype(int), "CrmRecordCreatingSource"


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def fit_h2_model(df):
    y, _ = get_is_axatek(df)
    cols = {
        "region": pick_col(df, ("Region", "region")),
        "department": pick_col(df, ("Department Name", "Department", "department")),
        "branch": pick_col(df, ("Branch", "branch")),
        "relationship": pick_col(df, ("RelationshipType", "Relationship Type", "Relationship")),
        "request_type": pick_col(df, ("Request Type", "RequestType", "request_type")),
        "period": pick_col(df, ("Period", "period", "PERIOD")),
    }
    if any(v is None for v in cols.values()):
        raise ValueError(f"Missing columns: {cols}")

    model_df = pd.DataFrame({k: df[v] for k, v in cols.items()})
    model_df["is_axatek"] = y.values
    model_df = model_df.dropna()
    for c in ("region", "department", "branch", "relationship", "request_type"):
        model_df[c] = model_df[c].astype("category")
    model_df["period"] = pd.to_numeric(model_df["period"], errors="coerce")
    model_df = model_df.dropna(subset=["period"])

    formula = (
        "is_axatek ~ C(region) + C(branch) + C(department) + "
        "C(relationship) + C(request_type) + period"
    )
    try:
        model = smf.logit(formula, data=model_df).fit(disp=False, maxiter=200, method="lbfgs")
    except Exception:
        model = smf.logit(formula, data=model_df).fit(disp=False, maxiter=200, method="newton")
    return model, len(model_df)


def extract_or_row(model, term, label):
    if term not in model.params.index:
        return None
    or_val = float(np.exp(model.params[term]))
    ci = np.exp(model.conf_int().loc[term])
    p = float(model.pvalues[term])
    return {
        "label": label,
        "or": or_val,
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p": p,
        "sig": p < 0.05,
    }


def region_label(term):
    # C(region)[T.KDZ] -> KDZ (vs ADZ)
    code = term.split("[T.")[1].rstrip("]")
    return f"{code} (vs ADZ)"


def plot_forest(ax, rows, title, xlim):
    navy, teal, gray = "#1f3a5f", "#2a9d8f", "#6c757d"
    rows = sorted(rows, key=lambda r: r["or"])
    y = np.arange(len(rows))
    colors = [teal if r["or"] >= 1 else navy for r in rows]

    for i, r in enumerate(rows):
        lo = r["ci_low"] if np.isfinite(r["ci_low"]) else r["or"] * 0.85
        hi = r["ci_high"] if np.isfinite(r["ci_high"]) else r["or"] * 1.15
        ax.plot([lo, hi], [i, i], color=gray, linewidth=2, zorder=1)
        ax.scatter(r["or"], i, color=colors[i], s=55, zorder=2, edgecolors="white", linewidth=0.6)

    ax.axvline(1.0, color="#c0392b", linestyle="--", linewidth=1.2, label="OR = 1 (no effect)")
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(xlim)
    ax.set_xlabel("Odds ratio (log scale)")
    ax.set_title(title, loc="left", pad=10)
    ax.grid(axis="x", alpha=0.25, which="both")

    for i, r in enumerate(rows):
        hi = r["ci_high"] if np.isfinite(r["ci_high"]) else r["or"] * 1.15
        ax.text(
            min(xlim[1] * 0.92, r["ci_high"] * 1.15),
            i,
            f"{r['or']:.2f}",
            va="center",
            ha="left",
            fontsize=9,
            color=colors[i],
            fontweight="bold",
        )


def plot_highlights(ax, highlights, pseudo_r2, n_obs):
    ax.axis("off")
    ax.set_title("Controlled predictors (highlights)", loc="left", fontsize=12, fontweight="bold", pad=10)

    y = 0.88
    line_h = 0.17
    for item in highlights:
        color = "#2a9d8f" if item["sig"] else "#6c757d"
        status = "Significant" if item["sig"] else "Not significant"
        ax.text(
            0.02,
            y,
            item["name"],
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
        )
        ax.text(
            0.02,
            y - 0.05,
            f"OR = {item['or']:.2f}   |   {status}",
            transform=ax.transAxes,
            fontsize=10,
            color=color,
            va="top",
        )
        if item.get("note"):
            ax.text(
                0.02,
                y - 0.095,
                item["note"],
                transform=ax.transAxes,
                fontsize=9,
                color="#555555",
                va="top",
                style="italic",
            )
        y -= line_h

    ax.text(
        0.02,
        0.08,
        f"n = {n_obs:,}\nPseudo R² = {pseudo_r2:.2f}\nRequest type & relationship controlled",
        transform=ax.transAxes,
        fontsize=9.5,
        color="#333333",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7f9fb", edgecolor="#dde3ea"),
    )


def parse_ci(ci_text):
    nums = re.findall(r"\d+\.?\d*", str(ci_text).replace(",", "."))
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return np.nan, np.nan


def load_from_csv():
    table = pd.read_csv(CSV_PATH)
    region_rows = []
    highlights_src = {}
    for _, row in table.iterrows():
        var = str(row["Variable"])
        or_val = float(row["OR"])
        ci_low, ci_high = parse_ci(row.get("95% CI", ""))
        p_txt = str(row["p"]).strip()
        sig = str(row.get("Significant", "")).strip().lower() == "yes"
        if not sig and p_txt.startswith("<"):
            sig = True
        entry = {"label": var, "or": or_val, "ci_low": ci_low, "ci_high": ci_high, "p": 0.0, "sig": sig}
        if var.startswith("Region:"):
            region_rows.append(
                {
                    **entry,
                    "label": var.replace("Region:", "").strip(),
                }
            )
        elif var.startswith("Department:"):
            highlights_src["dept"] = (entry, "Satış Kan. Çöz. Merkezi vs Kurumsal Teknik")
        elif var.startswith("Branch:"):
            highlights_src["branch"] = (entry, "Sağlık vs Elementer — no extra effect")
        elif var.lower().startswith("period"):
            highlights_src["period"] = (entry, "Adoption rises over time")
    return region_rows, highlights_src


def load_from_model():
    print("Loading data and fitting H2 model (may take 1–2 min)...")
    df = pd.read_excel(PATH, engine="openpyxl")
    model, n_obs = fit_h2_model(df)

    region_rows = []
    for term in model.params.index:
        if term.startswith("C(region)"):
            region_rows.append(extract_or_row(model, term, region_label(term)))

    dept_terms = [t for t in model.params.index if t.startswith("C(department)")]
    branch_terms = [t for t in model.params.index if t.startswith("C(branch)")]

    dept = extract_or_row(model, dept_terms[0], "Department") if dept_terms else None
    branch = extract_or_row(model, branch_terms[0], "Branch") if branch_terms else None
    period = extract_or_row(model, "period", "Period")
    highlights_src = {
        "dept": (dept, "Satış Kan. Çöz. Merkezi vs Kurumsal Teknik"),
        "branch": (branch, "Sağlık vs Elementer — no extra effect"),
        "period": (period, "Adoption rises over time"),
    }
    return region_rows, highlights_src, n_obs, model.prsquared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Plot from saved Table_4_6 CSV")
    args = parser.parse_args()

    if args.fast:
        print("Fast mode: loading OR table from CSV...")
        region_rows, highlights_src = load_from_csv()
        n_obs, pseudo_r2 = N_OBS, PSEUDO_R2
    else:
        region_rows, highlights_src, n_obs, pseudo_r2 = load_from_model()

    highlights = [
        {"name": "Department", "or": highlights_src["dept"][0]["or"], "sig": highlights_src["dept"][0]["sig"], "note": highlights_src["dept"][1]},
        {"name": "Branch", "or": highlights_src["branch"][0]["or"], "sig": highlights_src["branch"][0]["sig"], "note": highlights_src["branch"][1]},
        {"name": "Period (control)", "or": highlights_src["period"][0]["or"], "sig": highlights_src["period"][0]["sig"], "note": highlights_src["period"][1]},
    ]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig = plt.figure(figsize=(12, 6))
    gs = GridSpec(1, 2, width_ratios=[1.55, 1], wspace=0.28)
    ax_forest = fig.add_subplot(gs[0, 0])
    ax_side = fig.add_subplot(gs[0, 1])

    plot_forest(
        ax_forest,
        region_rows,
        "H2a — Regional odds of AXATEK (reference: ADZ)",
        xlim=(0.03, 4.0),
    )
    plot_highlights(ax_side, highlights, pseudo_r2, n_obs)

    fig.suptitle(
        "H2: Which segments predict AXATEK use?\n"
        "Multivariate logistic regression (all other variables held constant)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    legend_handles = [
        Patch(facecolor="#2a9d8f", label="Higher AXATEK odds (OR > 1)"),
        Patch(facecolor="#1f3a5f", label="Lower AXATEK odds (OR < 1)"),
        plt.Line2D([0], [0], color="#c0392b", linestyle="--", label="OR = 1"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.06),
    )

    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(OUT_VIS, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT_VIS, "H2_logistic_odds_ratios.png"), dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
