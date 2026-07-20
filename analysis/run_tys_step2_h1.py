import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT = r"C:\Users\Hp\tys_step2_h1_results.txt"

if not os.path.isfile(PATH):
    print("ERROR: File not found:", PATH)
    sys.exit(1)

lines = []

def log(msg=""):
    lines.append(str(msg))
    print(msg)


def get_is_axatek(df):
    for name in ("is_axatek", "Is_Axatek", "IsAxatek", "Is_Axatek"):
        if name in df.columns:
            col = df[name]
            if pd.api.types.is_numeric_dtype(col):
                return col.fillna(0).astype(int) == 1, name
            return col.astype(str).str.upper().isin(["1", "TRUE", "AXATEK"]), name
    if "CrmRecordCreatingSource" in df.columns:
        return (
            df["CrmRecordCreatingSource"].astype(str).str.upper().str.contains("AXATEK", na=False),
            "CrmRecordCreatingSource",
        )
    raise ValueError("No AXATEK indicator column found.")


def cramers_v(chi2, n, r, c):
    k = min(r - 1, c - 1)
    if k == 0 or n == 0:
        return np.nan
    return np.sqrt(chi2 / (n * k))


def interpret_v(v):
    if np.isnan(v):
        return "n/a"
    if v < 0.10:
        return "negligible / small"
    if v < 0.30:
        return "small"
    if v < 0.50:
        return "medium"
    return "large"


def run_chi_square(df, segment_col, is_ax, label):
    log("")
    log("=" * 60)
    log(f"H1 — {label}")
    log(f"Segment column: {segment_col}")
    log("=" * 60)

    sub = df[[segment_col]].copy()
    sub["is_axatek"] = is_ax.values
    sub = sub.dropna(subset=[segment_col])

    # Crosstab: rows = segment, cols = 0=CRM, 1=AXATEK
    ct = pd.crosstab(sub[segment_col], sub["is_axatek"])
    ct.columns = ["CRM (0)", "AXATEK (1)"]
    ct["Total"] = ct.sum(axis=1)
    ct["AXATEK %"] = (ct["AXATEK (1)"] / ct["Total"] * 100).round(1)
    ct = ct.sort_values("AXATEK %", ascending=False)

    log("\nCross-tabulation (observed frequencies):")
    log(ct.to_string())

  # For chi-square: use raw 0/1 columns only
    ct_test = pd.crosstab(sub[segment_col], sub["is_axatek"])
    chi2, p, dof, expected = chi2_contingency(ct_test)
    n = ct_test.values.sum()
    r, c = ct_test.shape
    v = cramers_v(chi2, n, r, c)

    log(f"\nPearson chi-square test:")
    log(f"  chi2  = {chi2:,.2f}")
    log(f"  df    = {dof}")
    log(f"  p     = {p:.2e}" if p < 0.001 else f"  p     = {p:.4f}")
    log(f"  n     = {n:,}")
    log(f"  Cramer's V = {v:.4f}  ({interpret_v(v)} effect)")

    alpha = 0.05
    if p < alpha:
        log(f"  Decision (alpha={alpha}): REJECT H0 — usage rates differ significantly.")
    else:
        log(f"  Decision (alpha={alpha}): FAIL TO REJECT H0.")

    if p < alpha and v < 0.10:
        log("  Note: Statistically significant but very small effect (large n).")

    # Null hypotheses text
    if "Region" in label:
        log("\n  H1a0: No difference by region → REJECTED" if p < alpha else "\n  H1a0: NOT rejected")
    else:
        log("\n  H1b0: No difference by department → REJECTED" if p < alpha else "\n  H1b0: NOT rejected")

    return {"label": label, "chi2": chi2, "df": dof, "p": p, "v": v, "n": n}


df = pd.read_excel(PATH, engine="openpyxl")
is_ax, src = get_is_axatek(df)
log(f"Rows: {len(df):,} | AXATEK source: {src}")

dept_col = next((c for c in ("Department Name", "Department", "department") if c in df.columns), None)
if "Region" not in df.columns:
    log("ERROR: Region column not found.")
    sys.exit(1)
if dept_col is None:
    log("ERROR: Department column not found.")
    sys.exit(1)

r1 = run_chi_square(df, "Region", is_ax, "H1a — Region")
r2 = run_chi_square(df, dept_col, is_ax, "H1b — Department")

log("\n" + "=" * 60)
for r in (r1, r2):
    p_str = f"p < .001" if r["p"] < 0.001 else f"p = {r['p']:.3f}"
    dec = "rejected" if r["p"] < 0.05 else "not rejected"
    log(
        f"{r['label']}: chi2({int(r['df'])}) = {r['chi2']:.2f}, {p_str}, "
        f"Cramer's V = {r['v']:.3f} ({interpret_v(r['v'])}). H0 {dec}."
    )

log("=" * 60)

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
log(f"\nSaved to: {OUT}")
