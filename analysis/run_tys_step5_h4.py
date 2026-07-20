"""Step 5: H4 - Closure time (Mann-Whitney U + Cliff's delta)."""
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT = r"C:\Users\Hp\tys_step5_h4_results.txt"
OUT_XLSX = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Table_4_8_H4_Closure_Time.xlsx"

ALPHA = 0.05


def log(msg="", lines=None):
    print(msg)
    if lines is not None:
        lines.append(str(msg))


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


def p_str(p):
    return "< .001" if p < 0.001 else f"{p:.3f}".replace("0.", ".")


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
    """Cliff's delta: CRM vs AXATEK. Positive => CRM tends to have higher DuringTime."""
    crm = np.asarray(crm_vals, dtype=float)
    ax = np.asarray(ax_vals, dtype=float)
    n1, n2 = len(crm), len(ax)
    if n1 == 0 or n2 == 0:
        return np.nan
    u1, _ = mannwhitneyu(crm, ax, alternative="two-sided")
    return (2.0 * u1 / (n1 * n2)) - 1.0


def mw_test(crm_vals, ax_vals):
    crm = np.asarray(crm_vals, dtype=float)
    ax = np.asarray(ax_vals, dtype=float)
    crm = crm[~np.isnan(crm)]
    ax = ax[~np.isnan(ax)]
    u, p = mannwhitneyu(crm, ax, alternative="two-sided")
    delta = cliffs_delta(crm, ax)
    return {
        "n_CRM": len(crm),
        "n_AXATEK": len(ax),
        "Median_CRM": float(np.median(crm)),
        "Median_AXATEK": float(np.median(ax)),
        "Mean_CRM": float(np.mean(crm)),
        "Mean_AXATEK": float(np.mean(ax)),
        "U": float(u),
        "p": float(p),
        "Cliff_delta": float(delta),
        "Effect_size": interpret_cliff(delta),
    }


def run_segment_tests(df, group_col, alpha_adj, hypothesis_prefix, lines):
    rows = []
    groups = sorted(df[group_col].dropna().unique())
    log(f"\n--- {hypothesis_prefix}: by {group_col} (Bonferroni alpha = {alpha_adj:.4f}) ---", lines)

    sig_count = 0
    for grp in groups:
        sub = df[df[group_col] == grp]
        crm = sub.loc[sub["is_axatek"] == 0, "during_time"]
        ax = sub.loc[sub["is_axatek"] == 1, "during_time"]
        res = mw_test(crm, ax)
        sig = res["p"] < alpha_adj
        if sig:
            sig_count += 1
        faster = "AXATEK faster" if res["Median_AXATEK"] < res["Median_CRM"] else "CRM faster"
        decision = f"{hypothesis_prefix}0 rejected" if sig else f"{hypothesis_prefix}0 not rejected"

        log(
            f"  {grp}: n_CRM={res['n_CRM']:,} n_AX={res['n_AXATEK']:,}  "
            f"med_CRM={res['Median_CRM']:.1f} med_AX={res['Median_AXATEK']:.1f}  "
            f"p={p_str(res['p'])}  d={res['Cliff_delta']:.3f} ({res['Effect_size']})  "
            f"{decision} ({faster})",
            lines,
        )

        rows.append({
            "Segment": str(grp),
            "Level": group_col,
            "n_CRM": res["n_CRM"],
            "n_AXATEK": res["n_AXATEK"],
            "Median_CRM_min": round(res["Median_CRM"], 1),
            "Median_AXATEK_min": round(res["Median_AXATEK"], 1),
            "Median_diff_CRM_minus_AX": round(res["Median_CRM"] - res["Median_AXATEK"], 1),
            "Mean_CRM_min": round(res["Mean_CRM"], 1),
            "Mean_AXATEK_min": round(res["Mean_AXATEK"], 1),
            "U": round(res["U"], 0),
            "p": res["p"],
            "p_display": p_str(res["p"]),
            "Bonferroni_alpha": alpha_adj,
            "Significant_Bonferroni": "Yes" if sig else "No",
            "Cliff_delta": round(res["Cliff_delta"], 3),
            "Effect_size": res["Effect_size"],
            "Decision": decision,
            "Faster_channel": faster,
        })

    log(f"\n  Significant segments (Bonferroni): {sig_count} of {len(groups)}", lines)
    return rows


def export_table_4_8(overall_row, region_rows, dept_rows, out_path, lines):
    main = pd.DataFrame([overall_row] + region_rows + dept_rows)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        main.to_excel(writer, sheet_name="Table_4_8_Main", index=False)
        pd.DataFrame(region_rows).to_excel(writer, sheet_name="By_region", index=False)
        pd.DataFrame(dept_rows).to_excel(writer, sheet_name="By_department", index=False)

    log(f"\nTable 4.8 Excel saved: {out_path}", lines)
    log("  Sheet 'Table_4_8_Main' -> copy into thesis Table 4.8", lines)


def main():
    lines = []

    if not os.path.isfile(PATH):
        log("ERROR: File not found: " + PATH, lines)
        return

    log("Loading data...", lines)
    df = pd.read_excel(PATH, engine="openpyxl")

    dur_col = pick_col(df, ("DuringTime", "During Time", "during_time"))
    if dur_col is None:
        log("ERROR: DuringTime column not found.", lines)
        return

    region_col = pick_col(df, ("Region",))
    dept_col = pick_col(df, ("Department Name", "Department"))

    df = df.copy()
    df["is_axatek"] = get_is_axatek(df)
    df["during_time"] = pd.to_numeric(df[dur_col], errors="coerce")
    df = df.dropna(subset=["during_time"])

    log(f"Rows with valid DuringTime: {len(df):,}", lines)

    # ========== H4a: Overall ==========
    log("\n" + "=" * 60, lines)
    log("H4a — Overall closure time (CRM vs AXATEK)", lines)
    log("=" * 60, lines)

    crm_all = df.loc[df["is_axatek"] == 0, "during_time"]
    ax_all = df.loc[df["is_axatek"] == 1, "during_time"]
    h4a = mw_test(crm_all, ax_all)

    log(
        f"n_CRM={h4a['n_CRM']:,}  n_AXATEK={h4a['n_AXATEK']:,}",
        lines,
    )
    log(
        f"Median: CRM={h4a['Median_CRM']:.1f} min  AXATEK={h4a['Median_AXATEK']:.1f} min  "
        f"(diff={h4a['Median_CRM'] - h4a['Median_AXATEK']:.1f} min)",
        lines,
    )
    log(
        f"Mean:   CRM={h4a['Mean_CRM']:.1f} min  AXATEK={h4a['Mean_AXATEK']:.1f} min",
        lines,
    )
    log(
        f"Mann-Whitney U={h4a['U']:.0f}  p={p_str(h4a['p'])}  "
        f"Cliff's delta={h4a['Cliff_delta']:.3f} ({h4a['Effect_size']})",
        lines,
    )

    h4a_sig = h4a["p"] < ALPHA
    if h4a_sig:
        log("=> H4a0 REJECTED: closing times differ significantly (overall).", lines)
    else:
        log("=> H4a0 NOT rejected: no significant overall difference.", lines)

    overall_row = {
        "Segment": "Overall",
        "Level": "All",
        "n_CRM": h4a["n_CRM"],
        "n_AXATEK": h4a["n_AXATEK"],
        "Median_CRM_min": round(h4a["Median_CRM"], 1),
        "Median_AXATEK_min": round(h4a["Median_AXATEK"], 1),
        "Median_diff_CRM_minus_AX": round(h4a["Median_CRM"] - h4a["Median_AXATEK"], 1),
        "Mean_CRM_min": round(h4a["Mean_CRM"], 1),
        "Mean_AXATEK_min": round(h4a["Mean_AXATEK"], 1),
        "U": round(h4a["U"], 0),
        "p": h4a["p"],
        "p_display": p_str(h4a["p"]),
        "Bonferroni_alpha": ALPHA,
        "Significant_Bonferroni": "Yes" if h4a_sig else "No",
        "Cliff_delta": round(h4a["Cliff_delta"], 3),
        "Effect_size": h4a["Effect_size"],
        "Decision": "H4a0 rejected" if h4a_sig else "H4a0 not rejected",
        "Faster_channel": "AXATEK faster" if h4a["Median_AXATEK"] < h4a["Median_CRM"] else "CRM faster",
    }

    # ========== H4b: By region (Bonferroni) ==========
    log("\n" + "=" * 60, lines)
    log("H4b — Closure time by region", lines)
    log("=" * 60, lines)

    df["region"] = df[region_col]
    n_regions = df["region"].nunique()
    alpha_region = ALPHA / n_regions
    log(f"Regions: {n_regions}  Bonferroni-adjusted alpha = {alpha_region:.4f}", lines)

    region_rows = run_segment_tests(df, "region", alpha_region, "H4b", lines)

    # ========== H4c: By department (Bonferroni) ==========
    log("\n" + "=" * 60, lines)
    log("H4c — Closure time by department", lines)
    log("=" * 60, lines)

    df["department"] = df[dept_col]
    n_depts = df["department"].nunique()
    alpha_dept = ALPHA / n_depts
    log(f"Departments: {n_depts}  Bonferroni-adjusted alpha = {alpha_dept:.4f}", lines)

    dept_rows = run_segment_tests(df, "department", alpha_dept, "H4c", lines)

    # ========== Summary ==========
    log("\n" + "=" * 60, lines)
    log("H4 SUMMARY FOR THESIS (Section 4.5)", lines)
    log("=" * 60, lines)
    log(
        f"H4a: p {p_str(h4a['p'])}, Cliff's d = {h4a['Cliff_delta']:.3f} ({h4a['Effect_size']}). "
        f"H4a0 {'rejected' if h4a_sig else 'not rejected'}.",
        lines,
    )
    log(
        f"H4b: {sum(r['Significant_Bonferroni'] == 'Yes' for r in region_rows)} of {n_regions} "
        f"regions significant after Bonferroni (alpha = {alpha_region:.4f}).",
        lines,
    )
    log(
        f"H4c: {sum(r['Significant_Bonferroni'] == 'Yes' for r in dept_rows)} of {n_depts} "
        f"departments significant after Bonferroni (alpha = {alpha_dept:.4f}).",
        lines,
    )

    export_table_4_8(overall_row, region_rows, dept_rows, OUT_XLSX, lines)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"\nSaved to: {OUT}", lines)


if __name__ == "__main__":
    main()
