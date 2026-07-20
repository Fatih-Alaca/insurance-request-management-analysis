"""Step 6: H5 - Process complexity (Spearman + Fisher z; supporting interaction regression)."""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, norm

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT = r"C:\Users\Hp\tys_step6_h5_results.txt"
OUT_XLSX = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Table_4_9_H5_Process_Complexity.xlsx"

FIELLER_FACTOR = 1.06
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
    """Compare two independent Spearman correlations (Fieller et al., 1957 adjustment)."""
    r1 = np.clip(r1, -0.999999, 0.999999)
    r2 = np.clip(r2, -0.999999, 0.999999)
    z1 = np.arctanh(r1)
    z2 = np.arctanh(r2)
    se = np.sqrt(FIELLER_FACTOR / (n1 - 3) + FIELLER_FACTOR / (n2 - 3))
    z_stat = (z1 - z2) / se
    p = 2 * norm.sf(abs(z_stat))
    return z_stat, p, z1, z2, se


def spearman_block(x, y):
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    r, p = spearmanr(x, y)
    return {
        "n": int(len(x)),
        "r": float(r),
        "p": float(p),
        "Effect_size": interpret_r(r),
    }


def fit_interaction_regression(model_df):
    formula = (
        "during_time ~ activity_count * is_axatek + C(region) + C(branch) + "
        "C(department) + C(relationship) + C(request_type) + period"
    )
    try:
        return smf.ols(formula, data=model_df).fit()
    except Exception:
        return smf.ols(formula, data=model_df).fit(cov_type="HC1")


def export_table_4_9(crm, ax, z_stat, fisher_p, reg_model, out_path, lines):
    main_rows = [
        {
            "Source": "CRM",
            "n": crm["n"],
            "Spearman_r": round(crm["r"], 4),
            "p": crm["p"],
            "p_display": p_str(crm["p"]),
            "Effect_size": crm["Effect_size"],
        },
        {
            "Source": "AXATEK",
            "n": ax["n"],
            "Spearman_r": round(ax["r"], 4),
            "p": ax["p"],
            "p_display": p_str(ax["p"]),
            "Effect_size": ax["Effect_size"],
        },
        {
            "Source": "Difference (Fisher z)",
            "n": f"{crm['n']} vs {ax['n']}",
            "Spearman_r": "",
            "p": fisher_p,
            "p_display": p_str(fisher_p),
            "Effect_size": "",
        },
    ]
    main = pd.DataFrame(main_rows)

    fisher_detail = pd.DataFrame([{
        "CRM_r": round(crm["r"], 4),
        "AXATEK_r": round(ax["r"], 4),
        "r_difference": round(crm["r"] - ax["r"], 4),
        "Fisher_z": round(z_stat, 4),
        "p": fisher_p,
        "p_display": p_str(fisher_p),
        "Fieller_factor": FIELLER_FACTOR,
        "H5a0_decision": "rejected" if fisher_p < ALPHA else "not rejected",
    }])

    reg_rows = []
    if reg_model is not None:
        terms = [
            ("activity_count", "ActivityCount (main)"),
            ("is_axatek", "is_axatek (main)"),
            ("activity_count:is_axatek", "ActivityCount x is_axatek (interaction)"),
        ]
        conf = reg_model.conf_int()
        for term, label in terms:
            if term not in reg_model.params.index:
                continue
            reg_rows.append({
                "Term": label,
                "Coefficient": round(reg_model.params[term], 4),
                "CI_lower": round(conf.loc[term, 0], 4),
                "CI_upper": round(conf.loc[term, 1], 4),
                "p": reg_model.pvalues[term],
                "p_display": p_str(reg_model.pvalues[term]),
                "Significant": "Yes" if reg_model.pvalues[term] < ALPHA else "No",
            })
    reg_df = pd.DataFrame(reg_rows)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        main.to_excel(writer, sheet_name="Table_4_9_Main", index=False)
        fisher_detail.to_excel(writer, sheet_name="Fisher_z_detail", index=False)
        if not reg_df.empty:
            reg_df.to_excel(writer, sheet_name="Regression_sensitivity", index=False)

    log(f"\nTable 4.9 Excel saved: {out_path}", lines)
    log("  Sheet 'Table_4_9_Main' -> copy into thesis Table 4.9", lines)


def main():
    lines = []

    if not os.path.isfile(PATH):
        log("ERROR: File not found: " + PATH, lines)
        return

    log("Loading data...", lines)
    df = pd.read_excel(PATH, engine="openpyxl")

    act_col = pick_col(df, ("ActivityCount", "Activity Count", "activity_count"))
    dur_col = pick_col(df, ("DuringTime", "During Time", "during_time"))
    if act_col is None or dur_col is None:
        log("ERROR: ActivityCount or DuringTime column not found.", lines)
        return

    region_col = pick_col(df, ("Region",))
    dept_col = pick_col(df, ("Department Name", "Department"))
    branch_col = pick_col(df, ("Branch",))
    rel_col = pick_col(df, ("RelationshipType", "Relationship Type"))
    rt_col = pick_col(df, ("Request Type", "RequestType"))
    period_col = pick_col(df, ("Period", "period", "PERIOD"))

    work = pd.DataFrame()
    work["is_axatek"] = get_is_axatek(df)
    work["activity_count"] = pd.to_numeric(df[act_col], errors="coerce")
    work["during_time"] = pd.to_numeric(df[dur_col], errors="coerce")
    work["region"] = df[region_col]
    work["department"] = df[dept_col]
    work["branch"] = df[branch_col]
    work["relationship"] = df[rel_col]
    work["request_type"] = df[rt_col]
    work["period"] = pd.to_numeric(df[period_col], errors="coerce")
    work = work.dropna(subset=["activity_count", "during_time"])

    log(f"Rows with valid ActivityCount and DuringTime: {len(work):,}", lines)

    crm_mask = work["is_axatek"] == 0
    ax_mask = work["is_axatek"] == 1

    # ========== H5a: Spearman by source ==========
    log("\n" + "=" * 60, lines)
    log("H5a — Spearman correlation: ActivityCount vs DuringTime", lines)
    log("=" * 60, lines)

    crm = spearman_block(
        work.loc[crm_mask, "activity_count"].values,
        work.loc[crm_mask, "during_time"].values,
    )
    ax = spearman_block(
        work.loc[ax_mask, "activity_count"].values,
        work.loc[ax_mask, "during_time"].values,
    )

    log(f"\nCRM (n={crm['n']:,}):    r={crm['r']:.4f}  p={p_str(crm['p'])}  ({crm['Effect_size']})", lines)
    log(f"AXATEK (n={ax['n']:,}): r={ax['r']:.4f}  p={p_str(ax['p'])}  ({ax['Effect_size']})", lines)

    z_stat, fisher_p, z1, z2, se = fisher_z_test_spearman(
        crm["r"], crm["n"], ax["r"], ax["n"]
    )
    log(f"\nFisher z test (difference between correlations):", lines)
    log(f"  z = {z_stat:.4f}  p = {p_str(fisher_p)}  (Fieller factor = {FIELLER_FACTOR})", lines)
    log(f"  r difference (CRM - AXATEK) = {crm['r'] - ax['r']:.4f}", lines)

    if fisher_p < ALPHA:
        log("=> H5a0 REJECTED: the ActivityCount–DuringTime relationship differs between CRM and AXATEK.", lines)
    else:
        log("=> H5a0 NOT rejected: no significant difference in the relationship.", lines)

    # ========== Supporting: interaction regression ==========
    log("\n" + "=" * 60, lines)
    log("H5 — Supporting interaction regression (sensitivity analysis)", lines)
    log("=" * 60, lines)

    reg_df = work.copy()
    for c in ("region", "department", "branch", "relationship", "request_type"):
        reg_df[c] = reg_df[c].astype("category")
    reg_df["period"] = reg_df["period"].astype(int)

    log("Fitting OLS with ActivityCount x is_axatek interaction...", lines)
    reg_model = fit_interaction_regression(reg_df)

    int_term = "activity_count:is_axatek"
    if int_term in reg_model.params.index:
        coef = reg_model.params[int_term]
        p_int = reg_model.pvalues[int_term]
        ci = reg_model.conf_int().loc[int_term]
        log(
            f"Interaction (ActivityCount x is_axatek): beta={coef:.4f}  "
            f"CI=[{ci[0]:.4f}, {ci[1]:.4f}]  p={p_str(p_int)}",
            lines,
        )
        if p_int < ALPHA and coef < 0:
            log("  => Negative significant interaction: activity increase affects duration less in AXATEK.", lines)
        elif p_int < ALPHA and coef > 0:
            log("  => Positive significant interaction: activity increase affects duration more in AXATEK.", lines)
        else:
            log("  => Interaction not significant (or not negative): no sensitivity difference in regression.", lines)
    log(f"R-squared = {reg_model.rsquared:.4f}", lines)

    # ========== Summary ==========
    log("\n" + "=" * 60, lines)
    log("H5 SUMMARY FOR THESIS (Section 4.6)", lines)
    log("=" * 60, lines)
    log(
        f"CRM: r={crm['r']:.4f}, p {p_str(crm['p'])}. "
        f"AXATEK: r={ax['r']:.4f}, p {p_str(ax['p'])}. "
        f"Fisher z: z={z_stat:.4f}, p {p_str(fisher_p)}. "
        f"H5a0 {'rejected' if fisher_p < ALPHA else 'not rejected'}.",
        lines,
    )

    export_table_4_9(crm, ax, z_stat, fisher_p, reg_model, OUT_XLSX, lines)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"\nSaved to: {OUT}", lines)


if __name__ == "__main__":
    main()
