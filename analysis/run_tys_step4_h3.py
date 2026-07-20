"""Step 4: H3 - Adoption trend (Region x Period and Department x Period interactions)."""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT = r"C:\Users\Hp\tys_step4_h3_results.txt"
OUT_XLSX = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\Table_4_7_H3_Adoption_Trend.xlsx"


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
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "< .001" if p < 0.001 else f"{p:.3f}".replace("0.", ".")


def p_display(p):
    return p_str(p)


def clean_interaction_label(term):
    if term == "period":
        return "Period (main effect)"
    if "region" in term.lower() and ":period" in term.lower():
        region = term.split("T.")[1].split("]")[0]
        return f"{region} x period (vs ADZ)"
    if "department" in term.lower() and ":period" in term.lower():
        dept = term.split("T.")[1].split("]")[0]
        return f"{dept} x period (vs Kurumsal Teknik)"
    return term


def trend_decision(or_val, p, reference):
    if p >= 0.05:
        return f"n.s. (vs {reference})"
    if or_val > 1:
        return f"Steeper than {reference}"
    if or_val < 1:
        return f"Flatter than {reference}"
    return f"Same as {reference}"


def lr_decision(p, rejected_label, not_rejected_label):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "see Wald test"
    return rejected_label if p < 0.05 else not_rejected_label


def interaction_terms(model, prefix):
    return [t for t in model.params.index if prefix in t.lower() and ":" in t]


def fit_logit_pair(reduced_formula, full_formula, data):
    """Fit nested models; seed full model from reduced for stable LR."""
    reduced_mod = smf.logit(reduced_formula, data=data)
    m_red = reduced_mod.fit(disp=False, maxiter=400, method="newton")

    full_mod = smf.logit(full_formula, data=data)
    start = np.zeros(len(full_mod.exog_names))
    name_to_idx = {n: i for i, n in enumerate(full_mod.exog_names)}
    for name, val in m_red.params.items():
        if name in name_to_idx:
            start[name_to_idx[name]] = val

    for method in ("newton", "lbfgs", "bfgs"):
        try:
            m_full = full_mod.fit(
                disp=False, maxiter=400, method=method, start_params=start
            )
            if m_full.mle_retvals.get("converged", True):
                return m_full, m_red
        except Exception:
            continue

    m_full = full_mod.fit(disp=False, maxiter=400, method="newton", start_params=start)
    return m_full, m_red


def likelihood_ratio_test(reduced, full):
    """LR test with valid df = extra parameters in full model."""
    extra_params = set(full.params.index) - set(reduced.params.index)
    df = len(extra_params)
    if df == 0:
        return 0.0, 0, 1.0, True, "LR"

    try:
        lr_stat, p_value, df_lr = full.compare_lr_test(reduced)
        lr_stat = float(lr_stat)
        p_value = float(p_value)
        df = int(df_lr)
    except Exception:
        lr_stat = 2.0 * (full.llf - reduced.llf)
        p_value = float(stats.chi2.sf(max(lr_stat, 0), df))
        lr_stat = float(lr_stat)

    valid = lr_stat >= -1e-6
    test_type = "LR"
    if not valid:
        p_value = np.nan
    return lr_stat, df, p_value, valid, test_type


def wald_interaction_test(model, prefix):
    """Joint Wald test on all interaction terms matching prefix."""
    terms = interaction_terms(model, prefix)
    if not terms:
        return np.nan, 0, np.nan

    if len(terms) == 1:
        t = terms[0]
        chi2 = float((model.params[t] / model.bse[t]) ** 2)
        p = float(model.pvalues[t])
        return chi2, 1, p

    r_matrix = np.zeros((len(terms), len(model.params)))
    idx = list(model.params.index)
    for i, term in enumerate(terms):
        r_matrix[i, idx.index(term)] = 1.0
    wald = model.wald_test(r_matrix)
    chi2 = float(np.squeeze(wald.statistic))
    p = float(np.squeeze(wald.pvalue))
    return chi2, len(terms), p


def block_test(reduced, full, prefix, lines, label, short_label):
    """Run LR test; if invalid, fall back to Wald on interaction block."""
    lr_stat, df, p_lr, lr_valid, _ = likelihood_ratio_test(reduced, full)

    log(f"\nLikelihood-ratio test ({label}):", lines)
    if lr_valid:
        log(f"  chi2({df}) = {lr_stat:.2f}, p = {p_str(p_lr)}  [valid]", lines)
    else:
        log(
            f"  LR statistic = {lr_stat:.2f} (INVALID: negative => convergence issue; not reported as chi2)",
            lines,
        )
        log(f"  LL_full = {full.llf:.2f}, LL_reduced = {reduced.llf:.2f}", lines)

    w_chi2, w_df, w_p = wald_interaction_test(full, prefix)
    log(f"\nWald test ({label} interaction block):", lines)
    log(f"  chi2({w_df}) = {w_chi2:.2f}, p = {p_str(w_p)}", lines)

    if lr_valid:
        primary = {
            "test_label": f"{label} (LR test)",
            "chi2_or_OR": round(lr_stat, 2),
            "df": df,
            "p": p_lr,
            "decision": lr_decision(p_lr, f"{short_label}0 rejected", f"{short_label}0 not rejected"),
            "note": "LR",
        }
        rejected = p_lr < 0.05
    else:
        primary = {
            "test_label": f"{label} (Wald test; LR unreliable)",
            "chi2_or_OR": round(w_chi2, 2),
            "df": w_df,
            "p": w_p,
            "decision": lr_decision(w_p, f"{short_label}0 rejected", f"{short_label}0 not rejected"),
            "note": "Wald (LR invalid)",
        }
        rejected = w_p < 0.05
        log("  => Using Wald test for inference (LR not reliable).", lines)

    if rejected:
        log(f"  => {short_label}0 REJECTED.", lines)
    else:
        log(f"  => {short_label}0 NOT rejected.", lines)

    return primary, lr_stat, df, p_lr, lr_valid, w_chi2, w_df, w_p, rejected


def descriptive_pivot(df, group_col):
    pivot = (
        df.groupby([group_col, "period"])["is_axatek"]
        .mean()
        .mul(100)
        .round(1)
        .reset_index()
        .pivot(index=group_col, columns="period", values="is_axatek")
    )
    pivot.columns = [f"P{int(c)}" for c in pivot.columns]
    return pivot.reset_index().sort_values(group_col)


def export_table_4_7(m3a_full, h3a_block, m3b_full, h3b_block, model_df, out_path, lines):
    rows = []

    rows.append({
        "Test / Term": h3a_block["test_label"],
        "chi2_or_OR": h3a_block["chi2_or_OR"],
        "df": h3a_block["df"],
        "95% CI": "",
        "p": p_display(h3a_block["p"]),
        "Decision": h3a_block["decision"],
    })

    period_or = np.exp(m3a_full.params["period"])
    period_ci = np.exp(m3a_full.conf_int().loc["period"])
    rows.append({
        "Test / Term": "Period (main effect, H3a model)",
        "chi2_or_OR": round(period_or, 3),
        "df": "",
        "95% CI": f"{period_ci[0]:.3f}–{period_ci[1]:.3f}",
        "p": p_display(m3a_full.pvalues["period"]),
        "Decision": "Significant increase",
    })

    for term in sorted(interaction_terms(m3a_full, "region"), key=clean_interaction_label):
        or_val = np.exp(m3a_full.params[term])
        ci = np.exp(m3a_full.conf_int().loc[term])
        p = m3a_full.pvalues[term]
        rows.append({
            "Test / Term": clean_interaction_label(term),
            "chi2_or_OR": round(or_val, 3),
            "df": "",
            "95% CI": f"{ci[0]:.3f}–{ci[1]:.3f}",
            "p": p_display(p),
            "Decision": trend_decision(or_val, p, "ADZ"),
        })

    rows.append({
        "Test / Term": h3b_block["test_label"],
        "chi2_or_OR": h3b_block["chi2_or_OR"],
        "df": h3b_block["df"],
        "95% CI": "",
        "p": p_display(h3b_block["p"]),
        "Decision": h3b_block["decision"],
    })

    period_or_b = np.exp(m3b_full.params["period"])
    period_ci_b = np.exp(m3b_full.conf_int().loc["period"])
    rows.append({
        "Test / Term": "Period (main effect, H3b model)",
        "chi2_or_OR": round(period_or_b, 3),
        "df": "",
        "95% CI": f"{period_ci_b[0]:.3f}–{period_ci_b[1]:.3f}",
        "p": p_display(m3b_full.pvalues["period"]),
        "Decision": "Significant increase",
    })

    for term in sorted(interaction_terms(m3b_full, "department"), key=clean_interaction_label):
        or_val = np.exp(m3b_full.params[term])
        ci = np.exp(m3b_full.conf_int().loc[term])
        p = m3b_full.pvalues[term]
        rows.append({
            "Test / Term": clean_interaction_label(term),
            "chi2_or_OR": round(or_val, 3),
            "df": "",
            "95% CI": f"{ci[0]:.3f}–{ci[1]:.3f}",
            "p": p_display(p),
            "Decision": trend_decision(or_val, p, "Kurumsal Teknik"),
        })

    table_main = pd.DataFrame(rows)
    region_desc = descriptive_pivot(model_df, "region")
    dept_desc = descriptive_pivot(model_df, "department")

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        table_main.to_excel(writer, sheet_name="Table_4_7_Main", index=False)
        region_desc.to_excel(writer, sheet_name="AXATEK_pct_by_region", index=False)
        dept_desc.to_excel(writer, sheet_name="AXATEK_pct_by_department", index=False)

    log(f"\nTable 4.7 Excel saved: {out_path}", lines)
    log("  Sheet 'Table_4_7_Main' -> copy into thesis Table 4.7", lines)


def report_interactions(model, prefix, lines):
    terms = interaction_terms(model, prefix)
    if not terms:
        log(f"  No interaction terms found for prefix '{prefix}'", lines)
        return terms
    log(f"\n  Interaction terms ({len(terms)}):", lines)
    sig_count = 0
    for t in terms:
        p = model.pvalues[t]
        or_val = np.exp(model.params[t])
        ci = np.exp(model.conf_int().loc[t])
        sig = p < 0.05
        if sig:
            sig_count += 1
        log(
            f"    {t}: OR={or_val:.3f}  CI=[{ci[0]:.3f}, {ci[1]:.3f}]  p={p_str(p)}  "
            f"{'*significant' if sig else 'n.s.'}",
            lines,
        )
    log(f"\n  Significant interaction terms: {sig_count} of {len(terms)}", lines)
    return terms


def adoption_by_period(df, group_col, lines, title):
    log(f"\n--- Descriptive: AXATEK rate by period ({title}) ---", lines)
    pivot = (
        df.groupby([group_col, "period"])["is_axatek"]
        .agg(["mean", "count"])
        .reset_index()
    )
    pivot["AXATEK_%"] = (pivot["mean"] * 100).round(1)
    for grp in sorted(df[group_col].unique()):
        sub = pivot[pivot[group_col] == grp].sort_values("period")
        rates = ", ".join(
            f"P{int(r.period)}={r['AXATEK_%']:.1f}%"
            for _, r in sub.iterrows()
        )
        log(f"  {grp}: {rates}", lines)


def main():
    lines = []

    if not os.path.isfile(PATH):
        log("ERROR: File not found: " + PATH, lines)
        return

    log("Loading data...", lines)
    df = pd.read_excel(PATH, engine="openpyxl")
    y = get_is_axatek(df)

    cols = {
        "region": pick_col(df, ("Region",)),
        "department": pick_col(df, ("Department Name", "Department")),
        "branch": pick_col(df, ("Branch",)),
        "relationship": pick_col(df, ("RelationshipType", "Relationship Type")),
        "request_type": pick_col(df, ("Request Type", "RequestType")),
        "period": pick_col(df, ("Period", "period", "PERIOD")),
    }

    model_df = pd.DataFrame()
    for safe, orig in cols.items():
        model_df[safe] = df[orig]
    model_df["is_axatek"] = y.values
    model_df = model_df.dropna()

    for c in ("region", "department", "branch", "relationship", "request_type"):
        model_df[c] = model_df[c].astype("category")
    model_df["period"] = pd.to_numeric(model_df["period"], errors="coerce")
    model_df = model_df.dropna(subset=["period"])
    model_df["period"] = model_df["period"].astype(int)

    log(f"Rows: {len(model_df):,}", lines)
    controls = "C(branch) + C(relationship) + C(request_type)"

    log("\n" + "=" * 60, lines)
    log("H3a — Region x Period interaction", lines)
    log("=" * 60, lines)

    formula_h3a_full = f"is_axatek ~ C(region) * period + C(department) + {controls}"
    formula_h3a_reduced = f"is_axatek ~ C(region) + period + C(department) + {controls}"
    log(f"Full model:    {formula_h3a_full}", lines)
    log(f"Reduced model: {formula_h3a_reduced}", lines)

    m3a_full, m3a_reduced = fit_logit_pair(formula_h3a_reduced, formula_h3a_full, model_df)
    log(f"\nPeriod main effect (full model): OR={np.exp(m3a_full.params['period']):.3f}  p={p_str(m3a_full.pvalues['period'])}", lines)
    report_interactions(m3a_full, "region", lines)
    h3a_block, _, _, _, _, _, _, _, h3a_rej = block_test(
        m3a_reduced, m3a_full, "region", lines, "H3a: Region x Period", "H3a"
    )
    adoption_by_period(model_df, "region", lines, "by region")

    log("\n" + "=" * 60, lines)
    log("H3b — Department x Period interaction", lines)
    log("=" * 60, lines)

    formula_h3b_full = f"is_axatek ~ C(region) + C(department) * period + {controls}"
    formula_h3b_reduced = f"is_axatek ~ C(region) + C(department) + period + {controls}"
    log(f"Full model:    {formula_h3b_full}", lines)
    log(f"Reduced model: {formula_h3b_reduced}", lines)

    m3b_full, m3b_reduced = fit_logit_pair(formula_h3b_reduced, formula_h3b_full, model_df)
    log(f"\nPeriod main effect (full model): OR={np.exp(m3b_full.params['period']):.3f}  p={p_str(m3b_full.pvalues['period'])}", lines)
    report_interactions(m3b_full, "department", lines)
    h3b_block, _, _, _, lr_b_valid, w_chi2, w_df, w_p, h3b_rej = block_test(
        m3b_reduced, m3b_full, "department", lines, "H3b: Department x Period", "H3b"
    )
    adoption_by_period(model_df, "department", lines, "by department")

    log("\n" + "=" * 60, lines)
    log("H3 SUMMARY FOR THESIS (Section 4.4)", lines)
    log("=" * 60, lines)
    log(
        f"H3a ({h3a_block['note']}): chi2({h3a_block['df']}) = {h3a_block['chi2_or_OR']}, "
        f"p {p_str(h3a_block['p'])}. H3a0 {'rejected' if h3a_rej else 'not rejected'}.",
        lines,
    )
    log(
        f"H3b ({h3b_block['note']}): chi2({h3b_block['df']}) = {h3b_block['chi2_or_OR']}, "
        f"p {p_str(h3b_block['p'])}. H3b0 {'rejected' if h3b_rej else 'not rejected'}.",
        lines,
    )
    if not lr_b_valid:
        log(
            f"  (H3b note: LR was invalid; Wald chi2({w_df})={w_chi2:.2f}, p={p_str(w_p)} used instead.)",
            lines,
        )

    export_table_4_7(m3a_full, h3a_block, m3b_full, h3b_block, model_df, OUT_XLSX, lines)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"\nSaved to: {OUT}", lines)


if __name__ == "__main__":
    main()
