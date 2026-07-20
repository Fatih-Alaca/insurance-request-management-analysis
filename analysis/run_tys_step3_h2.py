"""Step 3: H2 - Logistic regression (multivariate AXATEK usage)."""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT = r"C:\Users\Hp\tys_step3_h2_results.txt"


def log(msg="", lines=None):
    print(msg)
    if lines is not None:
        lines.append(str(msg))


def get_is_axatek(df):
    for name in ("is_axatek", "Is_Axatek", "IsAxatek", "Is_Axatek"):
        if name in df.columns:
            col = df[name]
            if pd.api.types.is_numeric_dtype(col):
                return col.fillna(0).astype(int), name
            s = col.astype(str).str.upper()
            return s.isin(["1", "TRUE", "AXATEK"]).astype(int), name
    if "CrmRecordCreatingSource" in df.columns:
        s = df["CrmRecordCreatingSource"].astype(str).str.upper()
        return s.str.contains("AXATEK", na=False).astype(int), "CrmRecordCreatingSource"
    raise ValueError("No AXATEK column found.")


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    lines = []

    if not os.path.isfile(PATH):
        log("ERROR: File not found: " + PATH, lines)
        sys.exit(1)

    log("Loading data...", lines)
    df = pd.read_excel(PATH, engine="openpyxl")
    y, yname = get_is_axatek(df)

    region_col = pick_col(df, ("Region", "region"))
    dept_col = pick_col(df, ("Department Name", "Department", "department"))
    branch_col = pick_col(df, ("Branch", "branch"))
    rel_col = pick_col(df, ("RelationshipType", "Relationship Type", "Relationship"))
    req_col = pick_col(df, ("Request Type", "RequestType", "request_type"))
    period_col = pick_col(df, ("Period", "period", "PERIOD"))

    cols = {
        "region": region_col,
        "department": dept_col,
        "branch": branch_col,
        "relationship": rel_col,
        "request_type": req_col,
        "period": period_col,
    }

    missing = [k for k, v in cols.items() if v is None]
    if missing:
        log("ERROR: Missing columns: " + str(missing), lines)
        log("Available: " + str(list(df.columns)), lines)
        sys.exit(1)

    model_df = pd.DataFrame()
    for safe, orig in cols.items():
        model_df[safe] = df[orig]
    model_df["is_axatek"] = y.values
    model_df = model_df.dropna()

    for c in ("region", "department", "branch", "relationship", "request_type"):
        model_df[c] = model_df[c].astype("category")
    model_df["period"] = pd.to_numeric(model_df["period"], errors="coerce")
    model_df = model_df.dropna(subset=["period"])

    log(f"Rows for model: {len(model_df):,} | DV source: {yname}", lines)

    log("\n" + "=" * 60, lines)
    log("H2 - Logistic regression (full model)", lines)
    log("=" * 60, lines)

    formula = (
        "is_axatek ~ C(region) + C(branch) + C(department) + "
        "C(relationship) + C(request_type) + period"
    )
    log("Formula: " + formula, lines)

    try:
        model = smf.logit(formula, data=model_df).fit(disp=False, maxiter=200, method="lbfgs")
    except Exception:
        log("Retrying with Newton method...", lines)
        model = smf.logit(formula, data=model_df).fit(disp=False, maxiter=200, method="newton")

    log("\n" + model.summary().as_text(), lines)

    params = model.params
    conf = model.conf_int()
    conf.columns = ["CI_low", "CI_high"]
    or_table = pd.DataFrame({
        "OR": np.exp(params),
        "CI_low": np.exp(conf["CI_low"]),
        "CI_high": np.exp(conf["CI_high"]),
        "p": model.pvalues,
    }).sort_values("p")

    log("\n--- Significant predictors (p < .05) ---", lines)
    for idx, row in or_table[or_table["p"] < 0.05].iterrows():
        log(
            f"  {idx}: OR={row['OR']:.3f}  "
            f"[{row['CI_low']:.3f}, {row['CI_high']:.3f}]  p={row['p']:.2e}",
            lines,
        )

    log("\n--- H2 hypothesis focus ---", lines)
    region_terms = [i for i in model.pvalues.index if i.startswith("C(region)")]
    dept_terms = [i for i in model.pvalues.index if i.startswith("C(department)")]

    if region_terms:
        n_sig = sum(model.pvalues[t] < 0.05 for t in region_terms)
        log(
            f"H2a (region, controlled): {'SIGNIFICANT' if n_sig > 0 else 'NOT significant'} - "
            f"{n_sig} of {len(region_terms)} region dummies p<.05",
            lines,
        )

    if dept_terms:
        any_dept = any(model.pvalues[t] < 0.05 for t in dept_terms)
        log(
            f"H2b (department, controlled): {'SIGNIFICANT' if any_dept else 'NOT significant'} - "
            f"p={model.pvalues[dept_terms[0]]:.2e}",
            lines,
        )

    if "period" in model.pvalues.index:
        log(
            f"Period control: OR={np.exp(model.params['period']):.3f}  "
            f"p={model.pvalues['period']:.2e}",
            lines,
        )

    log(f"\nPseudo R-squared (McFadden): {model.prsquared:.4f}", lines)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"\nSaved to: {OUT}", lines)


if __name__ == "__main__":
    main()
