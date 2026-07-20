"""Step 1: Load dataset and verify descriptive stats against Power BI."""
import os
import sys

PATH = r"C:\Users\Hp\OneDrive\Masaüstü\TYS Main Documents\TYS_dataset_outlier.xlsx"
OUT = r"C:\Users\Hp\tys_step1_results.txt"

if not os.path.isfile(PATH):
    print("ERROR: File not found:", PATH)
    sys.exit(1)

import pandas as pd
import numpy as np

lines = []

def log(msg=""):
    lines.append(str(msg))
    print(msg)

log("Loading Excel (may take 1-3 minutes)...")
df = pd.read_excel(PATH, engine="openpyxl")

log("=" * 60)
log("STEP 1: DATA VERIFICATION")
log("=" * 60)
log(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
log("\nColumns:")
for i, c in enumerate(df.columns, 1):
    log(f"  {i:2}. {c}")

log("\nNull counts:")
for c in df.columns:
    nnull = df[c].isnull().sum()
    if nnull > 0:
        log(f"  {c}: {nnull:,}")

# Detect AXATEK flag
is_ax = None
source = None
for name in ("is_axatek", "Is_Axatek", "IsAxatek", "Is_Axatek"):
    if name in df.columns:
        col = df[name]
        if pd.api.types.is_numeric_dtype(col):
            is_ax = col.fillna(0).astype(int) == 1
        else:
            is_ax = col.astype(str).str.upper().isin(["1", "TRUE", "AXATEK"])
        source = name
        break

if is_ax is None and "CrmRecordCreatingSource" in df.columns:
    is_ax = df["CrmRecordCreatingSource"].astype(str).str.upper().str.contains("AXATEK", na=False)
    source = "CrmRecordCreatingSource"

if is_ax is None:
    log("\nERROR: Could not find is_axatek or CrmRecordCreatingSource column.")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    sys.exit(1)

n = len(df)
n_ax = int(is_ax.sum())
n_crm = n - n_ax

log("\n--- POWER BI CHECK ---")
log(f"Total rows:        {n:,}   (expect ~330,300)")
log(f"Source column:     {source}")
log(f"CRM:               {n_crm:,}   ({100*n_crm/n:.2f}%)   (expect 52.95%)")
log(f"AXATEK:            {n_ax:,}   ({100*n_ax/n:.2f}%)   (expect 47.05%)")

def dur_stats(label, mask):
    col = "DuringTime" if "DuringTime" in df.columns else "During Time"
    if col not in df.columns:
        return
    s = pd.to_numeric(df.loc[mask, col], errors="coerce")
    log(f"  {label:6} mean={s.mean():.1f}  median={s.median():.1f}  (expect CRM med~139, AX med~89)")

def act_stats(label, mask):
    col = "ActivityCount" if "ActivityCount" in df.columns else "Activity Count"
    if col not in df.columns:
        return
    s = pd.to_numeric(df.loc[mask, col], errors="coerce")
    log(f"  {label:6} mean={s.mean():.2f}  median={s.median():.1f}  (expect CRM med~3, AX med~2)")

log("\nDuringTime:")
dur_stats("CRM", ~is_ax)
dur_stats("AXATEK", is_ax)

log("\nActivityCount:")
act_stats("CRM", ~is_ax)
act_stats("AXATEK", is_ax)

if "Region" in df.columns:
    log("\nAXATEK rate by Region:")
    for reg, g in df.groupby("Region", sort=True):
        m = is_ax.loc[g.index]
        log(f"  {reg}: n={len(g):,}  rate={100*m.mean():.1f}%")

period_col = next((c for c in ("Period", "period", "PERIOD") if c in df.columns), None)
if period_col:
    log(f"\nAXATEK rate by {period_col}:")
    for per, g in sorted(df.groupby(period_col), key=lambda x: x[0]):
        m = is_ax.loc[g.index]
        log(f"  Period {per}: n={len(g):,}  rate={100*m.mean():.1f}%")

for dim in ("Department Name", "Department", "Branch", "RelationshipType", "Relationship Type"):
    if dim not in df.columns:
        continue
    log(f"\nAXATEK rate by {dim}:")
    for val, g in df.groupby(dim):
        m = is_ax.loc[g.index]
        log(f"  {val}: rate={100*m.mean():.1f}%")

log("\n" + "=" * 60)
log("If numbers match Power BI, we proceed to H1 (chi-square).")
log("=" * 60)

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log(f"\nResults saved to: {OUT}")
