# Digital Transformation of Request Management in Insurance: CRM vs. AXATEK

**Statistical analysis of 330,000+ service requests comparing an email-based request channel (CRM) with a centralized request-management platform (AXATEK) at a major insurance company.**

Bachelor's thesis — Management Information Systems, Marmara University (2026). Data provided by AXA Turkiye, where I completed the study during my MIS & Analytics internship.

## Business Problem

Insurance operations teams handled customer and policy requests through two channels: a distributed, email-based CRM workflow and a newer centralized platform (AXATEK). Leadership needed evidence, not anecdotes, to answer:

1. Do different regions and departments prefer different channels?
2. Is adoption of the new platform growing — and at the same speed everywhere?
3. Are requests actually closed faster on the new platform?
4. Is the new platform more resilient to process complexity (message volume)?

## Data

- **~330,300 closed service requests** (November 2025 – April 2026)
- 10 geographic regions, 2 departments, 18 highest-volume request types (~80% of total volume)
- Variables: request source, region, department, branch, relationship type, request type, period, closure time (business minutes), activity count
- Top 1% outliers on closure time and activity count removed; passive agents excluded

> The raw dataset is proprietary and is **not** included in this repository for confidentiality reasons. All scripts are provided so the full pipeline is reproducible on equivalent data.

## Methods

| Hypothesis | Question | Method |
|---|---|---|
| H1 | Channel preference by segment | Chi-square test of independence + Cramer's V |
| H2 | Independent segment effects | Multivariate logistic regression (odds ratios, 95% CI) |
| H3 | Adoption trend over time by segment | Logistic regression with region x period and department x period interactions + likelihood-ratio tests |
| H4 | Closure time: CRM vs. AXATEK | Mann-Whitney U test + Cliff's delta, Bonferroni-adjusted |
| H5 | Process complexity sensitivity | Spearman correlation by channel + Fisher z comparison + OLS interaction model |

Because nearly everything is "significant" at n = 330K, **effect sizes are reported alongside p-values throughout** — a key methodological point of the study.

## Key Findings

- **The centralized platform closes requests faster:** median closure time of 89 minutes on AXATEK vs. 139 minutes on CRM (p < .001), though the rank-based effect size is small (Cliff's delta = 0.131).
- **Adoption more than doubled in six months** (27.5% → 59.0% of requests), but the rollout was highly non-uniform: regional adoption ranged from **8.0% to 82.4%**, and region x period interactions were significant (LR chi-square(9) = 8,827.9, p < .001) — evidence of region-specific diffusion rather than a single S-curve.
- **Regional differences survive multivariate control** (all nine region coefficients significant; OR from 0.04 to 2.71 vs. reference region; McFadden pseudo R-squared = 0.221), pointing to local rollout practices rather than request mix.
- **The new platform is less sensitive to message volume:** the activity-count/closure-time correlation is markedly stronger in CRM than in AXATEK (Fisher z comparison, p < .001), suggesting a structurally more robust process.

## Repository Structure

```
analysis/
  run_tys_step1_verify.py    # Data load + verification against Power BI figures
  run_tys_step2_h1.py        # H1: chi-square tests + Cramer's V
  run_tys_step3_h2.py        # H2: multivariate logistic regression
  run_tys_step4_h3.py        # H3: interaction models + LR tests
  run_tys_step5_h4.py        # H4: Mann-Whitney U + Cliff's delta
  run_tys_step6_h5.py        # H5: Spearman + Fisher z + OLS interaction
  export_table_4_6.py        # Export of results tables
plots/
  plot_dataset_overview.py   # Descriptive figures
  plot_h1_adoption.py
  plot_h2_logistic.py
  plot_h3_adoption_trend.py
  plot_h4_closure_time.py
  plot_h5_complexity.py
thesis.pdf                   # Full thesis text
```

## Tech Stack

Python (pandas, NumPy, statsmodels, SciPy, matplotlib), Excel source data, Power BI for cross-verification of descriptive statistics.

## How to Run

```bash
pip install -r requirements.txt
# Update the dataset path at the top of each script, then run the steps in order:
python analysis/run_tys_step1_verify.py
python analysis/run_tys_step2_h1.py
# ... etc.
```

## Author

**Fatih Sami Alaca** — MIS graduate, data & BI analyst.
[LinkedIn](https://www.linkedin.com/in/fatih-sami-alaca-bba448253/) | fatihsamialaca@gmail.com
