# Australian Consumer Credit Default Risk Analysis

## Project Overview
Analysed 307,511 consumer loan applications to find which borrower characteristics are linked to default, then built a model that sorts applicants into low, medium and high-risk tiers. The analysis is framed for lenders facing rising interest rates, as in Australia during the RBA cash rate hikes of 2022–2025.

**Dataset:** Home Credit Default Risk (Kaggle). This is international consumer lending data, not Australian data, and amounts are in the dataset's local currency, not AUD.

**Business question:** Which borrowers are most likely to default, and how should lenders adjust their credit assessment?

---

## Tools & Technologies
- Python (pandas, matplotlib, seaborn, scikit-learn, XGBoost, SHAP)
- Power BI Desktop (two-page dashboard, DAX measures)

---

## Key Findings

### Risk tiers (held-out test set)
The model was scored on 61,503 applicants it never saw during training (a stratified 20% test set).

| Risk tier | Applicants | Share of applicants | Default rate | Share of defaults |
|-----------|-----------:|--------------------:|-------------:|------------------:|
| Low Risk | 9,606 | 15.6% | 3.0% | 5.9% |
| Medium Risk | 29,980 | 48.8% | 5.7% | 34.6% |
| High Risk | 21,917 | 35.6% | 13.5% | 59.5% |

- **The High Risk tier holds 36% of applicants but 60% of defaults.** Its default rate is 4.5 times the Low Risk tier's.
- Overall default rate on the test set: 8.1%.

### Borrower risk factors (all 307,511 applicants)
- **Age:** 20–30 year olds default at 11.4%, compared with 4.9% for 60–70 year olds.
- **Employment:** borrowers with under 1 year in their job default at 11.0%, falling to 5.2% after 10+ years.
- **Income type:** working borrowers have the highest default rate (9.6%), pensioners the lowest (5.4%).
- **Children:** 7.7% with no children, rising to 9.6% with three. (The 4+ group shows 12.8%, but it has only 555 applicants.)
- **Assets:** borrowers with no car and no property default at 9.0%, compared with 7.3% for those with both.
- **Family status:** civil marriage and single borrowers default at about 10%, widows at 5.8%.

---

## Machine Learning Model

| Model (test set, gender excluded) | ROC-AUC |
|-----------------------------------|--------:|
| Logistic regression (baseline) | 0.658 |
| XGBoost | 0.679 |

- **Gender is excluded.** Sex is a protected attribute and should not drive credit decisions, so `CODE_GENDER` is left out of the model.
- **Top SHAP drivers:** years employed, loan-to-goods-price ratio, education, loan amount and age.
- **Tier thresholds:** Low < 30% predicted probability, Medium 30–50%, High > 50%.
- **Reading the tiers:** class weighting inflates the predicted probabilities, so the tiers are relative rankings, not calibrated odds of default.

---

## Business Recommendations

**Low Risk (16% of applicants, 3.0% default)**
- Fast-track approval
- Offer competitive interest rates

**Medium Risk (49%, 5.7%)**
- Standard documentation
- Add income verification

**High Risk (36%, 13.5%)**
- Require extra financial documentation, a guarantor or collateral
- Lower the maximum loan amount or apply risk-adjusted pricing
- Reviewing this tier closely catches 60% of defaults

---

## Power BI Dashboard

**Page 1: Risk Tiers.** KPI cards, default rate by tier, share of applicants vs share of defaults, and how lenders could use the tiers.
![Risk Tiers](images/dashboard_risk_tiers.png)

**Page 2: Risk Drivers.** Default rate by age, years employed, income type and children, plus the top 10 model drivers from SHAP.
![Risk Drivers](images/dashboard_risk_drivers.png)

---

## Files
- `notebooks/01_eda_cleaning.ipynb`: data cleaning and EDA
- `notebooks/02_analysis.ipynb`: default rate by borrower group
- `notebooks/03_model.ipynb`: model exploration (logistic regression, XGBoost, SHAP). This earlier version includes gender and scores all rows; the final model is `powerbi/build_powerbi_data.py`.
- `powerbi/build_powerbi_data.py`: final model (gender excluded, held-out test set) and the dashboard data workbook. Run it from the repo root with `python3 powerbi/build_powerbi_data.py`.
- `powerbi/credit_dashboard_data.xlsx`: dashboard tables (risk tiers, scored test set, risk drivers, SHAP importance, model metrics, notes)
- `powerbi/credit_dashboard.pbix`: Power BI dashboard
- `powerbi/credit_dashboard.pdf`: PDF export of the dashboard
- `exports/`: summary tables and charts from the analysis notebooks
