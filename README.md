# Australian Consumer Credit Default Risk Analysis

## Project Overview
Analyzed 307,511 loan applications to identify borrower characteristics associated with credit default risk. The analysis is framed within the context of rising interest rates in the Australian financial market (RBA cash rate hikes 2022–2025).

**Dataset:** Home Credit Default Risk (Kaggle) — international consumer lending data  
**Business Question:** Which borrower characteristics are most associated with default risk, and how should lenders adjust their credit assessment strategies?

---

## Tools & Technologies
- Python (pandas, matplotlib, seaborn, scikit-learn, XGBoost, SHAP)
- SQL
- Power BI (interactive dashboard)

---

## Project Structure

```
Australian_Mortgage_Default_Risk/
├── notebooks/
│   ├── 01_eda_cleaning.ipynb
│   ├── 02_analysis.ipynb
│   └── 03_model.ipynb
├── data/
│   └── application_train.csv
├── exports/
│   ├── application_train_cleaned.csv
│   ├── risk_segmented.csv
│   └── summary_*.csv
├── images/
│   ├── 01_overview.jpg
│   ├── 02_family_demographics.jpg
│   ├── 03_income_employment.jpg
│   └── 04_financial_leverage_risk.jpg
└── dashboard/
    └── Australian_Consumer_Credit_Default_Risk.pbix
```

---

## Key Findings

### Borrower Risk Factors
- **Age:** Borrowers aged 20–30 have the highest default rate (11.4%), compared to 4.9% for those aged 60–70
- **Employment:** Borrowers with less than 1 year of employment have an 11% default rate, dropping to 5.2% for those with 10+ years
- **Family:** Borrowers with 4+ children show a 12.8% default rate vs 7.7% for those with no children
- **Income type:** Working class borrowers have the highest default rate (9.6%); pensioners the lowest (5.4%)
- **Assets:** Borrowers with no assets show the highest default rate (9.0%); those with both car and property show 7.3%
- **Family status:** Civil marriage and single borrowers show ~10% default rate; widows show 5.8%

---

## Machine Learning Model

| Model | ROC-AUC |
|-------|---------|
| Logistic Regression (baseline) | 0.6633 |
| XGBoost | 0.6853 |
| Improvement | +2.20% |

**Top SHAP features:** YEARS_EMPLOYED, CREDIT_TO_GOODS, NAME_EDUCATION_TYPE, AGE_YEARS

---

## Risk Segmentation

| Segment | Count | Actual Default Rate | Avg Income | Avg Age |
|---------|-------|-------------------|------------|---------|
| Low Risk | 52,899 | 2% | $202,327 | 49 |
| Medium Risk | 144,780 | 5% | $165,561 | 46 |
| High Risk | 109,832 | 15% | $156,916 | 37 |

**Thresholds:** Low Risk < 30% predicted probability | Medium Risk 30–50% | High Risk > 50%

---

## Business Recommendations

**Low Risk**
- Fast-track approval process
- Offer competitive interest rates
- Eligible for higher loan amounts

**Medium Risk**
- Standard documentation required
- Consider requiring additional income verification
- Apply standard interest rates

**High Risk**
- Require additional financial documentation
- Request guarantor or collateral
- Reduce maximum loan amount
- Apply risk-adjusted (higher) interest rates
- Consider declining if DTI > 6x or monthly repayment > 40% of income

---

## Power BI Dashboard
Interactive 4-page dashboard with cross-page slicer filtering by risk segment:
- **Page 1:** Overview — KPI cards, risk distribution, default rate by age group
- **Page 2:** Family & Demographics — children, family status, asset ownership
- **Page 3:** Income & Employment — income type, age group, employment years
- **Page 4:** Financial Leverage & Risk Segmentation — DTI, annuity ratio, risk group summary

### Overview
![Overview](images/01_overview.jpg)

### Family & Demographics
![Family & Demographics](images/02_family_demographics.jpg)

### Income & Employment
![Income & Employment](images/03_income_employment.jpg)

### Financial Leverage & Risk Segmentation
![Financial Leverage](images/04_financial_leverage_risk.jpg)