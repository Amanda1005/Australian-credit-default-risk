"""Build the Excel workbook that feeds the Credit Risk Power BI dashboard.

Retrains the XGBoost model from notebooks/03_model.ipynb with the same split
and settings but without gender (a protected attribute), then scores the held-out
20% test set only. Risk tiers are therefore measured on applicants the model
never saw in training.

Writes powerbi/credit_dashboard_data.xlsx. Run from the repo root:
    python3 powerbi/build_powerbi_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "exports" / "application_train_cleaned.csv"
OUT = ROOT / "powerbi" / "credit_dashboard_data.xlsx"

# CODE_GENDER is deliberately excluded: sex is a protected attribute and should
# not drive credit decisions. Otherwise identical to notebooks/03_model.ipynb.
FEATURES = [
    "AGE_YEARS", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "AMT_INCOME_TOTAL", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "YEARS_EMPLOYED",
    "DEBT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_GOODS",
    "AMT_CREDIT", "AMT_ANNUITY", "NAME_CONTRACT_TYPE", "REGION_RATING_CLIENT",
]
FEATURE_LABELS = {
    "AGE_YEARS": "Age", "CNT_CHILDREN": "Number of children",
    "CNT_FAM_MEMBERS": "Family size", "NAME_FAMILY_STATUS": "Family status",
    "NAME_HOUSING_TYPE": "Housing type", "FLAG_OWN_CAR": "Owns a car",
    "FLAG_OWN_REALTY": "Owns property", "AMT_INCOME_TOTAL": "Income",
    "NAME_INCOME_TYPE": "Income type", "NAME_EDUCATION_TYPE": "Education",
    "YEARS_EMPLOYED": "Years employed", "DEBT_TO_INCOME": "Debt to income",
    "ANNUITY_TO_INCOME": "Repayment to income", "CREDIT_TO_GOODS": "Loan to goods price",
    "AMT_CREDIT": "Loan amount", "AMT_ANNUITY": "Annual repayment",
    "NAME_CONTRACT_TYPE": "Contract type", "REGION_RATING_CLIENT": "Region rating",
}
TIERS = ["Low Risk", "Medium Risk", "High Risk"]

df = pd.read_csv(CLEAN, usecols=list(set(FEATURES + ["SK_ID_CURR", "TARGET"])))

# 1. Model (same preprocessing, split and parameters as 03_model.ipynb) ----------
model_df = df[FEATURES + ["TARGET"]].copy()
le = LabelEncoder()
for col in model_df.select_dtypes(include="object").columns:
    model_df[col] = le.fit_transform(model_df[col].fillna("Unknown"))
model_df = model_df.fillna(model_df.median())

X, y = model_df[FEATURES], model_df["TARGET"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
lr.fit(scaler.fit_transform(X_train), y_train)
lr_auc = roc_auc_score(y_test, lr.predict_proba(scaler.transform(X_test))[:, 1])

model = xgb.XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    random_state=42, eval_metric="auc", verbosity=0,
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
prob = model.predict_proba(X_test)[:, 1]
xgb_auc = roc_auc_score(y_test, prob)

# 2. Scored test set -------------------------------------------------------------
test = df.loc[X_test.index, ["SK_ID_CURR", "TARGET", "AGE_YEARS"]].copy()
test["Default Probability"] = prob.round(4)
test["Risk Tier"] = pd.cut(prob, bins=[0, 0.30, 0.50, 1.0], labels=TIERS).astype(str)
test["Tier Order"] = test["Risk Tier"].map({t: i for i, t in enumerate(TIERS, 1)})
test = test.rename(columns={"SK_ID_CURR": "Applicant ID", "TARGET": "Defaulted", "AGE_YEARS": "Age"})

# 3. Tier summary (test set) ----------------------------------------------------
tiers = (
    test.groupby(["Risk Tier", "Tier Order"])
    .agg(Applicants=("Defaulted", "size"), Defaults=("Defaulted", "sum"),
         **{"Avg Predicted Probability": ("Default Probability", "mean")})
    .reset_index()
    .sort_values("Tier Order")
)
tiers["Default Rate"] = (tiers["Defaults"] / tiers["Applicants"]).round(4)
tiers["Share of Applicants"] = (tiers["Applicants"] / tiers["Applicants"].sum()).round(4)
tiers["Share of Defaults"] = (tiers["Defaults"] / tiers["Defaults"].sum()).round(4)
tiers["Avg Predicted Probability"] = tiers["Avg Predicted Probability"].round(4)

# 4. Risk drivers (all applicants, descriptive) ----------------------------------
d = df.copy()
d["Age group"] = pd.cut(d["AGE_YEARS"], [20, 30, 40, 50, 60, 70],
                        labels=["20-30", "30-40", "40-50", "50-60", "60-70"], include_lowest=True)
d["Years employed"] = pd.cut(d["YEARS_EMPLOYED"], [-0.01, 1, 3, 5, 10, 100],
                             labels=["Under 1", "1-3", "3-5", "5-10", "10+"])
d["Children"] = d["CNT_CHILDREN"].clip(upper=4).map({0: "0", 1: "1", 2: "2", 3: "3", 4: "4+"})
d["Income type"] = d["NAME_INCOME_TYPE"]

rows = []
for driver in ["Age group", "Years employed", "Children", "Income type"]:
    g = d.groupby(driver, observed=True)["TARGET"].agg(["size", "mean"]).reset_index()
    g = g[g["size"] >= 1000]  # drop tiny groups (e.g. 13 students)
    if driver == "Income type":
        g = g.sort_values("mean", ascending=False)
    for order, r in enumerate(g.itertuples(index=False), 1):
        rows.append((driver, str(r[0]), order, int(r[1]), round(float(r[2]), 4)))
drivers = pd.DataFrame(rows, columns=["Driver", "Group", "Group Order", "Applicants", "Default Rate"])

# 5. SHAP importance (2,000 test applicants, as in the notebook) ------------------
sv = shap.TreeExplainer(model).shap_values(X_test[:2000])
shap_imp = (
    pd.DataFrame({"Feature": [FEATURE_LABELS[f] for f in FEATURES],
                  "Mean |SHAP|": np.abs(sv).mean(axis=0)})
    .sort_values("Mean |SHAP|", ascending=False)
    .head(10)
    .reset_index(drop=True)
)
shap_imp["Mean |SHAP|"] = shap_imp["Mean |SHAP|"].round(4)
shap_imp["Rank"] = range(1, len(shap_imp) + 1)

# 6. Model metrics and notes -----------------------------------------------------
high = tiers.set_index("Risk Tier").loc["High Risk"]
metrics = pd.DataFrame(
    [
        ("Applicants (all)", len(df)),
        ("Test applicants", len(test)),
        ("Overall default rate", round(float(y.mean()), 4)),
        ("Logistic regression ROC-AUC (test)", round(lr_auc, 4)),
        ("XGBoost ROC-AUC (test)", round(xgb_auc, 4)),
        ("High Risk share of applicants (test)", float(high["Share of Applicants"])),
        ("High Risk share of defaults (test)", float(high["Share of Defaults"])),
    ],
    columns=["Metric", "Value"],
)
notes = pd.DataFrame(
    [
        ("Source", "Home Credit Default Risk (Kaggle): 307,511 international consumer loan applications"),
        ("Framing", "Analysis framed for lenders in a rising-rate environment (e.g. RBA hikes 2022-2025); the data itself is not Australian"),
        ("Currency", "Amounts are in the dataset's local currency, not AUD"),
        ("Risk tiers", "Low < 30%, Medium 30-50%, High > 50% predicted probability; probabilities are inflated by class weighting, so tiers are relative ranks, not calibrated odds"),
        ("Gender", "CODE_GENDER is excluded from the model because sex is a protected attribute in credit decisions"),
        ("Test set", "Risk_Tiers and Test_Scored use only the 20% held-out test set (stratified, random_state=42)"),
        ("Drivers", "Risk_Drivers is descriptive: default rate by group across all applicants; groups under 1,000 applicants are left out"),
    ],
    columns=["Item", "Detail"],
)

with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    for sheet, frame in [
        ("Risk_Tiers", tiers), ("Test_Scored", test), ("Risk_Drivers", drivers),
        ("SHAP_Importance", shap_imp), ("Model_Metrics", metrics), ("Notes", notes),
    ]:
        frame.to_excel(xw, sheet_name=sheet, index=False)
        ws = xw.sheets[sheet]
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 70)
        ws.freeze_panes = "A2"

print(f"Wrote {OUT}")
print(tiers.to_string(index=False))
print(drivers.to_string(index=False))
print(shap_imp.to_string(index=False))
print(metrics.to_string(index=False))
