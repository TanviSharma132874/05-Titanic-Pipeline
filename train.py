"""Project 05: end-to-end ML pipeline on Titanic. Run: python train.py"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, mean_absolute_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import CATEGORICAL, NUMERIC, RAW, add_features

IMAGES, OUTPUTS, MODELS = Path("images"), Path("outputs"), Path("models")
for folder in (IMAGES, OUTPUTS, MODELS, Path("data")):
    folder.mkdir(exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(IMAGES / name, dpi=120)
    plt.close()


# 1. Load
path = Path("data/titanic.csv")
if not path.exists():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    pd.read_csv(url).to_csv(path, index=False)
df = pd.read_csv(path)

# 2. EDA
print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum()[lambda s: s > 0])
print("\nSurvival rate:", round(df["survived"].mean(), 3))
for col in ["sex", "pclass", "embarked"]:
    print("\n", df.groupby(col)["survived"].mean().round(3))

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
sns.countplot(data=df, x="survived", ax=axes[0, 0]).set_title("Target balance")
sns.barplot(data=df, x="sex", y="survived", ax=axes[0, 1]).set_title("Survival by sex")
sns.barplot(data=df, x="pclass", y="survived", ax=axes[1, 0]).set_title("Survival by class")
sns.histplot(data=df, x="age", hue="survived", bins=30, ax=axes[1, 1]).set_title("Age")
save("01_eda.png")
sns.heatmap(df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm")
save("02_correlation.png")

# 3. Split. 'alive' repeats the answer, so we keep only the RAW columns (no leakage)
X, y = df[RAW], df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 4. Preprocessing, fitted on training folds only
prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])

# 5. Models and hyperparameter tuning
candidates = {
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"model__C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
                      {"model__n_estimators": [200, 400], "model__max_depth": [4, 6, None],
                       "model__min_samples_leaf": [1, 3]}),
    "XGBoost": (XGBClassifier(random_state=42, eval_metric="logloss"),
                {"model__n_estimators": [100, 300], "model__max_depth": [2, 3, 4],
                 "model__learning_rate": [0.03, 0.1]}),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fitted, rows = {}, []
for name, (model, grid) in candidates.items():
    pipe = Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", prep), ("model", model)])
    search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    proba = search.predict_proba(X_test)[:, 1]
    fitted[name] = search.best_estimator_
    rows.append({"model": name, "cv_roc_auc": search.best_score_,
                 "test_roc_auc": roc_auc_score(y_test, proba),
                 "test_accuracy": accuracy_score(y_test, pred),
                 "test_f1": f1_score(y_test, pred)})
    print(f"\n{name} best settings: {search.best_params_}")

# 6. Evaluation. Pick the winner by CV score, never by test score
results = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
results.to_csv(OUTPUTS / "model_comparison.csv", index=False)
print("\n", results.round(3).to_string(index=False))
best_name = results.iloc[0]["model"]
best = fitted[best_name]
print("\nBest model:", best_name)
print(classification_report(y_test, best.predict(X_test)))

ax = plt.figure(figsize=(6, 5)).gca()
for name, model in fitted.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--")
save("03_roc_curves.png")
ConfusionMatrixDisplay.from_estimator(best, X_test, y_test,
                                      display_labels=["Died", "Survived"], cmap="Blues")
plt.title(best_name)
save("04_confusion_matrix.png")
joblib.dump(best, MODELS / "best_model.joblib")

# 7. Regression: predict the ticket fare (residual plots need a regression task)
reg_num, reg_cat = ["age", "sibsp", "parch"], ["pclass", "sex", "embarked"]
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    df[reg_num + reg_cat], df["fare"], test_size=0.2, random_state=42)
reg_prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), reg_num),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), reg_cat),
])
regressors = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
reg_rows = []
for ax, (name, model) in zip(axes, regressors.items()):
    # fares are very skewed, so train on log(fare)
    reg = TransformedTargetRegressor(Pipeline([("prep", reg_prep), ("model", model)]),
                                     func=np.log1p, inverse_func=np.expm1)
    reg.fit(Xr_train, yr_train)
    pred = reg.predict(Xr_test)
    reg_rows.append({"model": name, "mae": mean_absolute_error(yr_test, pred),
                     "r2": r2_score(yr_test, pred)})
    ax.scatter(pred, yr_test - pred, alpha=0.6)
    ax.axhline(0, color="red")
    ax.set(title=name, xlabel="Predicted fare", ylabel="Residual (actual - predicted)")
save("05_residuals.png")
reg_results = pd.DataFrame(reg_rows)
reg_results.to_csv(OUTPUTS / "regression_comparison.csv", index=False)
print("\nFare regression:\n", reg_results.round(3).to_string(index=False))
