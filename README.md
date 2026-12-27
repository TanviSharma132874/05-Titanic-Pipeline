# Titanic Survival Classification and Fare Regression Pipeline

**Live demo:** <!-- LIVE_DEMO -->Not deployed yet<!-- /LIVE_DEMO -->

## Problem
Predict whether a passenger on the Titanic survived (`survived`: 0 = did not survive, 1 = survived) using ticket and passenger details. A smaller second task predicts ticket `fare` to demonstrate regression residual plots.

## Dataset
- **Original source:** [Titanic: Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/c/titanic)
- **Download used by `train.py`:** `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv` (saved locally to `data/titanic.csv`, which is ignored by Git)
- **Key findings from EDA:**
  - `38.4%` of passengers in this dataset survived.
  - Survival rate by sex: female `74%`, male `19%`.
  - Survival rate by class: 1st `63%`, 2nd `47%`, 3rd `24%`.
  - `age` has `177` missing values (median imputed). `deck` has `688` missing values and is not used.
  - `alive` repeats the target `survived`, so it is excluded to avoid data leakage.

## Approach
`Load -> EDA -> Split (80/20 stratified) -> Feature engineering -> Preprocessing -> GridSearchCV (5-fold) -> Evaluation -> Save best model -> Streamlit app`

- **Raw features (7):** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`
- **Engineered features (4, shared via `features.py`):**
  - `family_size` = `sibsp + parch + 1`
  - `is_alone` = `1` if `family_size == 1` else `0`
  - `is_child` = `1` if `age < 16` else `0` (unknown age counts as not a child)
  - `fare_per_person` = `fare / family_size`
- **Preprocessing:** fitted inside training folds only (median imputation + `StandardScaler` for numeric features; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical features).
- **Model selection:** 3 classifiers (`Logistic Regression`, `Random Forest`, `XGBoost`) tuned with 5-fold stratified `GridSearchCV` using ROC-AUC. The winner is chosen by cross-validation score, not test score.
- **Fare regression:** `Linear Regression` and `Random Forest` trained on `log1p(fare)` with `TransformedTargetRegressor`.

## Results
### Classification (test set: 179 passengers)
| Model | CV ROC-AUC | Test ROC-AUC | Test Accuracy | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost (selected) | 0.888 | 0.801 | 0.788 | 0.708 |
| Random Forest | 0.881 | 0.836 | 0.816 | 0.740 |
| Logistic Regression | 0.856 | 0.861 | 0.821 | 0.750 |

Confusion matrix for the selected XGBoost model on the 179-passenger test set (`images/04_confusion_matrix.png`): `95` true negatives (Died), `15` false positives, `23` false negatives, and `46` true positives (Survived).

### Regression: predicting ticket fare
| Model | MAE | R² |
| --- | ---: | ---: |
| Linear Regression | 10.82 | 0.611 |
| Random Forest | 12.11 | 0.493 |

### Limitations
- XGBoost had the highest cross-validation ROC-AUC (`0.888`) but scored lower than Logistic Regression on the test set (`0.801` vs `0.861`). This suggests the CV score was optimistic and the simpler model may generalise better.
- The test set is small (`179` passengers), so metric differences are uncertain. The model was **not** re-picked using test scores.
- In `images/05_residuals.png`, the spread of errors widens for higher predicted fares, with a few large errors on expensive tickets.
- Patterns come from historical 1912 Titanic records and are for learning, not real-world prediction.

## Screenshots
Add screenshots of the Streamlit app here after capturing them:
- Overview tab
- Data insights tab
- Try it tab (with a sample prediction)
- About the method tab

## Folder structure
```text
05_Classification_Pipeline/
├── app.py                     # Streamlit web app (4 tabs)
├── features.py                # Shared feature engineering used by training and the app
├── train.py                   # End-to-end training, evaluation, and plot script
├── requirements.txt           # Pinned Python dependencies for deployment
├── .gitignore                 # Ignores data/, .venv/, __pycache__/ (keeps models/)
├── models/
│   └── best_model.joblib      # Saved XGBoost pipeline (~336 KB)
├── outputs/
│   ├── model_comparison.csv
│   └── regression_comparison.csv
└── images/
    ├── 01_eda.png
    ├── 02_correlation.png
    ├── 03_roc_curves.png
    ├── 04_confusion_matrix.png
    └── 05_residuals.png
```

## How to run
Use **Python 3.10** locally and when deploying to Streamlit Community Cloud.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model and regenerate charts and CSVs:
```bash
python train.py
```

## Tech stack
- Python 3.10
- pandas, numpy
- scikit-learn, xgboost, joblib
- matplotlib, seaborn
- Streamlit

## What I learned
- How to put feature engineering (`features.py`) and preprocessing inside a single scikit-learn `Pipeline` so training and the web app do the exact same steps.
- Why leaky columns like `alive` must be dropped before splitting the data.
- How to select a model using cross-validation instead of test scores, and why a simpler model (Logistic Regression) can still beat a tuned XGBoost model on a small test set.
- How to read ROC curves, confusion matrices, and residual plots to spot where predictions break down.
