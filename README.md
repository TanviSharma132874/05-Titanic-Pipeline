# Titanic Survival Classification and Fare Regression Pipeline

**Live demo:** <!-- LIVE_DEMO -->https://05-titanic-pipeline-unqr-eight.vercel.app<!-- /LIVE_DEMO -->

## Problem
Predict whether a passenger on the Titanic survived (`survived`: 0 = did not survive, 1 = survived) using ticket and passenger details. A smaller second task predicts ticket `fare` to demonstrate regression residual plots.

## Dataset
- **Original source:** [Titanic: Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/c/titanic)
- **Download used by `train.py`:** `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv` (891 rows, 15 columns; saved locally to `data/titanic.csv`, which is ignored by Git)
- **Key findings from EDA:**
  - `38.4%` of passengers in this dataset survived (`342` survived, `549` did not survive).
  - Survival rate by sex: female `74%`, male `19%`.
  - Survival rate by class: 1st `63%`, 2nd `47%`, 3rd `24%`.
  - `age` has `177` missing values (median imputed). `deck` has `688` missing values and is not used.
  - `alive` repeats the target `survived`, so it is excluded to avoid data leakage.

## Approach
`Load -> EDA -> Split (80/20 stratified) -> Feature engineering -> Preprocessing -> GridSearchCV (5-fold) -> Evaluation -> Save best model -> Web & Streamlit apps`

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

## Limitations
- XGBoost had the highest cross-validation ROC-AUC (`0.888`) but scored lower than Logistic Regression on the test set (`0.801` vs `0.861`). This suggests the CV score was optimistic and the simpler model may generalise better.
- The test set is small (`179` passengers), so metric differences are uncertain. The model was **not** re-picked using test scores.
- In `images/05_residuals.png`, the spread of errors widens for higher predicted fares, with a few large errors on expensive tickets.
- Patterns come from historical 1912 Titanic records and are for learning, not real-world prediction.
- For Vercel deployment, `xgboost` + `scikit-learn` + `pandas` + `numpy` exceed Vercel's 250 MB serverless limit, so `web/` uses precomputed real predictions exported from `models/best_model.joblib` into `web/data/predictions.json`.

## Screenshots
Add screenshots of the deployed site here:
- Overview & Model Comparison
- Data Insights & Charts
- Interactive Survival Predictor
- Method & Limitations

## Folder structure
```text
05_Classification_Pipeline/
├── web/                       # Static HTML/CSS/JS site for Vercel
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   ├── data/
│   │   ├── summary.json       # Exported dataset & model summary
│   │   └── predictions.json   # 864 precomputed real XGBoost predictions
│   └── images/                # Charts copied from images/
├── vercel.json                # Serves web/ as a static site on Vercel
├── .vercelignore              # Excludes Python/Streamlit files from Vercel build
├── app.py                     # Streamlit app (for local use or Streamlit Cloud)
├── features.py                # Shared feature engineering
├── train.py                   # Training, evaluation, and plot script
├── requirements.txt           # Pinned Python dependencies (Python 3.10)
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
### Option 1: Static website (`web/`) — Vercel or local preview
```bash
python -m http.server 8000 --directory web
```
Then open `http://localhost:8000`.

To deploy on **Vercel**: import this repository; `vercel.json` and `.vercelignore` automatically serve `web/` without invoking the Python serverless runtime.

### Option 2: Streamlit app (Python 3.10)
```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model and regenerate charts and CSVs:
```bash
python train.py
```

## Tech stack
- **Frontend (Vercel):** HTML5, CSS3, Vanilla JavaScript
- **ML & Training:** Python 3.10, pandas, numpy, scikit-learn, xgboost, joblib, matplotlib, seaborn
- **Optional Local/Cloud UI:** Streamlit
