"""Streamlit app for the Titanic Classification & Regression Pipeline.

Run: streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
OUTPUTS_DIR = BASE_DIR / "outputs"
IMAGES_DIR = BASE_DIR / "images"

MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
REGRESSION_COMPARISON_PATH = OUTPUTS_DIR / "regression_comparison.csv"

PORT_MAP = {
    "Southampton": "S",
    "Cherbourg": "C",
    "Queenstown": "Q",
}


st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Light styling for readable spacing on both desktop and mobile screens.
st.markdown(
    """
    <style>
        .block-container {
            max-width: 1050px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }
        .small-note {
            color: #6b7280;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None, f"Model file not found at `{path.relative_to(BASE_DIR)}`."
    try:
        return joblib.load(path), None
    except Exception as exc:
        return None, f"Could not load the saved model: {exc}"


@st.cache_data
def load_csv(path: Path):
    if not path.exists():
        return None, f"File not found at `{path.relative_to(BASE_DIR)}`."
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return None, f"Could not read `{path.name}`: {exc}"


def show_image(filename: str, caption: str):
    img_path = IMAGES_DIR / filename
    if not img_path.exists():
        st.warning(
            f"Chart image `images/{filename}` is missing. "
            "Run `python train.py` to generate it."
        )
        return
    st.image(str(img_path), caption=caption, use_container_width=True)


def explain_probability(chance: float) -> tuple[str, str]:
    """Return a short plain-English label and note for the survival chance."""
    if chance >= 0.70:
        return (
            "Higher chance of survival",
            "Based on patterns in the Titanic training data, passengers with similar "
            "details survived more often than not.",
        )
    if chance >= 0.45:
        return (
            "Uncertain / mixed chance",
            "The model is fairly split here. Small changes in class, age, or fare "
            "can tip the estimate either way.",
        )
    return (
        "Lower chance of survival",
        "Based on patterns in the Titanic training data, passengers with similar "
        "details were less likely to survive.",
    )


# Header
st.title("Titanic Survival Predictor")
st.write(
    "Explore the Titanic dataset, compare three classification models, "
    "and estimate a passenger's chance of survival."
)

tab_overview, tab_insights, tab_try, tab_about = st.tabs(
    ["Overview", "Data insights", "Try it", "About the method"]
)

# ---------------------------------------------------------------------------
# Tab 1: Overview
# ---------------------------------------------------------------------------
with tab_overview:
    st.subheader("What this project does")
    st.write(
        "This project builds an end-to-end machine learning pipeline on the "
        "Titanic passenger dataset. The main goal is to predict whether a "
        "passenger survived (`survived`: 0 = did not survive, 1 = survived). "
        "It also includes a smaller regression task that predicts ticket `fare` "
        "so we can look at residual plots."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall survival rate", "38.4%")
    col2.metric("Female survival", "74%")
    col3.metric("Male survival", "19%")
    col4.metric("Test set size", "179 passengers")

    st.markdown("---")
    st.subheader("Key survival patterns from the data")
    st.markdown(
        "- **Sex:** 74% of female passengers survived compared with 19% of male passengers.\n"
        "- **Passenger class:** 63% survived in 1st class, 47% in 2nd class, and 24% in 3rd class.\n"
        "- **Missing data:** `age` has 177 missing values (filled with the median). "
        "`deck` has 688 missing values and is not used."
    )

    st.markdown("---")
    st.subheader("Classification model comparison")
    model_df, model_err = load_csv(MODEL_COMPARISON_PATH)
    if model_err:
        st.warning(f"{model_err} Run `python train.py` to generate results.")
    else:
        display_df = model_df.copy()
        display_df = display_df.rename(
            columns={
                "model": "Model",
                "cv_roc_auc": "CV ROC-AUC",
                "test_roc_auc": "Test ROC-AUC",
                "test_accuracy": "Test Accuracy",
                "test_f1": "Test F1",
            }
        )
        st.dataframe(
            display_df.style.format(
                {
                    "CV ROC-AUC": "{:.3f}",
                    "Test ROC-AUC": "{:.3f}",
                    "Test Accuracy": "{:.3f}",
                    "Test F1": "{:.3f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            "**Why XGBoost is used in the app:** models were compared using 5-fold "
            "cross-validation ROC-AUC on the training split, and XGBoost had the "
            "highest CV score (`0.888`). On the held-out test set of 179 passengers, "
            "Logistic Regression scored higher (`0.861` vs `0.801`). This suggests "
            "the CV score for XGBoost was optimistic and the simpler model may "
            "generalise better, though the test set is small so the gap is uncertain. "
            "The model was **not** re-picked using test scores."
        )

# ---------------------------------------------------------------------------
# Tab 2: Data insights
# ---------------------------------------------------------------------------
with tab_insights:
    st.subheader("Exploratory data analysis")
    st.write(
        "These charts were generated during training (`train.py`) from the "
        "Titanic dataset."
    )

    show_image(
        "01_eda.png",
        "Target balance, survival rate by sex, survival rate by passenger class, "
        "and age distribution split by survival.",
    )
    st.markdown(
        "In plain words: more passengers died than survived, women and higher-class "
        "passengers survived at much higher rates, and young children had a higher "
        "share of survivors than young adults."
    )

    st.markdown("---")
    st.subheader("Correlations between numeric columns")
    show_image(
        "02_correlation.png",
        "Correlation heatmap for survived, pclass, age, sibsp, parch, and fare.",
    )
    st.markdown(
        "In plain words: higher `fare` has a positive link with survival (`0.26`), "
        "while higher `pclass` number (moving from 1st to 3rd class) has a negative "
        "link with survival (`-0.34`). `pclass` and `fare` are strongly related (`-0.55`)."
    )

    st.markdown("---")
    st.subheader("Model evaluation charts")
    c1, c2 = st.columns(2)
    with c1:
        show_image(
            "03_roc_curves.png",
            "ROC curves on the 179-passenger test set. Higher curves rank survivors "
            "above non-survivors better.",
        )
    with c2:
        show_image(
            "04_confusion_matrix.png",
            "Confusion matrix for the selected XGBoost model on the test set: "
            "95 correct 'Died', 46 correct 'Survived', 15 false alarms, and 23 missed survivors.",
        )

    st.markdown("---")
    st.subheader("Secondary task: predicting ticket fare (regression)")
    reg_df, reg_err = load_csv(REGRESSION_COMPARISON_PATH)
    if reg_err:
        st.warning(f"{reg_err} Run `python train.py` to generate regression results.")
    else:
        reg_display = reg_df.rename(
            columns={"model": "Model", "mae": "MAE (lower is better)", "r2": "R² (higher is better)"}
        )
        st.dataframe(
            reg_display.style.format(
                {"MAE (lower is better)": "{:.2f}", "R² (higher is better)": "{:.3f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    show_image(
        "05_residuals.png",
        "Residual plots (actual minus predicted fare) for Linear Regression and Random Forest.",
    )
    st.markdown(
        "A residual is **actual minus predicted**. On a good plot, points scatter "
        "randomly around the red line at zero. Here, the spread widens and a few "
        "very expensive tickets produce large errors."
    )

# ---------------------------------------------------------------------------
# Tab 3: Try it
# ---------------------------------------------------------------------------
with tab_try:
    st.subheader("Estimate a passenger's survival chance")
    st.write(
        "Enter passenger details below. The saved XGBoost pipeline applies the "
        "same feature engineering and preprocessing steps used during training."
    )

    model, load_err = load_model(MODEL_PATH)
    if load_err:
        st.error(
            f"{load_err}\n\n"
            "To fix this locally, run `python train.py` from the project folder "
            "to train and save `models/best_model.joblib`."
        )
    else:
        with st.form("predict_form"):
            col_left, col_right = st.columns(2)
            with col_left:
                pclass = st.selectbox(
                    "Passenger class",
                    options=[1, 2, 3],
                    index=2,
                    format_func=lambda x: {1: "1st class", 2: "2nd class", 3: "3rd class"}[x],
                    help="1st class is the highest ticket class; 3rd class is the lowest.",
                )
                sex = st.radio(
                    "Sex",
                    options=["female", "male"],
                    horizontal=True,
                )
                age = st.slider(
                    "Age (years)",
                    min_value=1,
                    max_value=80,
                    value=25,
                )
            with col_right:
                sibsp = st.number_input(
                    "Siblings / spouses aboard",
                    min_value=0,
                    max_value=8,
                    value=0,
                    step=1,
                )
                parch = st.number_input(
                    "Parents / children aboard",
                    min_value=0,
                    max_value=6,
                    value=0,
                    step=1,
                )
                fare = st.number_input(
                    "Ticket fare (British pounds, historical)",
                    min_value=0.0,
                    max_value=520.0,
                    value=15.0,
                    step=1.0,
                )
                port = st.selectbox(
                    "Port of embarkation",
                    options=list(PORT_MAP.keys()),
                )

            submitted = st.form_submit_button("Predict survival chance", type="primary")

        if submitted:
            errors = []
            if not (1 <= age <= 80):
                errors.append("Age must be between 1 and 80.")
            if not (0 <= sibsp <= 8) or not (0 <= parch <= 6):
                errors.append("Family counts must be within the allowed range.")
            if not (0.0 <= fare <= 520.0):
                errors.append("Fare must be between 0 and 520.")
            if port not in PORT_MAP:
                errors.append("Please choose a valid port of embarkation.")

            if errors:
                for msg in errors:
                    st.error(msg)
            else:
                try:
                    row = pd.DataFrame(
                        [
                            {
                                "pclass": pclass,
                                "sex": sex,
                                "age": age,
                                "sibsp": int(sibsp),
                                "parch": int(parch),
                                "fare": float(fare),
                                "embarked": PORT_MAP[port],
                            }
                        ]
                    )
                    chance = float(model.predict_proba(row)[0, 1])
                    label, explanation = explain_probability(chance)

                    st.markdown("---")
                    m1, m2 = st.columns([1, 2])
                    m1.metric("Estimated chance of survival", f"{chance:.0%}")
                    with m2:
                        st.markdown(f"**{label}**")
                        st.progress(chance)
                        st.write(explanation)

                    family_size = int(sibsp) + int(parch) + 1
                    fare_per_person = float(fare) / family_size
                    with st.expander("See the engineered features the model also computes"):
                        st.write(
                            {
                                "family_size": family_size,
                                "is_alone": int(family_size == 1),
                                "is_child (age < 16)": int(age < 16),
                                "fare_per_person": round(fare_per_person, 2),
                            }
                        )

                    st.caption(
                        "This is a statistical estimate learned from historical Titanic "
                        "records, not a certainty. Test set accuracy for the selected "
                        "XGBoost model is 78.8% (179 passengers)."
                    )
                except Exception as exc:
                    st.error(f"Prediction failed due to an unexpected error: {exc}")

# ---------------------------------------------------------------------------
# Tab 4: About the method
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("Pipeline overview")
    st.markdown(
        "1. **Load data:** reads `data/titanic.csv` (downloaded from seaborn's copy of "
        "the Titanic dataset if missing).\n"
        "2. **EDA:** prints summary stats and saves distribution and correlation plots.\n"
        "3. **Split:** 80% training / 20% test set, stratified on `survived` (`random_state=42`).\n"
        "4. **Feature engineering (`features.py`):** shared by both training and this app.\n"
        "5. **Preprocessing:** fitted inside the training folds only — median imputation + "
        "`StandardScaler` for numeric columns; most-frequent imputation + `OneHotEncoder` "
        "for categorical columns.\n"
        "6. **Tuning & selection:** `GridSearchCV` with 5-fold stratified cross-validation "
        "scoring on **ROC-AUC**. The model with the best CV score is saved to `models/best_model.joblib`.\n"
        "7. **Evaluation:** test-set ROC curves, confusion matrix, and a separate fare "
        "regression comparison trained on `log1p(fare)`."
    )

    st.subheader("Features used")
    st.markdown(
        "- **Raw inputs (7):** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`.\n"
        "- **Engineered features (4):** `family_size` (`sibsp + parch + 1`), "
        "`is_alone` (`family_size == 1`), `is_child` (`age < 16`, unknown age treated as not a child), "
        "`fare_per_person` (`fare / family_size`).\n"
        "- **Excluded column (data leakage):** `alive` repeats the `survived` target, so it is dropped. "
        "`deck` is also unused because it has 688 missing values."
    )

    st.subheader("Limitations")
    st.markdown(
        "- **Small dataset:** the test set has only 179 passengers, so small metric gaps are uncertain.\n"
        "- **CV vs test gap:** XGBoost won on CV ROC-AUC (`0.888`) but scored lower than "
        "Logistic Regression on the test set (`0.801` vs `0.861`).\n"
        "- **Historical data:** survival patterns reflect the 1912 Titanic disaster and should "
        "not be generalized to other situations.\n"
        "- **Unknown age rule:** in `features.py`, missing `age` is treated as not a child "
        "before median imputation."
    )

    st.subheader("Key terms in plain words")
    st.markdown(
        "- **Cross-validation:** train and validate on 5 different splits of the training data.\n"
        "- **Hyperparameter:** a setting chosen before training, such as tree depth.\n"
        "- **ROC-AUC:** how well the model ranks survivors above non-survivors "
        "(`0.5` = random guess, `1.0` = perfect).\n"
        "- **Confusion matrix:** counts of correct and wrong predictions for each class.\n"
        "- **Residual:** actual value minus predicted value."
    )
