"""Streamlit app for the Titanic Classification & Regression Pipeline.

Uses a responsive HTML/CSS/JS visual layer on top of Streamlit, while keeping
the exact saved ML pipeline (models/best_model.joblib) and shared features.py.

Run: streamlit run app.py
"""
from html import escape
from pathlib import Path
import sys
import warnings

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
# Ensure features.py is always importable when unpickling best_model.joblib,
# regardless of the working directory used by Streamlit Cloud or local CLI.
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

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

# Responsive HTML/CSS theme (works cleanly on desktop and mobile, light/dark friendly).
st.markdown(
    """
    <style>
        .block-container {
            max-width: 1080px;
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0d9488 100%);
            color: #f8fafc;
            border-radius: 16px;
            padding: 1.6rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16);
        }
        .hero-eyebrow {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #99f6e4;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }
        .hero-title {
            font-size: 1.85rem;
            line-height: 1.2;
            font-weight: 700;
            margin: 0 0 0.5rem 0;
            color: #ffffff;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            line-height: 1.5;
            color: #e2e8f0;
            margin: 0;
            max-width: 720px;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 1rem 0 1.25rem 0;
        }
        .kpi-card {
            background: rgba(148, 163, 184, 0.10);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #64748b;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-note {
            font-size: 0.82rem;
            color: #64748b;
            margin-top: 0.2rem;
        }
        .info-panel {
            background: rgba(14, 165, 233, 0.08);
            border-left: 4px solid #0284c7;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin: 0.75rem 0 1rem 0;
            font-size: 0.94rem;
            line-height: 1.5;
        }
        .section-card {
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.5rem 0 0.75rem 0;
        }
        .pill {
            display: inline-block;
            background: rgba(13, 148, 136, 0.12);
            border: 1px solid rgba(13, 148, 136, 0.30);
            color: #0f766e;
            border-radius: 999px;
            padding: 0.22rem 0.7rem;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .pipeline-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1rem 0;
        }
        .step-box {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            font-size: 0.88rem;
            line-height: 1.45;
        }
        .step-num {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            color: #0f766e;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.2rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            flex-wrap: wrap;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 0.95rem;
            font-weight: 600;
        }
        @media (max-width: 768px) {
            .hero-card {
                padding: 1.2rem 1.1rem;
            }
            .hero-title {
                font-size: 1.45rem;
            }
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .kpi-value {
                font-size: 1.3rem;
            }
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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = joblib.load(path)
        return model, None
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
    st.image(str(img_path), caption=caption, width="stretch")


def explain_probability(chance: float) -> tuple[str, str, str]:
    """Return (label, plain-English note, accent hex color) for survival chance."""
    if chance >= 0.70:
        return (
            "Higher chance of survival",
            "Based on patterns in the Titanic training data, passengers with similar "
            "details survived more often than not.",
            "#0d9488",
        )
    if chance >= 0.45:
        return (
            "Uncertain / mixed chance",
            "The model is fairly split here. Small changes in class, age, or fare "
            "can tip the estimate either way.",
            "#d97706",
        )
    return (
        "Lower chance of survival",
        "Based on patterns in the Titanic training data, passengers with similar "
        "details were less likely to survive.",
        "#dc2626",
    )


def render_prediction_card(chance: float, label: str, explanation: str, accent: str):
    """Self-contained HTML/CSS/JS animated survival gauge card (no external CDN)."""
    pct_target = round(chance * 100, 1)
    safe_label = escape(label)
    safe_note = escape(explanation)
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
        body {{ margin: 0; padding: 4px 2px; background: transparent; }}
        .card {{
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 18px;
          background: #f8fafc;
          border: 1px solid #cbd5e1;
          border-left: 6px solid {accent};
          border-radius: 14px;
          padding: 16px 20px;
          color: #0f172a;
        }}
        .gauge-wrap {{
          position: relative;
          width: 112px;
          height: 112px;
          flex: 0 0 112px;
        }}
        .gauge-text {{
          position: absolute;
          inset: 0;
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 1.45rem;
          font-weight: 800;
          color: {accent};
        }}
        .details {{
          flex: 1 1 220px;
          min-width: 200px;
        }}
        .badge {{
          display: inline-block;
          background: {accent}1a;
          color: {accent};
          font-size: 0.78rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.04em;
          padding: 4px 10px;
          border-radius: 999px;
          margin-bottom: 8px;
        }}
        .note {{
          margin: 0 0 10px 0;
          font-size: 0.94rem;
          line-height: 1.45;
          color: #334155;
        }}
        .bar-track {{
          width: 100%;
          height: 10px;
          background: #e2e8f0;
          border-radius: 999px;
          overflow: hidden;
        }}
        .bar-fill {{
          width: 0%;
          height: 100%;
          background: {accent};
          border-radius: 999px;
          transition: width 0.75s cubic-bezier(0.22, 1, 0.36, 1);
        }}
      </style>
    </head>
    <body>
      <div class="card">
        <div class="gauge-wrap">
          <svg width="112" height="112" viewBox="0 0 112 112">
            <circle cx="56" cy="56" r="46" fill="none" stroke="#e2e8f0" stroke-width="11"></circle>
            <circle id="arc" cx="56" cy="56" r="46" fill="none" stroke="{accent}" stroke-width="11"
                    stroke-linecap="round" transform="rotate(-90 56 56)"
                    stroke-dasharray="289.03" stroke-dashoffset="289.03"></circle>
          </svg>
          <div id="pct" class="gauge-text">0%</div>
        </div>
        <div class="details">
          <div class="badge">{safe_label}</div>
          <p class="note">{safe_note}</p>
          <div class="bar-track"><div id="bar" class="bar-fill"></div></div>
        </div>
      </div>
      <script>
        (function() {{
          const target = {pct_target};
          const circumference = 2 * Math.PI * 46;
          const arc = document.getElementById("arc");
          const bar = document.getElementById("bar");
          const pctEl = document.getElementById("pct");

          requestAnimationFrame(() => {{
            bar.style.width = target + "%";
            arc.style.transition = "stroke-dashoffset 0.75s cubic-bezier(0.22, 1, 0.36, 1)";
            arc.style.strokeDashoffset = (circumference * (1 - target / 100)).toFixed(2);
          }});

          const duration = 650;
          const start = performance.now();
          function tick(now) {{
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            pctEl.textContent = Math.round(target * eased) + "%";
            if (progress < 1) requestAnimationFrame(tick);
          }}
          requestAnimationFrame(tick);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=162, scrolling=False)


# Hero Banner (HTML + CSS)
st.markdown(
    """
    <div class="hero-card">
      <div class="hero-eyebrow">End-to-End ML Pipeline &bull; Titanic Dataset</div>
      <h1 class="hero-title">Titanic Survival Predictor</h1>
      <p class="hero-subtitle">
        Explore historical Titanic passenger patterns, compare three tuned classification
        models plus a ticket-fare regression check, and estimate a passenger's survival chance.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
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

    st.markdown(
        """
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Overall Survival</div>
            <div class="kpi-value">38.4%</div>
            <div class="kpi-note">Across dataset</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Female Survival</div>
            <div class="kpi-value">74%</div>
            <div class="kpi-note">vs 19% male</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">1st Class Survival</div>
            <div class="kpi-value">63%</div>
            <div class="kpi-note">2nd: 47% &bull; 3rd: 24%</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Test Set Size</div>
            <div class="kpi-value">179</div>
            <div class="kpi-note">20% stratified split</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-card">
          <strong>Key survival patterns from the data</strong>
          <ul>
            <li><strong>Sex:</strong> 74% of female passengers survived compared with 19% of male passengers.</li>
            <li><strong>Passenger class:</strong> 63% survived in 1st class, 47% in 2nd class, and 24% in 3rd class.</li>
            <li><strong>Missing data:</strong> <code>age</code> has 177 missing values (filled with the median). <code>deck</code> has 688 missing values and is not used.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Classification model comparison")
    model_df, model_err = load_csv(MODEL_COMPARISON_PATH)
    if model_err:
        st.warning(f"{model_err} Run `python train.py` to generate results.")
    else:
        display_df = model_df.rename(
            columns={
                "model": "Model",
                "cv_roc_auc": "CV ROC-AUC",
                "test_roc_auc": "Test ROC-AUC",
                "test_accuracy": "Test Accuracy",
                "test_f1": "Test F1",
            }
        )
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "CV ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                "Test ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                "Test Accuracy": st.column_config.NumberColumn(format="%.3f"),
                "Test F1": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.markdown(
            """
            <div class="info-panel">
              <strong>Why XGBoost is used in the app:</strong> models were compared using 5-fold
              cross-validation ROC-AUC on the training split, and XGBoost had the highest CV score
              (<code>0.888</code>). On the held-out test set of 179 passengers, Logistic Regression
              scored higher (<code>0.861</code> vs <code>0.801</code>). This suggests the CV score
              for XGBoost was optimistic and the simpler model may generalise better, though the test
              set is small so the gap is uncertain. The model was <strong>not</strong> re-picked using
              test scores.
            </div>
            """,
            unsafe_allow_html=True,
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
            columns={
                "model": "Model",
                "mae": "MAE (lower is better)",
                "r2": "R² (higher is better)",
            }
        )
        st.dataframe(
            reg_display,
            width="stretch",
            hide_index=True,
            column_config={
                "MAE (lower is better)": st.column_config.NumberColumn(format="%.2f"),
                "R² (higher is better)": st.column_config.NumberColumn(format="%.3f"),
            },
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
                    raw_chance = float(model.predict_proba(row)[0, 1])
                    chance = max(0.0, min(1.0, raw_chance))
                    label, explanation, accent = explain_probability(chance)

                    st.markdown("---")
                    render_prediction_card(chance, label, explanation, accent)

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
        """
        <div class="pipeline-steps">
          <div class="step-box"><div class="step-num">Step 1</div><strong>Load data</strong><br/>Reads <code>data/titanic.csv</code> (downloaded from seaborn's copy if missing).</div>
          <div class="step-box"><div class="step-num">Step 2</div><strong>EDA</strong><br/>Prints summaries and saves distribution &amp; correlation charts.</div>
          <div class="step-box"><div class="step-num">Step 3</div><strong>Split</strong><br/>80% train / 20% test, stratified on <code>survived</code> (<code>random_state=42</code>).</div>
          <div class="step-box"><div class="step-num">Step 4</div><strong>Features</strong><br/>Shared <code>add_features()</code> in <code>features.py</code> runs in training &amp; app.</div>
          <div class="step-box"><div class="step-num">Step 5</div><strong>Preprocess</strong><br/>Median + scaler for numeric; mode + one-hot for categorical, inside folds.</div>
          <div class="step-box"><div class="step-num">Step 6</div><strong>Tune &amp; Select</strong><br/>5-fold <code>GridSearchCV</code> on ROC-AUC; winner saved to <code>models/best_model.joblib</code>.</div>
          <div class="step-box"><div class="step-num">Step 7</div><strong>Evaluate</strong><br/>ROC curves, confusion matrix, and fare regression on <code>log1p(fare)</code>.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Features used")
    st.markdown(
        """
        <div class="pill-row">
          <span class="pill">pclass</span>
          <span class="pill">sex</span>
          <span class="pill">age</span>
          <span class="pill">sibsp</span>
          <span class="pill">parch</span>
          <span class="pill">fare</span>
          <span class="pill">embarked</span>
          <span class="pill">family_size</span>
          <span class="pill">is_alone</span>
          <span class="pill">is_child</span>
          <span class="pill">fare_per_person</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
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
