"""
Automated Employee Attrition & Workforce Planning Pipeline
=========================================================
Educational HR-analytics demonstration using the IBM HR Analytics dataset.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Dataset:
    Download the IBM HR Analytics Employee Attrition & Performance CSV and
    upload it in the app. Expected target column: Attrition (Yes/No).

IMPORTANT:
This is an educational, historical-data demonstration. Attrition scores are
not validated employment decisions. Do not use individual predictions to
hire, fire, discipline, promote, or otherwise make consequential decisions.
Use aggregate analysis, human review, privacy safeguards, and fairness audits.
The workforce forecast is a scenario calculator, NOT a trained time-series
forecast, because the standard IBM sample has no monthly headcount history.
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Employee Attrition & Workforce Planning",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------
# Streamlit version-compatibility helpers
# ---------------------------------------------------------------------
# `use_container_width` is deprecated in newer Streamlit in favour of
# `width="stretch"`. Detect what the installed version supports so the
# app runs on both older and newer releases.
import inspect

_STRETCH_DF = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)
STRETCH = _STRETCH_DF  # used for st.dataframe(...)


def show_chart(fig) -> None:
    """Render a Plotly figure full-width on any Streamlit version."""
    params = inspect.signature(st.plotly_chart).parameters
    if "width" in params:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

TARGET = "Attrition"

# Exclude identifiers, constant columns, and direct sensitive attributes
# from this educational baseline. This does NOT guarantee fairness.
EXCLUDED_COLUMNS = {
    TARGET,
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "Age",
    "Gender",
    "MaritalStatus",
}

RANDOM_STATE = 42


# ---------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read uploaded CSV bytes into a DataFrame."""
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, str]:
    if df.empty:
        return False, "The uploaded CSV is empty."
    if TARGET not in df.columns:
        return False, f"Required target column '{TARGET}' was not found."
    values = set(df[TARGET].dropna().astype(str).str.strip().str.lower().unique())
    if not values.issubset({"yes", "no", "1", "0", "true", "false"}):
        return False, (
            "The Attrition column must contain Yes/No (or 1/0 or True/False). "
            f"Found values: {sorted(values)}"
        )
    if df[TARGET].nunique(dropna=True) < 2:
        return False, "The target column must contain both attrition classes."
    return True, "Dataset looks valid."


def clean_target(series: pd.Series) -> pd.Series:
    mapping = {
        "yes": 1, "no": 0,
        "1": 1, "0": 0,
        "true": 1, "false": 0,
    }
    return series.astype(str).str.strip().str.lower().map(mapping)


def basic_cleaning(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Remove exact duplicates and rows with missing target; keep features intact."""
    original_rows = len(df)
    duplicates = int(df.duplicated().sum())
    cleaned = df.drop_duplicates().copy()
    missing_target = int(cleaned[TARGET].isna().sum())
    cleaned = cleaned.dropna(subset=[TARGET]).copy()
    cleaned[TARGET] = clean_target(cleaned[TARGET])
    cleaned = cleaned.dropna(subset=[TARGET]).copy()
    cleaned[TARGET] = cleaned[TARGET].astype(int)

    info = {
        "original_rows": original_rows,
        "duplicates_removed": duplicates,
        "missing_target_removed": missing_target,
        "final_rows": len(cleaned),
        "missing_cells": int(cleaned.isna().sum().sum()),
    }
    return cleaned, info


# ---------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------

def get_feature_columns(df: pd.DataFrame):
    features = [
        c for c in df.columns
        if c not in EXCLUDED_COLUMNS
    ]
    # Remove any constant features
    features = [c for c in features if df[c].nunique(dropna=True) > 1]
    return features


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def train_models(df: pd.DataFrame):
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError("No usable feature columns remain after exclusions.")

    X = df[feature_cols].copy()
    y = df[TARGET].astype(int)

    if y.value_counts().min() < 2:
        raise ValueError("Each attrition class needs at least two records.")

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=stratify
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    # XGBoost is optional. App still works if it is not installed.
    try:
        from xgboost import XGBClassifier
        negative = int((y_train == 0).sum())
        positive = int((y_train == 1).sum())
        scale_weight = negative / max(positive, 1)
        models["XGBoost"] = XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    except ImportError:
        pass

    fitted = {}
    metrics = []
    predictions = {}

    for name, estimator in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", estimator),
        ])
        pipe.fit(X_train, y_train)

        pred = pipe.predict(X_test)
        try:
            prob = pipe.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, prob)
        except Exception:
            prob = pred.astype(float)
            auc = np.nan

        fitted[name] = pipe
        predictions[name] = {
            "y_true": y_test,
            "y_pred": pred,
            "y_prob": prob,
        }
        metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": auc,
        })

    metric_df = pd.DataFrame(metrics).sort_values(
        by="ROC-AUC", ascending=False, na_position="last"
    ).reset_index(drop=True)

    return fitted, metric_df, predictions, feature_cols, (X_train, X_test, y_train, y_test)


def get_feature_importance(model: Pipeline, feature_cols):
    """Return transformed-feature importance for supported models."""
    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]

    try:
        names = preprocessor.get_feature_names_out()
    except Exception:
        return pd.DataFrame(columns=["Feature", "Importance"])

    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        values = np.abs(classifier.coef_[0])
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    result = pd.DataFrame({"Feature": names, "Importance": values})
    result["Feature"] = (
        result["Feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )
    return result.sort_values("Importance", ascending=False).head(20)


# ---------------------------------------------------------------------
# Workforce scenario planning
# ---------------------------------------------------------------------

def workforce_scenario(
    current_headcount: int,
    attrition_rate_pct: float,
    planned_growth_pct: float,
    planned_hires: int,
):
    expected_exits = current_headcount * attrition_rate_pct / 100
    demand = current_headcount * (1 + planned_growth_pct / 100)
    projected_headcount_before_hiring = current_headcount - expected_exits
    hiring_needed = max(0, int(np.ceil(demand - projected_headcount_before_hiring)))
    final_headcount = current_headcount - expected_exits + planned_hires
    gap_after_planned_hires = demand - final_headcount

    return {
        "expected_exits": expected_exits,
        "target_headcount": demand,
        "projected_before_hiring": projected_headcount_before_hiring,
        "recommended_hires": hiring_needed,
        "final_headcount": final_headcount,
        "remaining_gap": gap_after_planned_hires,
    }


# ---------------------------------------------------------------------
# Sidebar and page layout
# ---------------------------------------------------------------------

st.title("📊 Automated Employee Attrition & Workforce Planning")
st.caption(
    "End-to-end HR analytics demonstration | Data preparation • ML • "
    "Model evaluation • Workforce scenarios"
)

with st.sidebar:
    st.header("1. Upload employee data")
    uploaded_file = st.file_uploader("Upload HR dataset (CSV)", type=["csv"])
    st.markdown("---")
    st.header("Navigation")
    page = st.radio(
        "Choose module",
        [
            "Overview",
            "Data Quality",
            "Exploratory Analysis",
            "Model Training & Evaluation",
            "Attrition Insights",
            "Workforce Planning",
            "Batch Scoring",
        ],
    )
    st.markdown("---")
    st.caption("Expected target column: Attrition (Yes/No)")
    st.caption("Demo only — not for employment decisions.")

if uploaded_file is None:
    st.info("Upload your employee CSV in the sidebar to begin.")
    st.markdown(
        """
        **Getting started**
        1. Download the IBM HR Analytics Employee Attrition dataset.
        2. Upload its CSV file using the sidebar.
        3. Open Data Quality to inspect the dataset.
        4. Train and compare the models.
        5. Explore the scenario-based workforce planner.
        """
    )
    st.stop()

try:
    raw_df = load_csv(uploaded_file.getvalue())
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

valid, message = validate_dataset(raw_df)
if not valid:
    st.error(message)
    st.stop()

df, cleaning_info = basic_cleaning(raw_df)

# Train once per uploaded dataset per Streamlit session.
if "trained_data_signature" not in st.session_state:
    st.session_state.trained_data_signature = None

signature = (
    uploaded_file.name,
    len(df),
    tuple(df.columns),
    int(pd.util.hash_pandas_object(df, index=True).sum()),
)

if st.session_state.trained_data_signature != signature:
    st.session_state.pop("trained_models", None)
    st.session_state.pop("metric_df", None)
    st.session_state.pop("predictions", None)
    st.session_state.pop("feature_cols", None)
    st.session_state.trained_data_signature = signature

if page == "Overview":
    st.subheader("HR analytics overview")
    total = len(df)
    leavers = int(df[TARGET].sum())
    retained = total - leavers
    rate = leavers / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employees in dataset", f"{total:,}")
    c2.metric("Attrition records", f"{leavers:,}")
    c3.metric("Retained records", f"{retained:,}")
    c4.metric("Historical attrition rate", f"{rate:.1f}%")

    left, right = st.columns(2)
    with left:
        counts = df[TARGET].map({0: "No", 1: "Yes"}).value_counts().rename_axis("Attrition").reset_index(name="Employees")
        fig = px.pie(counts, names="Attrition", values="Employees", hole=0.45,
                     title="Attrition distribution")
        show_chart(fig)
    with right:
        if "Department" in df.columns:
            dept = df.groupby("Department")[TARGET].agg(["sum", "count"]).reset_index()
            dept["Attrition rate (%)"] = dept["sum"] / dept["count"] * 100
            fig = px.bar(dept, x="Department", y="Attrition rate (%)",
                         title="Attrition rate by department", text_auto=".1f")
            show_chart(fig)

    st.subheader("Dataset preview")
    st.dataframe(df.head(15), **STRETCH)
    st.warning(
        "This sample is historical and fictional. A model's predicted risk is "
        "not proof that an employee will leave."
    )

elif page == "Data Quality":
    st.subheader("Data quality and preprocessing report")
    a, b, c, d = st.columns(4)
    a.metric("Original rows", cleaning_info["original_rows"])
    b.metric("Duplicates removed", cleaning_info["duplicates_removed"])
    c.metric("Missing target rows removed", cleaning_info["missing_target_removed"])
    d.metric("Rows after cleaning", cleaning_info["final_rows"])

    quality = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(x) for x in df.dtypes],
        "Missing values": [int(x) for x in df.isna().sum()],
        "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    st.dataframe(quality, **STRETCH)

    missing = df.isna().sum().reset_index()
    missing.columns = ["Column", "Missing values"]
    missing = missing[missing["Missing values"] > 0].sort_values("Missing values", ascending=False)
    if missing.empty:
        st.success("No missing values detected after basic cleaning.")
    else:
        st.dataframe(missing, **STRETCH)

    st.download_button(
        "Download cleaned dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_employee_data.csv",
        mime="text/csv",
    )

elif page == "Exploratory Analysis":
    st.subheader("Exploratory data analysis")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols and c != TARGET]

    selected_cat = None
    if categorical_cols:
        default_idx = categorical_cols.index("Department") if "Department" in categorical_cols else 0
        selected_cat = st.selectbox(
            "Compare attrition by category", categorical_cols, index=default_idx
        )

    if selected_cat:
        grouped = df.groupby(selected_cat, dropna=False)[TARGET].agg(["sum", "count"]).reset_index()
        grouped["Attrition rate (%)"] = grouped["sum"] / grouped["count"] * 100
        grouped = grouped.sort_values("Attrition rate (%)", ascending=False)
        fig = px.bar(
            grouped, x=selected_cat, y="Attrition rate (%)",
            hover_data=["sum", "count"], title=f"Attrition rate by {selected_cat}",
            text_auto=".1f",
        )
        fig.update_layout(xaxis_tickangle=-35)
        show_chart(fig)
        st.dataframe(grouped, **STRETCH)

    numeric_options = [c for c in numeric_cols if c != TARGET]
    if numeric_options:
        selected_num = st.selectbox("Explore a numeric variable", numeric_options, index=0)
        fig = px.histogram(
            df, x=selected_num, color=df[TARGET].map({0: "No", 1: "Yes"}),
            barmode="overlay", opacity=0.7,
            title=f"{selected_num} distribution by attrition",
        )
        show_chart(fig)

    st.markdown("#### Numeric correlation")
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        title="Correlation matrix")
        show_chart(fig)

elif page == "Model Training & Evaluation":
    st.subheader("Train and compare machine learning models")
    st.write(
        "The pipeline uses preprocessing inside each training pipeline to reduce "
        "data leakage. Class weighting is used to account for class imbalance."
    )

    if st.button("Train models", type="primary"):
        with st.spinner("Training models. This may take a moment..."):
            try:
                fitted, metric_df, predictions, feature_cols, split_data = train_models(df)
                st.session_state.trained_models = fitted
                st.session_state.metric_df = metric_df
                st.session_state.predictions = predictions
                st.session_state.feature_cols = feature_cols
                st.success("Training complete.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    if "metric_df" in st.session_state:
        st.markdown("#### Model comparison")
        st.dataframe(
            st.session_state.metric_df.style.format({
                "Accuracy": "{:.3f}", "Precision": "{:.3f}",
                "Recall": "{:.3f}", "F1-score": "{:.3f}", "ROC-AUC": "{:.3f}",
            }),
            **STRETCH,
        )

        selected_model = st.selectbox(
            "Inspect model",
            list(st.session_state.trained_models.keys()),
        )
        result = st.session_state.predictions[selected_model]
        y_true = result["y_true"]
        y_pred = result["y_pred"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.3f}")
        c2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}")
        c3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}")
        c4.metric("F1-score", f"{f1_score(y_true, y_pred, zero_division=0):.3f}")

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig = px.imshow(
            cm, text_auto=True, x=["Predicted No", "Predicted Yes"],
            y=["Actual No", "Actual Yes"], color_continuous_scale="Blues",
            title="Confusion matrix",
        )
        show_chart(fig)

        st.text("Classification report")
        st.code(classification_report(y_true, y_pred, zero_division=0))

        importance = get_feature_importance(
            st.session_state.trained_models[selected_model],
            st.session_state.feature_cols,
        )
        if not importance.empty:
            fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance", y="Feature", orientation="h",
                title=f"Top model features — {selected_model}",
            )
            show_chart(fig)

        st.info(
            "Compare recall and precision, not accuracy alone. Attrition datasets "
            "are often imbalanced. Choose a model only after validation, calibration, "
            "and fairness review."
        )
    else:
        st.info("Click 'Train models' to begin.")

elif page == "Attrition Insights":
    st.subheader("Aggregate attrition insights")
    if "trained_models" not in st.session_state:
        st.info("Train the models first to view model-based feature importance.")
    else:
        model_name = st.selectbox(
            "Choose trained model",
            list(st.session_state.trained_models.keys()),
        )
        importance = get_feature_importance(
            st.session_state.trained_models[model_name],
            st.session_state.feature_cols,
        )
        if importance.empty:
            st.info("Feature importance is not available for this model.")
        else:
            st.dataframe(importance, **STRETCH)
            fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance", y="Feature", orientation="h",
                title="Features used by the model",
            )
            show_chart(fig)

    st.markdown("#### Department-level historical rates")
    if "Department" in df.columns:
        dept = df.groupby("Department").agg(
            Employees=(TARGET, "size"),
            Attrition_cases=(TARGET, "sum"),
            Attrition_rate=(TARGET, "mean"),
        ).reset_index()
        dept["Attrition_rate"] *= 100
        st.dataframe(dept, **STRETCH)
    else:
        st.info("No Department column found.")

    st.caption(
        "Feature importance describes model associations, not causes. "
        "Do not interpret it as proof of why a person leaves."
    )

elif page == "Workforce Planning":
    st.subheader("Workforce planning scenario calculator")
    st.warning(
        "This is a transparent scenario model, not a time-series forecast. "
        "The standard IBM dataset has no monthly workforce history."
    )

    col1, col2 = st.columns(2)
    with col1:
        current = st.number_input("Current workforce headcount", min_value=0, value=500, step=10)
        attrition_rate = st.number_input(
            "Expected annual attrition rate (%)", min_value=0.0,
            max_value=100.0, value=float(df[TARGET].mean() * 100), step=0.5,
        )
    with col2:
        growth = st.number_input(
            "Planned workforce growth (%)", min_value=-100.0,
            max_value=300.0, value=5.0, step=1.0,
        )
        hires = st.number_input("Already planned hires", min_value=0, value=20, step=1)

    result = workforce_scenario(int(current), float(attrition_rate), float(growth), int(hires))

    st.markdown("#### Scenario results")
    a, b, c = st.columns(3)
    a.metric("Expected exits", f"{result['expected_exits']:.1f}")
    b.metric("Target headcount", f"{result['target_headcount']:.1f}")
    c.metric("Additional hires suggested", f"{result['recommended_hires']:,}")

    d, e = st.columns(2)
    d.metric("Projected headcount after planned hires", f"{result['final_headcount']:.1f}")
    e.metric("Remaining staffing gap (+) / surplus (-)", f"{result['remaining_gap']:.1f}")

    chart_data = pd.DataFrame({
        "Stage": ["Current headcount", "After expected exits", "After planned hires", "Target headcount"],
        "Headcount": [
            current,
            result["projected_before_hiring"],
            result["final_headcount"],
            result["target_headcount"],
        ],
    })
    fig = px.bar(chart_data, x="Stage", y="Headcount", text_auto=".1f",
                 title="Workforce planning scenario")
    show_chart(fig)

    scenario_table = pd.DataFrame([{
        "Current headcount": current,
        "Expected attrition (%)": attrition_rate,
        "Expected exits": result["expected_exits"],
        "Growth target (%)": growth,
        "Target headcount": result["target_headcount"],
        "Already planned hires": hires,
        "Additional hires suggested": result["recommended_hires"],
        "Projected final headcount": result["final_headcount"],
        "Remaining gap": result["remaining_gap"],
    }])
    st.download_button(
        "Download workforce scenario CSV",
        scenario_table.to_csv(index=False).encode("utf-8"),
        "workforce_plan_scenario.csv",
        "text/csv",
    )

elif page == "Batch Scoring":
    st.subheader("Batch scoring for a new employee CSV")
    st.warning(
        "Scores are experimental indicators for aggregate analysis only. "
        "Do not use them to make decisions about individual employees."
    )

    if "trained_models" not in st.session_state:
        st.info("Train at least one model first in Model Training & Evaluation.")
    else:
        model_name = st.selectbox(
            "Select trained model",
            list(st.session_state.trained_models.keys()),
        )
        new_file = st.file_uploader(
            "Upload new employee records (CSV without requiring Attrition)",
            type=["csv"],
            key="scoring_file",
        )
        if new_file is not None:
            try:
                new_df = load_csv(new_file.getvalue())
                feature_cols = st.session_state.feature_cols
                missing_cols = [c for c in feature_cols if c not in new_df.columns]
                if missing_cols:
                    st.error(f"New file is missing required model columns: {missing_cols}")
                else:
                    X_new = new_df[feature_cols].copy()
                    model = st.session_state.trained_models[model_name]
                    probabilities = model.predict_proba(X_new)[:, 1]
                    output = new_df.copy()
                    output["Experimental_attrition_probability"] = probabilities
                    output["Experimental_risk_band"] = pd.cut(
                        probabilities,
                        bins=[-0.001, 0.30, 0.60, 1.001],
                        labels=["Lower model score", "Middle model score", "Higher model score"],
                    ).astype(str)
                    st.dataframe(output.head(50), **STRETCH)
                    st.download_button(
                        "Download scored records",
                        output.to_csv(index=False).encode("utf-8"),
                        "experimental_attrition_scores.csv",
                        "text/csv",
                    )
            except Exception as exc:
                st.error(f"Could not score this file: {exc}")

st.markdown("---")
st.caption(
    "Automated Employee Attrition & Workforce Planning Pipeline | "
    "Educational project | Review data quality, validity, privacy, and fairness "
    "before any real-world use."
)
