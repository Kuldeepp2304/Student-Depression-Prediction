"""Streamlit UI for the Student Depression Prediction Model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    load_and_clean_data,
    train_and_evaluate,
)

st.set_page_config(
    page_title="Student Depression Risk Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_LABELS = {
    "Gender": "Gender",
    "Age": "Age",
    "Family_background": "Family Background",
    "Relationship_status": "Relationship Status",
    "Marital_status": "Marital Status",
    "Living_style": "Living Style",
    "Current_semester": "Current Semester",
    "CGPA": "CGPA",
    "friend_circle": "Active Friend Circle",
    "Health_condition": "Health Condition",
    "Cost_without_study": "Monthly Cost (excl. tuition)",
    "Home_division": "Home Division",
}

PRESET_PROFILES = {
    "Custom Input": None,
    "Low-Risk Profile": {
        "Gender": "Female",
        "Age": 22,
        "Family_background": "Middle class",
        "Relationship_status": "In a Relationship",
        "Marital_status": "Unmarried",
        "Living_style": "Family",
        "Current_semester": 6,
        "CGPA": 3.72,
        "friend_circle": "Yes",
        "Health_condition": "Good",
        "Cost_without_study": 12000,
        "Home_division": "Dhaka",
    },
    "Borderline / Watch Profile": {
        "Gender": "Male",
        "Age": 23,
        "Family_background": "Lower Middle class",
        "Relationship_status": "Complicated",
        "Marital_status": "Unmarried",
        "Living_style": "Bachelor",
        "Current_semester": 7,
        "CGPA": 2.95,
        "friend_circle": "No",
        "Health_condition": "Normal",
        "Cost_without_study": 6500,
        "Home_division": "Rajshahi",
    },
    "High-Risk Profile": {
        "Gender": "Male",
        "Age": 22,
        "Family_background": "Lower Middle class",
        "Relationship_status": "Single",
        "Marital_status": "Unmarried",
        "Living_style": "Bachelor",
        "Current_semester": 8,
        "CGPA": 2.75,
        "friend_circle": "No",
        "Health_condition": "Critical",
        "Cost_without_study": 4500,
        "Home_division": "Chittagong",
    },
}

HEALTH_REFERENCE_PROFILE = {
    "Gender": "Female",
    "Age": 22,
    "Family_background": "Middle class",
    "Relationship_status": "In a Relationship",
    "Marital_status": "Unmarried",
    "Living_style": "Family",
    "Current_semester": 5,
    "CGPA": 3.60,
    "friend_circle": "Yes",
    "Health_condition": "Good",
    "Cost_without_study": 10000,
    "Home_division": "Dhaka",
}


def inject_custom_css() -> None:
    """Apply clean, subtle styling for cards and risk badges."""
    st.markdown(
        """
        <style>
        .hero-box {
            background: linear-gradient(135deg, #0F766E 0%, #115E59 60%, #134E4A 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 118, 110, 0.14);
        }
        .hero-box h1 {
            color: #FFFFFF;
            font-size: 1.85rem;
            margin: 0 0 0.35rem 0;
            font-weight: 700;
        }
        .hero-box p {
            color: #CCFBF1;
            margin: 0;
            font-size: 0.98rem;
        }
        .result-card {
            padding: 1.25rem 1.4rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            background: #FFFFFF;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .risk-high {
            border-left: 6px solid #DC2626;
            background: #FEF2F2;
        }
        .risk-moderate {
            border-left: 6px solid #D97706;
            background: #FFFBEB;
        }
        .risk-low {
            border-left: 6px solid #059669;
            background: #ECFDF5;
        }
        .disclaimer-banner {
            background: #F1F5F9;
            border-left: 4px solid #64748B;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            font-size: 0.88rem;
            color: #334155;
            margin-top: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_and_metadata():
    """Load trained pipeline and metadata, training first if missing."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        metadata = train_and_evaluate()
    else:
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)
    model = joblib.load(MODEL_PATH)
    return model, metadata


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load cleaned student survey dataset for EDA and sample templates."""
    return load_and_clean_data(DATA_PATH)


def initialize_input_state(metadata: dict) -> None:
    """Ensure session state has defaults for every input widget."""
    defaults = PRESET_PROFILES["Low-Risk Profile"]
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        key = f"input_{col}"
        if key not in st.session_state:
            st.session_state[key] = defaults[col]


def apply_preset(preset_name: str) -> None:
    """Update input widget state from the selected preset."""
    preset = PRESET_PROFILES.get(preset_name)
    if not preset:
        return
    for col, val in preset.items():
        st.session_state[f"input_{col}"] = val


def build_gauge(probability: float, threshold: float) -> go.Figure:
    """Create a Plotly probability gauge chart."""
    pct = probability * 100
    bar_color = "#DC2626" if probability >= max(threshold, 0.65) else "#D97706" if probability >= threshold else "#059669"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(pct, 1),
            number={"suffix": "%", "font": {"size": 36, "color": "#0F172A"}},
            title={"text": "Predicted Depression Probability", "font": {"size": 15, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "#F8FAFC",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#D1FAE5"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def compute_local_sensitivity(model, student_row: dict) -> pd.DataFrame:
    """Measure how shifting each feature to a healthy reference alters risk probability."""
    base_df = pd.DataFrame([student_row])
    base_prob = float(model.predict_proba(base_df)[0, 1])

    impacts = []
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        ref_val = HEALTH_REFERENCE_PROFILE[col]
        if student_row[col] == ref_val:
            continue
        modified = student_row.copy()
        modified[col] = ref_val
        mod_prob = float(model.predict_proba(pd.DataFrame([modified]))[0, 1])
        delta_pct = (base_prob - mod_prob) * 100
        impacts.append(
            {
                "Feature": FEATURE_LABELS[col],
                "Current Value": str(student_row[col]),
                "Reference Value": str(ref_val),
                "Risk Contribution (%)": round(delta_pct, 2),
            }
        )

    if not impacts:
        return pd.DataFrame(columns=["Feature", "Current Value", "Reference Value", "Risk Contribution (%)"])

    impact_df = pd.DataFrame(impacts)
    impact_df["abs_val"] = impact_df["Risk Contribution (%)"].abs()
    impact_df = impact_df.sort_values("abs_val", ascending=False).drop(columns=["abs_val"])
    return impact_df


def build_recommendations(student_row: dict, prob: float, threshold: float) -> list[str]:
    """Generate tailored, supportive guidance based on student attributes."""
    tips: list[str] = []
    if student_row["Health_condition"] in {"Critical", "Abnormal"}:
        tips.append(
            f"Your health condition is marked **{student_row['Health_condition']}**, which is the strongest driver in this model. Prioritize a medical check-up and campus health center support."
        )
    if student_row["friend_circle"] == "No":
        tips.append(
            "Building a supportive peer network can buffer academic stress—consider student clubs, study groups, or campus counseling workshops."
        )
    if student_row["Relationship_status"] in {"Single", "Complicated"} and prob >= threshold:
        tips.append(
            "Personal relationship stress or isolation may compound study pressure; talking with a trusted mentor or counselor can help."
        )
    if student_row["CGPA"] < 3.0:
        tips.append(
            f"With a CGPA of **{student_row['CGPA']:.2f}**, academic advising, tutoring, or structured study scheduling may relieve performance anxiety."
        )
    if student_row["Cost_without_study"] < 4000 and student_row["Family_background"] == "Lower Middle class":
        tips.append(
            "Financial strain can affect mental well-being; explore university scholarships, stipends, or part-time campus opportunities."
        )
    if not tips:
        tips.append(
            "Protective factors look solid overall. Maintain regular sleep, physical activity, and open check-ins with friends or family."
        )
    return tips


def render_prediction_tab(model, metadata: dict, threshold: float) -> None:
    """Render the interactive single-student prediction view."""
    st.subheader("Student Profile Assessment")
    st.caption("Adjust the student's demographic, academic, financial, and health details to estimate depression risk.")

    bounds = metadata["numeric_bounds"]
    options = metadata["categorical_options"]

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("##### Demographics & Family")
        gender = st.selectbox("Gender", options["Gender"], key="input_Gender")
        age = st.slider(
            "Age",
            min_value=int(bounds["Age"]["min"]),
            max_value=int(bounds["Age"]["max"]),
            step=1,
            key="input_Age",
        )
        family_bg = st.selectbox("Family Background", options["Family_background"], key="input_Family_background")
        home_div = st.selectbox("Home Division", options["Home_division"], key="input_Home_division")

    with col2:
        st.markdown("##### Academic & Living")
        semester = st.slider(
            "Current Semester",
            min_value=int(bounds["Current_semester"]["min"]),
            max_value=int(bounds["Current_semester"]["max"]),
            step=1,
            key="input_Current_semester",
        )
        cgpa = st.slider(
            "CGPA",
            min_value=float(bounds["CGPA"]["min"]),
            max_value=float(bounds["CGPA"]["max"]),
            step=0.01,
            format="%.2f",
            key="input_CGPA",
        )
        living_style = st.selectbox("Living Style", options["Living_style"], key="input_Living_style")
        cost = st.number_input(
            "Monthly Cost (excl. tuition, BDT)",
            min_value=0,
            max_value=50000,
            step=500,
            key="input_Cost_without_study",
        )

    with col3:
        st.markdown("##### Social & Health")
        health = st.selectbox("Health Condition", options["Health_condition"], key="input_Health_condition")
        relationship = st.selectbox("Relationship Status", options["Relationship_status"], key="input_Relationship_status")
        marital = st.selectbox("Marital Status", options["Marital_status"], key="input_Marital_status")
        friends = st.radio("Active Friend Circle?", options["friend_circle"], horizontal=True, key="input_friend_circle")

    student_input = {
        "Gender": gender,
        "Age": int(age),
        "Family_background": family_bg,
        "Relationship_status": relationship,
        "Marital_status": marital,
        "Living_style": living_style,
        "Current_semester": int(semester),
        "CGPA": float(cgpa),
        "friend_circle": friends,
        "Health_condition": health,
        "Cost_without_study": float(cost),
        "Home_division": home_div,
    }

    input_df = pd.DataFrame([student_input])
    prob = float(model.predict_proba(input_df)[0, 1])
    is_positive = prob >= threshold

    if prob >= 0.65:
        tier_label, tier_class = "High Risk", "risk-high"
    elif prob >= threshold:
        tier_label, tier_class = "Moderate / Elevated Risk", "risk-moderate"
    else:
        tier_label, tier_class = "Low Risk", "risk-low"

    st.divider()
    res_left, res_right = st.columns([1.05, 1.25], gap="large")

    with res_left:
        verdict = "Depression Risk Detected (Yes)" if is_positive else "No Depression Risk Detected (No)"
        st.markdown(
            f"""
            <div class="result-card {tier_class}">
                <h3 style="margin:0 0 0.35rem 0;">{verdict}</h3>
                <p style="margin:0; font-size:1.05rem;">
                    <strong>Risk Tier:</strong> {tier_label} &nbsp;|&nbsp;
                    <strong>Probability:</strong> {prob * 100:.1f}% &nbsp;|&nbsp;
                    <strong>Threshold:</strong> {threshold * 100:.0f}%
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_gauge(prob, threshold), width="stretch")

    with res_right:
        st.markdown("##### Local What-If Factor Sensitivity")
        st.caption(
            "Positive values show how much each factor increases predicted risk compared to a healthy baseline profile."
        )
        sensitivity_df = compute_local_sensitivity(model, student_input)
        if sensitivity_df.empty:
            st.info("This profile already matches the healthy baseline across all features.")
        else:
            top_sens = sensitivity_df.head(8).sort_values("Risk Contribution (%)", ascending=True)
            fig_sens = px.bar(
                top_sens,
                x="Risk Contribution (%)",
                y="Feature",
                orientation="h",
                color="Risk Contribution (%)",
                color_continuous_scale=["#059669", "#CBD5E1", "#DC2626"],
                color_continuous_midpoint=0,
                hover_data=["Current Value", "Reference Value"],
            )
            fig_sens.update_layout(
                height=310,
                margin=dict(l=10, r=15, t=10, b=10),
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_title="Probability Shift vs. Baseline (percentage points)",
            )
            st.plotly_chart(fig_sens, width="stretch")

    st.markdown("##### Supportive Guidance")
    for tip in build_recommendations(student_input, prob, threshold):
        st.markdown(f"- {tip}")

    st.markdown(
        """
        <div class="disclaimer-banner">
            <strong>Disclaimer:</strong> This prediction is generated by a machine learning model trained on student survey data
            for educational and screening purposes only. It is <strong>not</strong> a clinical diagnosis. If you or someone you know
            is experiencing distress, please seek help from a qualified mental health professional or campus counseling service.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_batch_tab(model, df: pd.DataFrame, threshold: float) -> None:
    """Render batch CSV upload, scoring, and export."""
    st.subheader("Batch Student Risk Screening")
    st.caption("Upload a CSV file containing student records to score multiple students at once.")

    required_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    sample_df = df[required_cols].head(15)

    st.download_button(
        label="Download Sample Input CSV (15 rows)",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_students_input.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload student CSV", type=["csv"])
    if uploaded is None:
        st.info(f"Required columns: `{', '.join(required_cols)}`")
        return

    try:
        batch_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    missing_cols = [c for c in required_cols if c not in batch_df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {', '.join(missing_cols)}")
        return

    clean_batch = batch_df.copy()
    for col in CATEGORICAL_FEATURES:
        clean_batch[col] = clean_batch[col].astype(str).str.strip()

    probs = model.predict_proba(clean_batch[required_cols])[:, 1]
    preds = np.where(probs >= threshold, "Yes", "No")

    scored_df = batch_df.copy()
    scored_df["Predicted_Depression"] = preds
    scored_df["Depression_Probability_%"] = np.round(probs * 100, 2)
    scored_df["Risk_Tier"] = np.where(
        probs >= 0.65, "High", np.where(probs >= threshold, "Moderate", "Low")
    )

    high_count = int((probs >= threshold).sum())
    avg_prob = float(np.mean(probs) * 100)

    k1, k2, k3 = st.columns(3)
    k1.metric("Students Scored", f"{len(scored_df):,}")
    k2.metric("Flagged at Risk", f"{high_count:,}", f"{(high_count / len(scored_df)) * 100:.1f}%")
    k3.metric("Average Risk Probability", f"{avg_prob:.1f}%")

    fig_hist = px.histogram(
        scored_df,
        x="Depression_Probability_%",
        color="Predicted_Depression",
        nbins=25,
        color_discrete_map={"Yes": "#DC2626", "No": "#059669"},
        title="Distribution of Predicted Depression Probabilities",
    )
    fig_hist.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_hist, width="stretch")

    st.dataframe(scored_df, width="stretch", height=360)
    st.download_button(
        label="Download Scored Predictions CSV",
        data=scored_df.to_csv(index=False).encode("utf-8"),
        file_name="student_depression_predictions.csv",
        mime="text/csv",
    )


def render_eda_tab(df: pd.DataFrame) -> None:
    """Render interactive exploratory data analysis of the dataset."""
    st.subheader("Dataset Exploratory Analysis")

    total = len(df)
    dep_yes = int((df["Depression"] == "Yes").sum())
    dep_rate = (dep_yes / total) * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", f"{total:,}")
    m2.metric("Depression = Yes", f"{dep_yes:,}", f"{dep_rate:.1f}% prevalence")
    m3.metric("Median CGPA", f"{df['CGPA'].median():.2f}")
    m4.metric("Median Monthly Cost", f"{int(df['Cost_without_study'].median()):,} BDT")

    st.divider()
    c_left, c_right = st.columns([1.15, 1.0], gap="large")

    with c_left:
        selected_cat = st.selectbox(
            "Inspect Depression Rate by Categorical Feature",
            CATEGORICAL_FEATURES,
            index=CATEGORICAL_FEATURES.index("Health_condition"),
            format_func=lambda c: FEATURE_LABELS.get(c, c),
        )
        grouped = (
            df.groupby([selected_cat, "Depression"], as_index=False)
            .size()
            .rename(columns={"size": "Count"})
        )
        totals_cat = grouped.groupby(selected_cat)["Count"].transform("sum")
        grouped["Percentage"] = (grouped["Count"] / totals_cat) * 100

        fig_cat = px.bar(
            grouped,
            x=selected_cat,
            y="Percentage",
            color="Depression",
            barmode="stack",
            text=grouped["Percentage"].round(1).astype(str) + "%",
            color_discrete_map={"Yes": "#DC2626", "No": "#0D9488"},
            title=f"Depression Share by {FEATURE_LABELS.get(selected_cat, selected_cat)}",
            hover_data=["Count"],
        )
        fig_cat.update_layout(height=380, yaxis_title="Share (%)", xaxis_title="")
        st.plotly_chart(fig_cat, width="stretch")

    with c_right:
        selected_num = st.selectbox(
            "Inspect Numeric Distribution by Depression Status",
            NUMERIC_FEATURES,
            index=NUMERIC_FEATURES.index("CGPA"),
            format_func=lambda c: FEATURE_LABELS.get(c, c),
        )
        fig_num = px.box(
            df,
            x="Depression",
            y=selected_num,
            color="Depression",
            color_discrete_map={"Yes": "#DC2626", "No": "#0D9488"},
            points="outliers",
            title=f"{FEATURE_LABELS.get(selected_num, selected_num)} by Depression Status",
        )
        fig_num.update_layout(height=380, showlegend=False, yaxis_title=FEATURE_LABELS.get(selected_num, selected_num))
        st.plotly_chart(fig_num, width="stretch")

    with st.expander("Preview & Filter Raw Dataset"):
        filter_health = st.multiselect(
            "Filter by Health Condition",
            sorted(df["Health_condition"].unique()),
            default=sorted(df["Health_condition"].unique()),
        )
        filter_dep = st.multiselect(
            "Filter by Depression",
            ["Yes", "No"],
            default=["Yes", "No"],
        )
        filtered = df[df["Health_condition"].isin(filter_health) & df["Depression"].isin(filter_dep)]
        st.dataframe(filtered, width="stretch", height=320)


def render_model_tab(metadata: dict) -> None:
    """Render model benchmarks, confusion matrix, and permutation feature importances."""
    st.subheader("Model Benchmark & Explainability")

    comp_df = pd.DataFrame(metadata["model_comparison"])
    best_name = metadata["best_model"]
    best_row = comp_df[comp_df["model"] == best_name].iloc[0]

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Selected Model", best_name)
    b2.metric("Test Accuracy", f"{best_row['accuracy'] * 100:.2f}%")
    b3.metric("Test F1-Score", f"{best_row['f1_score'] * 100:.2f}%")
    b4.metric("Test ROC-AUC", f"{best_row['roc_auc']:.4f}")

    st.markdown("##### Classifier Comparison (80/20 Stratified Split & 5-Fold CV)")
    display_cols = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
    ]
    st.dataframe(comp_df[display_cols], width="stretch", hide_index=True)

    melted = comp_df.melt(
        id_vars="model",
        value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig_comp = px.bar(
        melted,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Model Performance Metrics Comparison",
    )
    fig_comp.update_layout(height=360, yaxis_range=[0.85, 1.01], xaxis_title="", yaxis_title="Score")
    st.plotly_chart(fig_comp, width="stretch")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        cm = np.array(best_row["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted No", "Predicted Yes"],
            y=["Actual No", "Actual Yes"],
            color_continuous_scale="Teal",
            title=f"Confusion Matrix — {best_name} (Test Set n={metadata['test_rows']})",
        )
        fig_cm.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")

    with c2:
        fi_df = pd.DataFrame(metadata["feature_importance"])
        fi_df["Label"] = fi_df["feature"].map(lambda x: FEATURE_LABELS.get(x, x))
        fi_df = fi_df.sort_values("importance", ascending=True)
        fig_fi = px.bar(
            fi_df,
            x="importance",
            y="Label",
            orientation="h",
            title="Global Permutation Importance (ROC-AUC Drop)",
            color="importance",
            color_continuous_scale="Teal",
        )
        fig_fi.update_layout(height=360, coloraxis_showscale=False, yaxis_title="", xaxis_title="Importance")
        st.plotly_chart(fig_fi, width="stretch")

    if st.button("Retrain All Models from Dataset", type="secondary"):
        with st.spinner("Retraining and evaluating candidate models..."):
            train_and_evaluate()
            load_model_and_metadata.clear()
            load_dataset.clear()
        st.success("Models retrained and artifacts updated!")
        st.rerun()


def main() -> None:
    inject_custom_css()
    model, metadata = load_model_and_metadata()
    df = load_dataset()
    initialize_input_state(metadata)

    st.markdown(
        """
        <div class="hero-box">
            <h1>Student Depression Prediction & Analytics</h1>
            <p>Interactive machine learning screening dashboard trained on 4,464 student academic, lifestyle, and health records.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Controls & Model Info")
        selected_preset = st.selectbox(
            "Load Sample Student Profile",
            list(PRESET_PROFILES.keys()),
            key="preset_selector",
            on_change=lambda: apply_preset(st.session_state.preset_selector),
        )
        if selected_preset != "Custom Input":
            st.caption(f"Loaded: **{selected_preset}**")

        threshold = st.slider(
            "Classification Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Lower thresholds catch more potential at-risk students (higher recall).",
        )

        st.divider()
        best_metrics = next(
            m for m in metadata["model_comparison"] if m["model"] == metadata["best_model"]
        )
        st.markdown("##### Active Model Snapshot")
        st.write(f"**Algorithm:** {metadata['best_model']}")
        st.write(f"**Test Accuracy:** {best_metrics['accuracy'] * 100:.2f}%")
        st.write(f"**ROC-AUC:** {best_metrics['roc_auc']:.4f}")
        st.write(f"**Dataset Size:** {metadata['dataset_rows']:,} rows")

    tab_pred, tab_batch, tab_eda, tab_model = st.tabs(
        [
            "Individual Prediction",
            "Batch CSV Screening",
            "Dataset Insights (EDA)",
            "Model Performance",
        ]
    )

    with tab_pred:
        render_prediction_tab(model, metadata, threshold)
    with tab_batch:
        render_batch_tab(model, df, threshold)
    with tab_eda:
        render_eda_tab(df)
    with tab_model:
        render_model_tab(metadata)


if __name__ == "__main__":
    main()
