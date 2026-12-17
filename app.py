import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score
)

px.defaults.template = "plotly_white"

# ------------------------------ Page setup ------------------------------
st.set_page_config(
    page_title="Diabetes Prediction & Analytics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------ Styling ------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main background and readable text */
    .stApp, [data-testid="stAppViewContainer"] {
        background: #F4F7FB !important;
        color: #172033 !important;
    }

    [data-testid="stMain"] *,
    [data-testid="stMainBlockContainer"] * {
        color: #25324A;
    }

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4 {
        color: #14213D !important;
    }

    [data-testid="stMain"] p,
    [data-testid="stMain"] label,
    [data-testid="stMain"] span,
    [data-testid="stMain"] li,
    [data-testid="stMain"] small {
        color: #334155;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #14213D !important;
    }

    [data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #F8FAFC !important;
    }

    /* Inputs */
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="select"] > div,
    [data-testid="stMain"] [data-baseweb="input"] > div {
        background: #FFFFFF !important;
        color: #172033 !important;
        border-color: #CBD5E1 !important;
    }

    /* Tables */
    [data-testid="stMain"] [data-testid="stDataFrame"],
    [data-testid="stMain"] [data-testid="stTable"] {
        background: #FFFFFF !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        padding: 14px 16px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 3px 14px rgba(20, 33, 61, .04);
    }

    [data-testid="stMetric"] label,
    [data-testid="stMetric"] [data-testid="stMetricValue"],
    [data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #172033 !important;
    }

    /* Header banner */
    .hero {
        padding: 30px 32px;
        border-radius: 22px;
        color: #FFFFFF !important;
        background: linear-gradient(
            115deg,
            #14213D 0%,
            #253E70 58%,
            #287C91 100%
        );
        margin-bottom: 22px;
    }

    .hero * {
        color: #FFFFFF !important;
    }

    .hero h1 {
        font-size: 2.25rem;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: #E2E8F0 !important;
        font-size: 1rem;
        margin: 0;
    }

    .eyebrow {
        color: #A9D9E8 !important;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: .72rem;
        font-weight: 700;
    }

    .section-note {
        color: #64748B !important;
        font-size: .92rem;
    }

    .metric-card,
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 3px 14px rgba(20, 33, 61, .04);
    }

    .small-muted {
        color: #64748B !important;
        font-size: .82rem;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ------------------------------ Dataset and modeling ------------------------------
DATA_FILE = "diabetes.csv"
TARGET = "Outcome"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)
    return data


def prepare_features(frame):
    clean = frame[FEATURES].copy()

    for column in ZERO_AS_MISSING:
        clean[column] = clean[column].replace(0, np.nan)

    return clean


@st.cache_resource
def train_models(data_fingerprint):

    raw = load_data()

    X = prepare_features(raw)
    y = raw[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),

        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=11,
            weights="distance"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=350,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            class_weight="balanced"
        ),

        "Support Vector Machine": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=42
        )
    }

    fitted = {}
    rows = []
    predictions = {}
    probabilities = {}

    for name, estimator in estimators.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        pred = pipeline.predict(X_test)
        proba = pipeline.predict_proba(X_test)[:, 1]

        fitted[name] = pipeline
        predictions[name] = pred
        probabilities[name] = proba

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(
                y_test, pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, pred, zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, pred, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, proba)
        })

    metrics = pd.DataFrame(rows).sort_values(
        "F1-Score",
        ascending=False
    ).reset_index(drop=True)

    return (
        fitted,
        metrics,
        X_test,
        y_test,
        predictions,
        probabilities,
        X_train,
        y_train
    )


def hero(eyebrow, heading, description):

    st.markdown(
        f'<div class="hero">'
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<h1>{heading}</h1>'
        f'<p>{description}</p>'
        f'</div>',
        unsafe_allow_html=True
    )


def format_pct(value):
    return f"{value:.1%}"


# ------------------------------ Load dataset ------------------------------
try:
    df = load_data()

except Exception as exc:

    st.error(
        f"Could not load {DATA_FILE}. "
        f"Make sure diabetes.csv is in the same GitHub repository "
        f"as app.py. Details: {exc}"
    )

    st.stop()


missing = [
    c for c in FEATURES + [TARGET]
    if c not in df.columns
]

if missing:

    st.error(
        "The dataset is missing required columns: "
        + ", ".join(missing)
    )

    st.stop()


if df[TARGET].nunique() != 2:

    st.error(
        "Outcome must contain exactly two classes: 0 and 1."
    )

    st.stop()


fingerprint = (
    f"{df.shape}-"
    f"{int(pd.util.hash_pandas_object(df, index=True).sum())}"
)


(
    models,
    comparison,
    X_test,
    y_test,
    predictions,
    probabilities,
    X_train,
    y_train
) = train_models(fingerprint)


best_model_name = comparison.iloc[0]["Model"]
best_model = models[best_model_name]


# ------------------------------ Sidebar navigation ------------------------------
st.sidebar.markdown("## 🩺 Diabetes AI")
st.sidebar.caption("PREDICTION & ANALYTICS PLATFORM")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Data Explorer",
        "Visual Analytics",
        "Model Lab",
        "Prediction"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")

st.sidebar.write(
    f"{len(df):,} records · {len(FEATURES)} input features"
)

st.sidebar.caption(
    "Educational machine-learning project"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Built with Python · Streamlit · Scikit-learn"
)


# ------------------------------ Overview ------------------------------
if page == "Overview":

    hero(
        "MACHINE LEARNING • HEALTH DATA",
        "Diabetes Prediction & Analytics",
        "Explore the dataset, understand its patterns, compare "
        "machine-learning models, and test an interactive prediction workflow."
    )

    total = len(df)

    positive = int((df[TARGET] == 1).sum())
    negative = int((df[TARGET] == 0).sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total records", f"{total:,}")
    c2.metric("Input features", len(FEATURES))

    c3.metric(
        "Outcome = 1",
        f"{positive:,}",
        f"{positive/total:.1%} of records"
    )

    c4.metric(
        "Outcome = 0",
        f"{negative:,}",
        f"{negative/total:.1%} of records"
    )

    left, right = st.columns([1.15, 1])

    with left:

        st.subheader("Dataset snapshot")

        outcome_counts = (
            df[TARGET]
            .value_counts()
            .sort_index()
            .rename(index={
                0: "Outcome 0",
                1: "Outcome 1"
            })
        )

        fig = px.pie(
            values=outcome_counts.values,
            names=outcome_counts.index,
            hole=0.62,
            color_discrete_sequence=[
                "#35A7A0",
                "#5476D8"
            ]
        )

        fig.update_layout(
            margin=dict(t=10, b=10, l=5, r=5),
            legend_title_text=""
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Model leaderboard")

        display = comparison[
            ["Model", "Accuracy", "F1-Score", "ROC-AUC"]
        ].copy()

        for col in ["Accuracy", "F1-Score", "ROC-AUC"]:
            display[col] = display[col].map(format_pct)

        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True
        )

        st.success(
            f"Top model by test F1-score: **{best_model_name}**"
        )

    st.subheader("What you can do")

    cards = st.columns(3)

    cards[0].markdown(
        "**01 · Explore**\n\n"
        "Review records, distributions, and feature relationships."
    )

    cards[1].markdown(
        "**02 · Compare**\n\n"
        "Evaluate four classification algorithms using the same held-out test set."
    )

    cards[2].markdown(
        "**03 · Predict**\n\n"
        "Enter feature values and view the selected model's estimated class and probability."
    )

    st.info(
        "Important: This is an educational demonstration using a "
        "public-style dataset. It is not a medical device and cannot "
        "diagnose diabetes."
    )


# ------------------------------ Data Explorer ------------------------------
elif page == "Data Explorer":

    hero(
        "UNDERSTAND THE DATA",
        "Data Explorer",
        "Inspect the dataset structure, summary statistics, and preprocessing decisions."
    )

    a, b, c = st.columns(3)

    a.metric("Rows", f"{df.shape[0]:,}")
    b.metric("Columns", df.shape[1])
    c.metric("Duplicate rows", int(df.duplicated().sum()))

    tab1, tab2, tab3 = st.tabs([
        "Data preview",
        "Descriptive statistics",
        "Data quality"
    ])

    with tab1:

        st.dataframe(
            df,
            use_container_width=True,
            height=380
        )

        st.download_button(
            "Download dataset CSV",
            df.to_csv(index=False).encode("utf-8"),
            "diabetes_dataset.csv",
            "text/csv"
        )

    with tab2:

        st.dataframe(
            df[FEATURES].describe().T.round(2),
            use_container_width=True
        )

    with tab3:

        quality = pd.DataFrame({
            "Missing values": df.isna().sum(),
            "Zero values": (df == 0).sum(),
            "Data type": df.dtypes.astype(str)
        })

        st.dataframe(
            quality,
            use_container_width=True
        )

        st.markdown("**Preprocessing used by the models**")

        st.write(
            "- Zero values in Glucose, BloodPressure, SkinThickness, "
            "Insulin, and BMI are treated as missing."
        )

        st.write(
            "- Missing feature values are imputed using the median "
            "calculated from training data only."
        )

        st.write(
            "- StandardScaler is fitted on training data only, "
            "then applied to test and prediction data."
        )

        st.caption(
            "A zero in Pregnancies or Outcome is retained because it can be a valid value."
        )


# ------------------------------ Visual Analytics ------------------------------
elif page == "Visual Analytics":

    hero(
        "DISCOVER PATTERNS",
        "Visual Analytics",
        "Interactive charts for feature distributions, outcome groups, and correlations."
    )

    selected_feature = st.selectbox(
        "Choose a feature to explore",
        FEATURES,
        index=1
    )

    chart_left, chart_right = st.columns(2)

    with chart_left:

        fig = px.histogram(
            df,
            x=selected_feature,
            color=TARGET,
            barmode="overlay",
            opacity=0.72,
            marginal="box",
            color_discrete_map={
                0: "#35A7A0",
                1: "#5476D8"
            },
            title=f"{selected_feature} distribution by outcome"
        )

        fig.update_layout(
            legend_title_text="Outcome",
            bargap=0.08
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with chart_right:

        box_data = df.copy()

        box_data["Outcome label"] = box_data[TARGET].map({
            0: "Outcome 0",
            1: "Outcome 1"
        })

        fig = px.box(
            box_data,
            x="Outcome label",
            y=selected_feature,
            color="Outcome label",
            color_discrete_sequence=[
                "#35A7A0",
                "#5476D8"
            ],
            title=f"{selected_feature} across outcome groups"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Feature correlation heatmap")

    corr = df[FEATURES + [TARGET]].corr(
        numeric_only=True
    )

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1
    )

    fig.update_layout(
        height=590,
        margin=dict(t=20, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Average feature values by outcome")

    means = (
        df.groupby(TARGET)[FEATURES]
        .mean()
        .T.reset_index()
        .rename(columns={"index": "Feature"})
    )

    means = means.melt(
        id_vars="Feature",
        var_name="Outcome",
        value_name="Average"
    )

    means["Outcome"] = means["Outcome"].map({
        0: "Outcome 0",
        1: "Outcome 1"
    })

    fig = px.bar(
        means,
        x="Feature",
        y="Average",
        color="Outcome",
        barmode="group",
        color_discrete_sequence=[
            "#35A7A0",
            "#5476D8"
        ]
    )

    fig.update_layout(
        xaxis_tickangle=-35
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ------------------------------ Model Lab ------------------------------
elif page == "Model Lab":

    hero(
        "TRAIN • EVALUATE • COMPARE",
        "Model Lab",
        "Four classification algorithms trained and evaluated with a consistent train/test split."
    )

    st.caption(
        "Split: 80% training / 20% testing · "
        "Stratified sampling · Random state: 42"
    )

    metric_cols = st.columns(5)

    for i, metric in enumerate([
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ]):

        metric_cols[i].metric(
            metric,
            format_pct(comparison.iloc[0][metric])
        )

    st.subheader("Model comparison")

    chart_metric = st.selectbox(
        "Metric for ranking chart",
        [
            "F1-Score",
            "Accuracy",
            "Precision",
            "Recall",
            "ROC-AUC"
        ]
    )

    ordered = comparison.sort_values(
        chart_metric,
        ascending=True
    )

    fig = px.bar(
        ordered,
        x=chart_metric,
        y="Model",
        orientation="h",
        text=ordered[chart_metric].map(
            lambda x: f"{x:.1%}"
        ),
        color=chart_metric,
        color_continuous_scale=[
            "#9BD8D0",
            "#3455A4"
        ]
    )

    fig.update_layout(
        showlegend=False,
        xaxis=dict(
            range=[0, 1],
            tickformat=".0%"
        ),
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    table = comparison.copy()

    for col in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ]:

        table[col] = table[col].map(format_pct)

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Confusion matrix")

    chosen_model = st.selectbox(
        "Select model",
        list(models.keys()),
        index=list(models.keys()).index(best_model_name)
    )

    cm = confusion_matrix(
        y_test,
        predictions[chosen_model],
        labels=[0, 1]
    )

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted 0", "Predicted 1"],
        y=["Actual 0", "Actual 1"],
        color_continuous_scale="Blues",
        aspect="auto"
    )

    fig.update_layout(
        coloraxis_showscale=False,
        height=390
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("ROC curves")

    fig = go.Figure()

    for name, prob in probabilities.items():

        fpr, tpr, _ = roc_curve(
            y_test,
            prob
        )

        auc = roc_auc_score(
            y_test,
            prob
        )

        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} (AUC {auc:.2f})"
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random baseline",
            line=dict(
                dash="dash",
                color="#94A3B8"
            )
        )
    )

    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=470
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    if chosen_model == "Random Forest":

        rf = models[chosen_model].named_steps["model"]

        importance = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": rf.feature_importances_
        }).sort_values("Importance")

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest feature importance",
            color="Importance",
            color_continuous_scale=[
                "#9BD8D0",
                "#3455A4"
            ]
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.caption(
        "Metrics are calculated on the held-out test set. "
        "A high score does not establish clinical reliability."
    )


# ------------------------------ Prediction ------------------------------
elif page == "Prediction":

    hero(
        "INTERACTIVE CLASSIFICATION",
        "Diabetes Prediction",
        "Enter the eight dataset features and select a trained model "
        "to generate an educational prediction."
    )

    st.warning(
        "This tool is for learning and demonstration only. "
        "It does not diagnose diabetes, assess personal medical risk, "
        "or replace a qualified healthcare professional."
    )

    with st.form("prediction_form"):

        st.subheader("Enter feature values")

        c1, c2 = st.columns(2)

        with c1:

            pregnancies = st.number_input(
                "Pregnancies",
                min_value=0,
                max_value=20,
                value=1,
                step=1
            )

            glucose = st.number_input(
                "Glucose",
                min_value=0.0,
                max_value=300.0,
                value=120.0,
                step=1.0
            )

            blood_pressure = st.number_input(
                "Blood Pressure",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0
            )

            skin_thickness = st.number_input(
                "Skin Thickness",
                min_value=0.0,
                max_value=100.0,
                value=20.0,
                step=1.0
            )

        with c2:

            insulin = st.number_input(
                "Insulin",
                min_value=0.0,
                max_value=900.0,
                value=80.0,
                step=1.0
            )

            bmi = st.number_input(
                "BMI",
                min_value=0.0,
                max_value=80.0,
                value=28.0,
                step=0.1
            )

            pedigree = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                max_value=3.0,
                value=0.5,
                step=0.01
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=30,
                step=1
            )

        selected_model = st.selectbox(
            "Choose prediction model",
            list(models.keys()),
            index=list(models.keys()).index(best_model_name)
        )

        submitted = st.form_submit_button(
            "✨ Run Prediction",
            use_container_width=True,
            type="primary"
        )

    if submitted:

        new_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": pedigree,
            "Age": age
        }], columns=FEATURES)

        for col in ZERO_AS_MISSING:

            new_data[col] = new_data[col].replace(
                0,
                np.nan
            )

        model = models[selected_model]

        predicted_class = int(
            model.predict(new_data)[0]
        )

        estimated_probability = float(
            model.predict_proba(new_data)[0, 1]
        )

        st.markdown("---")
        st.subheader("Prediction result")

        r1, r2 = st.columns([1, 1])

        with r1:

            if predicted_class == 1:

                st.error("Model output: Class 1")

                st.markdown(
                    "The selected model classified this input "
                    "into **Outcome 1**."
                )

            else:

                st.success("Model output: Class 0")

                st.markdown(
                    "The selected model classified this input "
                    "into **Outcome 0**."
                )

        with r2:

            st.metric(
                "Model-estimated probability for Class 1",
                f"{estimated_probability:.1%}"
            )

            st.progress(
                estimated_probability
            )

        st.caption(
            f"Model used: {selected_model}. "
            "The probability is a model output, not a personal medical risk estimate."
        )

        with st.expander("Review submitted values"):

            st.dataframe(
                new_data,
                hide_index=True,
                use_container_width=True
            )


# ------------------------------ Footer ------------------------------
st.markdown("---")

st.markdown(
    '<div class="small-muted">'
    'Diabetes Prediction & Analytics · Educational project · '
    'Predictions are not medical diagnoses.'
    '</div>',
    unsafe_allow_html=True
)
