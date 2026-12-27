from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)
from sklearn.model_selection import train_test_split

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CrediGuide AI | Credit Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fb;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101b35 0%, #17294b 100%);
}

[data-testid="stSidebar"] * {
    color: #eaf0ff !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,0.045);
    border-radius: 9px;
    padding: 10px;
    margin-bottom: 7px;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #14213d;
    margin-bottom: 2px;
}

.subtitle {
    color: #718096;
    font-size: 14px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(115deg, #14213d, #244a85);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(20,33,61,0.13);
}

.hero h1 {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #d5e2ff;
    font-size: 14px;
    margin-top: 9px;
}

.metric-card {
    background: white;
    border: 1px solid #e7edf5;
    border-radius: 15px;
    padding: 21px;
    min-height: 125px;
    box-shadow: 0 3px 12px rgba(20,33,61,0.04);
}

.metric-label {
    color: #718096;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #14213d;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    color: #16a085;
    font-size: 12px;
    margin-top: 5px;
}

.section-heading {
    color: #14213d;
    font-size: 19px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 12px;
}

.info-card {
    background: white;
    border: 1px solid #e7edf5;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
}

.result-good {
    background: #e8f8ef;
    border: 1px solid #b8ebcb;
    border-radius: 14px;
    padding: 23px;
    color: #137547;
    text-align: center;
}

.result-poor {
    background: #fff0ed;
    border: 1px solid #ffd0c7;
    border-radius: 14px;
    padding: 23px;
    color: #b33d32;
    text-align: center;
}

div.stButton > button {
    background: linear-gradient(90deg, #315bea, #6246d9);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 11px 22px;
    font-weight: 700;
    width: 100%;
    min-height: 45px;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #244bd1, #5036c4);
    color: white;
    border: none;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #e7edf5;
    border-radius: 12px;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}


/* FIX MAIN PAGE TEXT VISIBILITY */

[data-testid="stAppViewContainer"] .stMarkdown,
[data-testid="stAppViewContainer"] .stMarkdown p,
[data-testid="stAppViewContainer"] .stMarkdown li,
[data-testid="stAppViewContainer"] .stMarkdown h1,
[data-testid="stAppViewContainer"] .stMarkdown h2,
[data-testid="stAppViewContainer"] .stMarkdown h3,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
    color: #263550 !important;
}

/* Make headings darker */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3 {
    color: #14213d !important;
    font-weight: 750;
}

/* Make normal text readable */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li {
    color: #45546b !important;
}

/* Keep sidebar text white */
[data-testid="stSidebar"] * {
    color: #eaf0ff !important;
}


/* FIX HERO BANNER TEXT */
.hero h1,
.hero p {
    color: #ffffff !important;
}

/* FIX SIDEBAR BRANDING */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #ffffff !important;
}

/* FIX SIDEBAR NAVIGATION */
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label span {
    color: #eaf0ff !important;
}

/* SELECTED NAVIGATION */
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* KEEP MAIN PAGE HEADINGS DARK */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3 {
    color: #14213d !important;
}

/* KEEP MAIN PAGE PARAGRAPHS READABLE */
[data-testid="stAppViewContainer"] .stMarkdown p,
[data-testid="stAppViewContainer"] .stMarkdown li {
    color: #45546b !important;
}


/* FINAL HERO BANNER TEXT FIX */
[data-testid="stAppViewContainer"] .hero h1,
[data-testid="stAppViewContainer"] .hero p,
[data-testid="stAppViewContainer"] .hero div {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Ensure banner text stays bright */
[data-testid="stAppViewContainer"] .hero {
    color: #ffffff !important;
}

/* Dashboard metric labels */
.metric-label {
    color: #64748b !important;
}

.metric-value {
    color: #14213d !important;
}

.metric-note {
    color: #16866f !important;
}


/* FIX ALL BUTTON TEXT */
.stButton button,
.stButton button p,
.stButton button span,
.stDownloadButton button,
.stDownloadButton button p,
.stDownloadButton button span {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* FIX STREAMLIT INFO, WARNING AND SUCCESS BOXES */
[data-testid="stAlert"],
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #ffffff !important;
}

/* CUSTOM INFORMATION CARDS */
.info-card,
.info-card p,
.info-card b {
    color: #263550 !important;
}

/* DARK BOXES WITH LIGHT TEXT */
[data-testid="stAlert"] {
    border-radius: 12px !important;
}

/* FIX CAPTIONS */
[data-testid="stCaptionContainer"] p {
    color: #64748b !important;
}

/* FIX INPUT LABELS */
[data-testid="stWidgetLabel"] p {
    color: #263550 !important;
    font-weight: 600 !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL AND DATA ----------------

MODEL_PATH = "model/credit_model.pkl"
DATA_PATH = "dataset/credit_data.csv"

if not os.path.exists(MODEL_PATH) or not os.path.exists(DATA_PATH):
    st.error("Required files not found. Please run train_model.py first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
df = load_data()

if "creditworthy" not in df.columns:
    st.error("Dataset is missing the creditworthy target column.")
    st.stop()

X = df.drop("creditworthy", axis=1)
y = df["creditworthy"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_prob)


# ---------------- REUSABLE METRIC CARD ----------------

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("""
    <div style="padding:12px 5px 25px 5px;">
        <div style="font-size:30px;">💳</div>
        <div style="font-size:23px;font-weight:800;color:white;">
            CrediGuide AI
        </div>
        <div style="font-size:11px;color:#a9bddf;">
            SMART CREDIT INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### MAIN MENU")

    page = st.radio(
    "Navigation",
    [
        "Dashboard",
        "Credit Prediction",
        "Model Analytics",
        "About Project"
    ],
    label_visibility="collapsed"
)

    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.success("Machine Learning Model Loaded")

    st.markdown("""
    <div style="font-size:11px;color:#a9bddf;margin-top:30px;">
        CrediGuide AI v1.0<br>
        Educational ML Project<br><br>
        Built with Python & Streamlit
    </div>
    """, unsafe_allow_html=True)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Credit Intelligence Dashboard</h1>
        <p>Monitor credit profiles, explore financial data and understand
        machine learning performance.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-title">Overview</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Your model performance at a glance</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL RECORDS", f"{len(df):,}", "Dataset size")

    with c2:
        metric_card("MODEL ACCURACY", f"{accuracy*100:.1f}%", "Test dataset")

    with c3:
        metric_card("INPUT FEATURES", str(X.shape[1]), "Financial indicators")

    with c4:
        good_count = int((df["creditworthy"] == 1).sum())
        metric_card("GOOD PROFILES", f"{good_count:,}", "Dataset category")

    st.markdown('<div class="section-heading">Dataset Insights</div>',
                unsafe_allow_html=True)

    chart1, chart2 = st.columns(2)

    with chart1:
        st.markdown("**Creditworthiness Distribution**")

        counts = df["creditworthy"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(
            ["Poor Credit", "Good Credit"],
            [counts.get(0, 0), counts.get(1, 0)],
            color=["#f07878", "#4278e8"],
            width=0.55
        )
        ax.set_ylabel("Number of Records")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart2:
        st.markdown("**Monthly Income Overview**")

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(df["monthly_income"], bins=20, color="#4278e8",
                edgecolor="white")
        ax.set_xlabel("Monthly Income (₹)")
        ax.set_ylabel("Frequency")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown('<div class="section-heading">Recent Dataset Records</div>',
                unsafe_allow_html=True)

    st.dataframe(df.head(8), use_container_width=True, hide_index=True)

    st.caption(
        "Note: This project uses synthetic educational data, "
        "not actual bank or customer records."
    )


# ---------------- CREDIT PREDICTION ----------------

elif page == "Credit Prediction":

    st.markdown('<div class="main-title">Credit Risk Assessment</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Enter financial information to generate a model prediction.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h1>Know Your Credit Profile</h1>
        <p>Enter the financial indicators below and let CrediGuide AI
        analyze the profile.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">01 · Financial Information</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Monthly Income (₹)",
            min_value=1000,
            max_value=1000000,
            value=40000,
            step=1000
        )

        debt = st.number_input(
            "Monthly Debt (₹)",
            min_value=0,
            max_value=500000,
            value=10000,
            step=1000
        )

        utilization = st.slider(
            "Credit Utilization (%)",
            min_value=0,
            max_value=100,
            value=30
        )

    with col2:
        late_payments = st.number_input(
            "Number of Late Payments",
            min_value=0,
            max_value=50,
            value=0
        )

        defaults = st.number_input(
            "Previous Defaults",
            min_value=0,
            max_value=20,
            value=0
        )

        st.markdown("""
        <div class="info-card">
            <b>Why these details?</b><br><br>
            Income, debt, credit utilization and payment history
            are the five indicators used by this educational model.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    if st.button("✦ Analyze Credit Profile", type="primary"):

        input_data = pd.DataFrame([{
            "monthly_income": income,
            "monthly_debt": debt,
            "credit_utilization": utilization,
            "late_payments": late_payments,
            "previous_defaults": defaults
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        good_probability = float(
            probabilities[list(model.classes_).index(1)]
        )

        st.markdown('<div class="section-heading">02 · Analysis Result</div>',
                    unsafe_allow_html=True)

        if prediction == 1:
            st.markdown("""
            <div class="result-good">
                <div style="font-size:35px;">✓</div>
                <h2 style="color:#137547;">Good Creditworthiness</h2>
                <p>The model classified this profile as Good Credit.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-poor">
                <div style="font-size:35px;">!</div>
                <h2 style="color:#b33d32;">Poor Creditworthiness</h2>
                <p>The model classified this profile as Poor Credit.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Model's estimated Good Credit probability")
        st.progress(good_probability)
        st.write(f"**{good_probability*100:.2f}%**")
                # Generate downloadable PDF report
        def generate_credit_report():
            buffer = BytesIO()
            pdf = canvas.Canvas(buffer, pagesize=A4)

            pdf.setTitle("CrediGuide AI Credit Profile Report")

            pdf.setFont("Helvetica-Bold", 20)
            pdf.drawString(50, 790, "CrediGuide AI")

            pdf.setFont("Helvetica", 11)
            pdf.drawString(50, 765, "Credit Profile Analysis Report")
            pdf.drawString(
                50, 740,
                f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}"
            )

            pdf.line(50, 725, 545, 725)

            pdf.setFont("Helvetica-Bold", 14)
            pdf.drawString(50, 690, "Financial Information")

            pdf.setFont("Helvetica", 11)
            details = [
                f"Monthly Income: Rs. {income:,}",
                f"Monthly Debt: Rs. {debt:,}",
                f"Credit Utilization: {utilization}%",
                f"Late Payments: {late_payments}",
                f"Previous Defaults: {defaults}"
            ]

            y = 660
            for detail in details:
                pdf.drawString(60, y, detail)
                y -= 25

            pdf.setFont("Helvetica-Bold", 14)
            pdf.drawString(50, 510, "Prediction Result")

            pdf.setFont("Helvetica", 12)
            result = "Good Creditworthiness" if prediction == 1 else "Poor Creditworthiness"

            pdf.drawString(60, 480, f"Classification: {result}")
            pdf.drawString(
                60, 455,
                f"Good Credit Probability: {good_probability * 100:.2f}%"
            )

            pdf.line(50, 420, 545, 420)

            pdf.setFont("Helvetica-Bold", 10)
            pdf.drawString(50, 390, "Important Disclaimer")

            pdf.setFont("Helvetica", 9)
            pdf.drawString(
                50, 370,
                "This report is generated by an educational machine learning project."
            )
            pdf.drawString(
                50, 355,
                "It is not a real credit score or loan approval."
            )

            pdf.save()
            buffer.seek(0)
            return buffer.getvalue()

        st.download_button(
            label="Download Credit Profile Report (PDF)",
            data=generate_credit_report(),
            file_name="CrediGuide_Credit_Report.pdf",
            mime="application/pdf"
        )

        st.info(
            "This is an educational machine learning prediction, "
            "not a real credit score, loan approval or financial decision."
        )


# ---------------- MODEL ANALYTICS ----------------

elif page == "Model Analytics":

    st.markdown('<div class="main-title">Model Performance Analytics</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Evaluate how the Logistic Regression model performs on test data.</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-heading">Performance Metrics</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("ACCURACY", f"{accuracy*100:.2f}%", "Overall correctness")
    with c2:
        metric_card("PRECISION", f"{precision*100:.2f}%", "Positive predictions")
    with c3:
        metric_card("RECALL", f"{recall*100:.2f}%", "Positive cases detected")
    with c4:
        metric_card("F1 SCORE", f"{f1*100:.2f}%", "Precision-recall balance")

    st.markdown('<div class="section-heading">ROC-AUC Score</div>',
                unsafe_allow_html=True)
    metric_card("ROC-AUC", f"{auc:.3f}", "Class separation metric")

    st.markdown('<div class="section-heading">Model Evaluation</div>',
                unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        st.markdown("**Confusion Matrix**")

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Poor", "Good"],
            yticklabels=["Poor", "Good"],
            linewidths=1,
            ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown("**Logistic Regression Coefficients**")

        coefficients = model.named_steps["classifier"].coef_[0]

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": coefficients
        }).sort_values("Importance")

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.barh(
            importance["Feature"],
            importance["Importance"],
            color="#5279e7"
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Coefficient")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.caption(
        "Coefficient direction and magnitude describe the fitted model, "
        "not causal effects. Results are based on synthetic data."
    )
# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About CrediGuide AI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h1>CrediGuide AI 💳</h1>
        <p>Smart Creditworthiness Prediction Using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write("""
    CrediGuide AI is a machine learning-based educational project
    designed to analyze financial indicators and predict creditworthiness.

    It uses Logistic Regression to classify financial profiles
    into Good Creditworthiness and Poor Creditworthiness.
    """)

    st.markdown("### Project Objectives")

    st.markdown("""
    - Analyze financial information.
    - Predict creditworthiness using Machine Learning.
    - Evaluate model performance.
    - Display results through an interactive dashboard.
    - Generate downloadable PDF reports.
    """)

    st.markdown("### Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("**Python**")
        st.caption("Programming Language")

    with tech2:
        st.markdown("**Scikit-learn**")
        st.caption("Machine Learning")

    with tech3:
        st.markdown("**Streamlit**")
        st.caption("Web Dashboard")

    st.markdown("### Machine Learning Algorithm")

    st.info(
        "Logistic Regression is used for binary classification "
        "of creditworthiness."
    )

    st.markdown("### Dataset Information")

    st.write(f"Total records: {len(df)}")
    st.write(f"Input features: {X.shape[1]}")
    st.write("Training/testing split: 80% / 20%")

    st.warning(
        "This project uses synthetic educational data. "
        "It is not a real banking credit assessment system."
    )

    st.markdown("### Internship Project")

    st.write("Organization: CodeAlpha")
    st.write("Project: Credit Scoring Model")
    st.write("Developer: Prince Yadav")

# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#8793a5;font-size:12px;'>"
    "CrediGuide AI © 2026 | Machine Learning Credit Analysis Project"
    "</div>",
    unsafe_allow_html=True
)
