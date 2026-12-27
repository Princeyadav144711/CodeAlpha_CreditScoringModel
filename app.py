
import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="CrediGuide AI",
    page_icon="💳",
    layout="wide"
)

st.title("💳 CrediGuide AI")
st.caption("Machine Learning Based Creditworthiness Analysis")

MODEL_PATH = "model/credit_model.pkl"
DATA_PATH = "dataset/credit_data.csv"

if not os.path.exists(MODEL_PATH) or not os.path.exists(DATA_PATH):
    st.error("Required files not found. Run train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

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

# Navigation
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Credit Prediction", "Model Analytics"]
)

if page == "Dashboard":

    st.header("Project Dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", len(df))
    c2.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    c3.metric("Features", X.shape[1])

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Creditworthiness Distribution")

    counts = df["creditworthy"].value_counts().sort_index()

    fig, ax = plt.subplots()
    ax.bar(
        ["Poor", "Good"],
        [counts.get(0, 0), counts.get(1, 0)]
    )
    ax.set_ylabel("Number of Records")
    ax.set_title("Credit Profile Distribution")
    st.pyplot(fig)
    plt.close(fig)

elif page == "Credit Prediction":

    st.header("Creditworthiness Prediction")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Monthly Income (₹)", 1000, 1000000, 40000
        )
        debt = st.number_input(
            "Monthly Debt (₹)", 0, 500000, 10000
        )
        utilization = st.slider(
            "Credit Utilization (%)", 0, 100, 30
        )

    with col2:
        late_payments = st.number_input(
            "Late Payments", 0, 50, 0
        )
        defaults = st.number_input(
            "Previous Defaults", 0, 20, 0
        )

    if st.button("Analyze Credit Profile", type="primary"):

        input_data = pd.DataFrame([{
            "monthly_income": income,
            "monthly_debt": debt,
            "credit_utilization": utilization,
            "late_payments": late_payments,
            "previous_defaults": defaults
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        if prediction == 1:
            st.success("Good Creditworthiness")
        else:
            st.warning("Poor Creditworthiness")

        st.metric(
            "Model Confidence",
            f"{max(probabilities) * 100:.2f}%"
        )

        st.caption(
            "Educational prediction only; not a real loan approval."
        )

elif page == "Model Analytics":

    st.header("Machine Learning Model Analytics")

    st.subheader("Performance Metrics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision * 100:.2f}%")
    c3.metric("Recall", f"{recall * 100:.2f}%")
    c4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.metric("ROC-AUC", f"{auc:.3f}")

    st.divider()

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Poor", "Good"],
        yticklabels=["Poor", "Good"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature Importance")

    coefficients = model.named_steps["classifier"].coef_[0]

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": coefficients
    })

    importance["Absolute Importance"] = (
        importance["Importance"].abs()
    )

    importance = importance.sort_values(
        "Absolute Importance"
    )

    fig, ax = plt.subplots()

    ax.barh(
        importance["Feature"],
        importance["Importance"]
    )

    ax.set_title("Logistic Regression Coefficients")
    ax.set_xlabel("Coefficient")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Coefficient magnitude indicates model influence; "
        "the sign indicates direction. These are not causal effects."
    )
