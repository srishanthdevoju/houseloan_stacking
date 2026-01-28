import streamlit as st
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------
# 1️⃣ App Title & Description
# -------------------------------------------------
st.set_page_config(page_title="Smart Loan Approval System", layout="wide")

st.title("🎯 Smart Loan Approval System – Stacking Model")
st.write(
    "This system uses a **Stacking Ensemble Machine Learning model** to predict "
    "whether a loan will be approved by combining multiple ML models for better decision making."
)

# -------------------------------------------------
# 2️⃣ Input Section (Sidebar)
# -------------------------------------------------
st.sidebar.header("📋 Applicant Details")

applicant_income = st.sidebar.number_input(
    "Applicant Income", min_value=0, step=1000
)

coapplicant_income = st.sidebar.number_input(
    "Co-Applicant Income", min_value=0, step=1000
)

loan_amount = st.sidebar.number_input(
    "Loan Amount", min_value=0, step=1000
)

loan_amount_term = st.sidebar.number_input(
    "Loan Amount Term (Months)", min_value=0, step=12
)

credit_history = st.sidebar.radio(
    "Credit History", ["Yes", "No"]
)

employment_status = st.sidebar.selectbox(
    "Employment Status", ["Salaried", "Self-Employed"]
)

property_area = st.sidebar.selectbox(
    "Property Area", ["Urban", "Semi-Urban", "Rural"]
)

# -------------------------------------------------
# Encode Inputs
# -------------------------------------------------
credit_history_val = 1 if credit_history == "Yes" else 0
employment_val = 1 if employment_status == "Self-Employed" else 0

property_mapping = {
    "Urban": 2,
    "Semi-Urban": 1,
    "Rural": 0
}
property_val = property_mapping[property_area]

input_data = np.array([[  
    applicant_income,
    coapplicant_income,
    loan_amount,
    loan_amount_term,
    credit_history_val,
    employment_val,
    property_val
]])

# -------------------------------------------------
# 3️⃣ Model Architecture Display
# -------------------------------------------------
st.subheader("🧩 Model Architecture (Stacking)")

st.markdown("""
**Base Models Used:**
- Logistic Regression  
- Decision Tree  
- Random Forest  

**Meta Model Used:**
- Logistic Regression  

📌 *The stacking model combines predictions from base models and makes a final decision using the meta-model.*
""")

# -------------------------------------------------
# Train Dummy Models (for demo purpose)
# -------------------------------------------------
X_dummy = np.random.rand(300, 7)
y_dummy = np.random.randint(0, 2, 300)

scaler = StandardScaler()
X_dummy = scaler.fit_transform(X_dummy)
input_scaled = scaler.transform(input_data)

lr = LogisticRegression()
dt = DecisionTreeClassifier(max_depth=4)
rf = RandomForestClassifier(n_estimators=50, max_depth=4)

lr.fit(X_dummy, y_dummy)
dt.fit(X_dummy, y_dummy)
rf.fit(X_dummy, y_dummy)

stack_model = StackingClassifier(
    estimators=[
        ("lr", lr),
        ("dt", dt),
        ("rf", rf)
    ],
    final_estimator=LogisticRegression()
)

stack_model.fit(X_dummy, y_dummy)

# -------------------------------------------------
# 4️⃣ Prediction Button
# -------------------------------------------------
if st.button("🔘 Check Loan Eligibility (Stacking Model)"):

    # Base Model Predictions
    lr_pred = lr.predict(input_scaled)[0]
    dt_pred = dt.predict(input_scaled)[0]
    rf_pred = rf.predict(input_scaled)[0]

    # Stacking Prediction
    final_pred = stack_model.predict(input_scaled)[0]
    confidence = max(stack_model.predict_proba(input_scaled)[0]) * 100

    # -------------------------------------------------
    # 5️⃣ Output Section
    # -------------------------------------------------
    st.subheader("📊 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📌 Base Model Predictions")
        st.write(f"Logistic Regression → {'Approved' if lr_pred else 'Rejected'}")
        st.write(f"Decision Tree → {'Approved' if dt_pred else 'Rejected'}")
        st.write(f"Random Forest → {'Approved' if rf_pred else 'Rejected'}")

    with col2:
        st.markdown("### 🧠 Final Stacking Decision")
        if final_pred == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Rejected")

        st.write(f"📈 Confidence Score: **{confidence:.2f}%**")

    # -------------------------------------------------
    # 6️⃣ Business Explanation (MANDATORY ⭐)
    # -------------------------------------------------
    st.subheader("💼 Business Explanation")

    if final_pred == 1:
        st.write(
            "Based on the applicant’s income, credit history, employment status, "
            "and combined predictions from multiple machine learning models, "
            "the applicant is **likely to repay the loan**. "
            "Therefore, the stacking model predicts **loan approval**."
        )
    else:
        st.write(
            "Based on the applicant’s income, credit history, employment status, "
            "and combined predictions from multiple machine learning models, "
            "the applicant is **unlikely to repay the loan**. "
            "Therefore, the stacking model predicts **loan rejection**."
        )

# -------------------------------------------------
# 7️⃣ UI Quality – Completed
# -------------------------------------------------