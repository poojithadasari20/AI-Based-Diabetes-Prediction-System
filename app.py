import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/diabetes_random_forest.pkl")

# Page configuration
st.set_page_config(
    page_title="AI Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# Title
st.title("🩺 AI-Based Diabetes Prediction System")

st.write(
    "Enter the health information below to estimate the diabetes risk "
    "using a trained Random Forest machine learning model."
)

st.warning(
    "This application is for educational purposes only and is not a medical diagnosis."
)

st.divider()

# ==========================================
# USER INPUTS
# ==========================================

st.subheader("Patient Health Information")

col1, col2, col3 = st.columns(3)

with col1:
    high_bp = st.selectbox(
        "High Blood Pressure",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    high_chol = st.selectbox(
        "High Cholesterol",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    chol_check = st.selectbox(
        "Cholesterol Check in Last 5 Years",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=80.0,
        value=25.0,
        step=0.1
    )

    smoker = st.selectbox(
        "Smoker",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    stroke = st.selectbox(
        "History of Stroke",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    heart_disease = st.selectbox(
        "Heart Disease or Heart Attack",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

with col2:
    phys_activity = st.selectbox(
        "Physical Activity",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    fruits = st.selectbox(
        "Consumes Fruits Regularly",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    veggies = st.selectbox(
        "Consumes Vegetables Regularly",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    alcohol = st.selectbox(
        "Heavy Alcohol Consumption",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    healthcare = st.selectbox(
        "Has Healthcare Coverage",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    no_doc_cost = st.selectbox(
        "Could Not See Doctor Due to Cost",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    gen_health = st.slider(
        "General Health",
        min_value=1,
        max_value=5,
        value=3,
        help="1 = Excellent, 5 = Poor"
    )

with col3:
    ment_health = st.slider(
        "Mental Health (Days Unwell)",
        min_value=0,
        max_value=30,
        value=0
    )

    phys_health = st.slider(
        "Physical Health (Days Unwell)",
        min_value=0,
        max_value=30,
        value=0
    )

    diff_walk = st.selectbox(
        "Difficulty Walking",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    sex = st.selectbox(
        "Sex",
        [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    age = st.slider(
        "Age Category",
        min_value=1,
        max_value=13,
        value=5
    )

    education = st.slider(
        "Education Level",
        min_value=1,
        max_value=6,
        value=4
    )

    income = st.slider(
        "Income Level",
        min_value=1,
        max_value=8,
        value=5
    )


# ==========================================
# PREDICTION
# ==========================================

st.divider()

if st.button("🔍 Predict Diabetes Risk", type="primary"):

    input_data = pd.DataFrame([{
        "HighBP": high_bp,
        "HighChol": high_chol,
        "CholCheck": chol_check,
        "BMI": bmi,
        "Smoker": smoker,
        "Stroke": stroke,
        "HeartDiseaseorAttack": heart_disease,
        "PhysActivity": phys_activity,
        "Fruits": fruits,
        "Veggies": veggies,
        "HvyAlcoholConsump": alcohol,
        "AnyHealthcare": healthcare,
        "NoDocbcCost": no_doc_cost,
        "GenHlth": gen_health,
        "MentHlth": ment_health,
        "PhysHlth": phys_health,
        "DiffWalk": diff_walk,
        "Sex": sex,
        "Age": age,
        "Education": education,
        "Income": income
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    risk_percentage = probability * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Higher predicted diabetes risk")
    else:
        st.success("✅ Lower predicted diabetes risk")

    st.metric(
        "Predicted Probability",
        f"{risk_percentage:.2f}%"
    )

    st.info(
        "The probability is produced by the machine-learning model and "
        "should not be interpreted as a clinical diagnosis."
    )
