
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Diabetes Risk Classification",
    page_icon="🩺",
    layout="wide"
)

# 2. THE TRAINED MODEL
@st.cache_resource
def load_model():
    return joblib.load("classification_model.joblib")

model = load_model()

# 3. APP DESIGN
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Main background and font */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #111827 !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }

    .stApp {
        background-color: #111827 !important;
        color: #F9FAFB !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }

    /* Main content background */
    [data-testid="stMain"] {
        background-color: #111827 !important;
    }

    /* Apply font throughout the application */
    .stApp p,
    .stApp label,
    .stApp li,
    .stApp input,
    .stApp button,
    .stApp textarea,
    .stApp [data-testid="stMarkdownContainer"] {
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }

    /* Streamlit header */
    [data-testid="stHeader"],
    .stAppHeader {
        background-color: #111827 !important;
    }

    [data-testid="stDecoration"] {
        background-color: #111827 !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    /* Page spacing */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
    }

    [data-testid="stVerticalBlock"] {
        gap: 0.65rem;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #93C5FD !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
        font-weight: 700 !important;
    }

    h1 {
        font-size: 2.5rem !important;
        margin-bottom: 0.4rem !important;
    }

    h2 {
        font-size: 1.7rem !important;
        margin-top: 0.5rem !important;
        margin-bottom: 0.3rem !important;
    }

    h3 {
        font-size: 1.25rem !important;
        margin-top: 0.4rem !important;
        margin-bottom: 0.2rem !important;
    }

    /* General text */
    .stApp p,
    .stApp li,
    .stApp label {
        color: #F9FAFB !important;
    }

    /* Sidebar background */
    [data-testid="stSidebar"] {
        background-color: #0B1220 !important;
    }

    [data-testid="stSidebar"] > div {
        background-color: #0B1220 !important;
    }

    /* Sidebar text */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] label {
        color: #D1D5DB !important;
        font-size: 0.85rem !important;
        line-height: 1.5 !important;
    }

    /* Sidebar headings */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #93C5FD !important;
    }

    [data-testid="stSidebar"] h1 {
        font-size: 1.25rem !important;
    }

    [data-testid="stSidebar"] h2 {
        font-size: 1.1rem !important;
    }

    [data-testid="stSidebar"] h3 {
        font-size: 0.95rem !important;
    }

    /* Sidebar arrow and collapse button */
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"] button {
        background-color: #1F2937 !important;
        color: #93C5FD !important;
        border: 1px solid #374151 !important;
        border-radius: 6px !important;
    }

    [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebarCollapsedControl"] button svg {
        color: #93C5FD !important;
        stroke: #93C5FD !important;
    }

    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover {
        background-color: #374151 !important;
    }

    /* Input labels */
    [data-testid="stWidgetLabel"] p {
        color: #F9FAFB !important;
        font-weight: 500 !important;
    }

    /* Input fields */
    [data-testid="stNumberInput"] input {
        color: #F9FAFB !important;
        background-color: #1F2937 !important;
        border: 1px solid #4B5563 !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }

    [data-testid="stNumberInput"] button {
        color: #F9FAFB !important;
        background-color: #1F2937 !important;
        border-color: #4B5563 !important;
    }

    /* Input focus */
    [data-testid="stNumberInput"] input:focus {
        border-color: #60A5FA !important;
        box-shadow: 0 0 0 1px #60A5FA !important;
    }

    /* Information boxes */
    [data-testid="stAlert"] {
        background-color: #1E3A5F !important;
        border: 1px solid #315B85 !important;
        border-radius: 8px;
    }

    [data-testid="stAlert"] p {
        color: #F9FAFB !important;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        height: 42px;
        color: #F9FAFB !important;
        background-color: #1F2937 !important;
        border: 1px solid #4B5563 !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        border-color: #60A5FA !important;
        color: #93C5FD !important;
    }

    /* Predict button */
    .stButton > button[kind="primary"] {
        background-color: #0F766E !important;
        border-color: #0F766E !important;
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #115E59 !important;
        border-color: #115E59 !important;
        color: #FFFFFF !important;
    }

    /* Metric card */
    [data-testid="stMetric"] {
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        padding: 16px;
        border-radius: 10px;
    }

    [data-testid="stMetricLabel"] p {
        color: #D1D5DB !important;
    }

    [data-testid="stMetricValue"] {
        color: #93C5FD !important;
    }

    /* Progress bar */
    [data-testid="stProgressBar"] > div {
        background-color: #374151 !important;
    }

    [data-testid="stProgressBar"] > div > div {
        background-color: #14B8A6 !important;
    }

    /* Captions */
    [data-testid="stCaptionContainer"] p {
        color: #9CA3AF !important;
    }

    /* Result container */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        border-radius: 10px;
    }

    /* Divider spacing and colour */
    hr {
        border-color: #374151 !important;
        margin-top: 0.4rem !important;
        margin-bottom: 0.4rem !important;
    }

    </style>
    """, unsafe_allow_html=True)

# 4. SIDEBAR
st.sidebar.title("About This Application")

st.sidebar.write("""
This application uses a Logistic Regression model
trained on the Pima Indians Diabetes dataset to
classify the likelihood of diabetes based on
patient information.
""")

st.sidebar.markdown("---")

st.sidebar.subheader("Model Information")

st.sidebar.write("""
- **Algorithm:** Logistic Regression
- **Dataset:** Pima Indians Diabetes
- **Output:** Diabetes / No Diabetes
- **Probability:** Estimated probability of diabetes
""")

st.sidebar.markdown("---")

st.sidebar.subheader("How to Use")

st.sidebar.write("""
1. Enter the patient's information.
2. Click the Predict button.
3. Review the classification result.
4. Use Clear Inputs to reset the fields.
""")

st.sidebar.markdown("---")

st.sidebar.subheader("Important Disclaimer")

st.sidebar.write("""
This application is for educational and demonstration
purposes only. Predictions are not medical diagnoses
and should not replace professional medical advice.

If concerned about the risk of diabetes, please
consult a healthcare professional.
""")

# 5. APP TITLE AND DESCRIPTION
st.markdown("**HEALTH ANALYTICS | MACHINE LEARNING**")

st.title("🩺 Diabetes Risk Classification")

st.write("""
This application uses a Machine Learning classification model
to estimate the likelihood of diabetes based on eight clinical
measurements.
""")

st.info("Enter the patient's information below and click Predict to generate a classification result.")

# 6. INITIALIZE INPUT VALUES
default_values = {
    "pregnancies": 2,
    "age": 45,
    "glucose": 150.0,
    "blood_pressure": 70.0,
    "bmi": 33.0,
    "skin_thickness": 30.0,
    "insulin": 120.0,
    "diabetes_pedigree": 0.5
}

clear_values = {
    "pregnancies": 0,
    "age": 0,
    "glucose": 0.0,
    "blood_pressure": 0.0,
    "bmi": 0.0,
    "skin_thickness": 0.0,
    "insulin": 0.0,
    "diabetes_pedigree": 0.0
}

for key, value in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = value

# 7. PATIENT INPUT FIELDS
st.header("Patient Information")

st.subheader("Personal Information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Number of Pregnancies",
        min_value=0,
        max_value=20,
        step=1,
        key="pregnancies"
    )

with col2:
    age = st.number_input(
        "Age (years)",
        min_value=0,
        max_value=120,
        step=1,
        key="age"
    )

st.subheader("Blood Measurements")

col1, col2 = st.columns(2)

with col1:
    glucose = st.number_input(
        "Glucose (mg/dL)",
        min_value=0.0,
        max_value=500.0,
        step=1.0,
        key="glucose"
    )

with col2:
    blood_pressure = st.number_input(
        "Blood Pressure (mm Hg)",
        min_value=0.0,
        max_value=300.0,
        step=1.0,
        key="blood_pressure"
    )

st.subheader("Body Measurements")

col1, col2 = st.columns(2)

with col1:
    bmi = st.number_input(
        "BMI (kg/m²)",
        min_value=0.0,
        max_value=150.0,
        step=0.1,
        key="bmi"
    )

    skin_thickness = st.number_input(
        "Skin Thickness (mm)",
        min_value=0.0,
        max_value=150.0,
        step=1.0,
        key="skin_thickness"
    )

with col2:
    insulin = st.number_input(
        "Insulin (µU/mL)",
        min_value=0.0,
        max_value=3000.0,
        step=1.0,
        key="insulin"
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        step=0.01,
        key="diabetes_pedigree"
    )

st.info("""
**Note:** For Glucose, Blood Pressure, Skin Thickness,
Insulin and BMI, entering 0 will be treated as a missing
value and replaced with the median from the training data.
Pregnancies = 0 is accepted as a valid value.
""")

# 8. CLEAR INPUTS
def clear_inputs():
    for key, value in clear_values.items():
        st.session_state[key] = value

# 9. PREDICTION BUTTON
col1, col2 = st.columns(2)

with col1:
    predict_button = st.button(
        "🩺 Predict",
        type="primary",
        use_container_width=True
    )

with col2:
    st.button(
        "Clear Inputs",
        on_click=clear_inputs,
        use_container_width=True
    )

if predict_button:
    if age < 21:
        st.warning("Please enter a valid patient age of 21 or older before predicting.")
    else:
        input_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": diabetes_pedigree,
            "Age": age
        }])

        zero_as_missing = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        input_data[zero_as_missing] = input_data[zero_as_missing].replace(0, np.nan)

        # Check the number of missing measurements
        missing_count = int(input_data[zero_as_missing].isna().sum(axis=1).iloc[0])

        if missing_count >= 3:
            st.warning(
                f"{missing_count} of 5 measurements are missing. "
                "The result is based mostly on median values and may be unreliable."
            )

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        # 10. DISPLAY RESULTS
        st.markdown("---")
        st.header("Prediction Result")

        with st.container(border=True):
            if prediction == 1:
                st.error("**Prediction: Diabetes**")
            else:
                st.success("**Prediction: No Diabetes**")

            st.subheader("Estimated Probability of Diabetes")

            st.metric(
                label="Probability",
                value=f"{probability:.1%}"
            )

            st.progress(float(probability))

            st.caption("""
            This probability represents the model's estimated
            probability of classifying the patient as having diabetes.
            """)

# 11. FOOTER
st.caption("BDA700 Health Analytics | Machine Learning Classification App")
