import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered", initial_sidebar_state="collapsed")

# The model is loaded from disk once (cached). The app NEVER retrains it.
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

# ---------- Option labels (dataset codes -> readable text) ----------
SEX = {"Male": 1, "Female": 0}
CP = {
    "Typical angina": 1,
    "Atypical angina": 2,
    "Non-anginal pain": 3,
    "Asymptomatic (no chest pain)": 4,
}
YES_NO = {"No": 0, "Yes": 1}
RESTECG = {
    "Normal": 0,
    "ST-T wave abnormality": 1,
    "Left ventricular hypertrophy": 2,
}
SLOPE = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
THAL = {"Normal": 3, "Fixed defect": 6, "Reversible defect": 7}

# ---------- Two ready-made examples for the live demo ----------
EXAMPLES = {
    "ex1": dict(age=67, sex="Male", cp="Asymptomatic (no chest pain)", trestbps=160,
                chol=286, fbs="No", restecg="Left ventricular hypertrophy",
                thalach=108, exang="Yes", oldpeak=1.5, slope="Flat", ca=3,
                thal="Normal"),
    "ex2": dict(age=41, sex="Female", cp="Atypical angina", trestbps=130,
                chol=204, fbs="No", restecg="Left ventricular hypertrophy",
                thalach=172, exang="No", oldpeak=1.4, slope="Upsloping", ca=0,
                thal="Normal"),
}
DEFAULTS = EXAMPLES["ex2"]

for key, value in DEFAULTS.items():       # first visit: fill in default values
    st.session_state.setdefault(key, value)


def load_example(name):
    """Button callback: copy an example into the input widgets."""
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value


# ---------- Page header ----------
st.title("❤️ Heart Disease Predictor")
st.write(
    "Enter a patient's clinical measurements to predict whether heart disease is "
    "present. The model is a logistic regression trained on the Cleveland "
    "Heart Disease dataset (303 patients)."
)

with st.expander("About the model (tap to open)"):
    st.write("**Model:** Logistic regression (scikit-learn pipeline: imputation, one-hot encoding, scaling)")
    st.write("**Data:** UCI Heart Disease, Cleveland subset, 303 patients, 13 clinical measurements")
    st.write("**Held-out test set (61 patients):** accuracy 0.852, precision 0.806, "
             "recall 0.893, F1 0.847. It found 25 of 28 patients with disease and gave "
             "6 false alarms among 33 patients without disease.")
    st.warning(
        "**Limitation:** small test set and data from a single clinic. "
        "This is a course project, not a medical device. Do not use it for "
        "real medical decisions."
    )

# ---------- Example buttons ----------
st.subheader("Patient details")
c1, c2 = st.columns(2)
c1.button("Load example 1 (high-risk profile)", on_click=load_example, args=("ex1",),
          use_container_width=True)
c2.button("Load example 2 (low-risk profile)", on_click=load_example, args=("ex2",),
          use_container_width=True)

# ---------- Inputs ----------
col_a, col_b = st.columns(2)
with col_a:
    age = st.number_input("Age (years)", min_value=18, max_value=100, key="age")
    sex = st.selectbox("Sex", list(SEX), key="sex")
    cp = st.selectbox("Chest pain type", list(CP), key="cp")
    trestbps = st.slider("Resting blood pressure (mm Hg)", 80, 220, key="trestbps")
    chol = st.slider("Serum cholesterol (mg/dl)", 100, 600, key="chol")
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", list(YES_NO), key="fbs")
    restecg = st.selectbox("Resting ECG result", list(RESTECG), key="restecg")
with col_b:
    thalach = st.slider("Maximum heart rate achieved (bpm)", 60, 220, key="thalach")
    exang = st.selectbox("Exercise-induced angina", list(YES_NO), key="exang")
    oldpeak = st.slider("ST depression induced by exercise", 0.0, 7.0, step=0.1, key="oldpeak")
    slope = st.selectbox("Slope of peak exercise ST segment", list(SLOPE), key="slope")
    ca = st.slider("Major vessels coloured by fluoroscopy (0-3)", 0, 3, key="ca")
    thal = st.selectbox("Thallium stress test result", list(THAL), key="thal")

# ---------- Predict ----------
if st.button("Predict", type="primary", use_container_width=True):
    # Raw inputs go straight into the saved pipeline (it does the encoding/scaling).
    X = pd.DataFrame([{
        "age": float(age), "sex": float(SEX[sex]), "cp": float(CP[cp]),
        "trestbps": float(trestbps), "chol": float(chol), "fbs": float(YES_NO[fbs]),
        "restecg": float(RESTECG[restecg]), "thalach": float(thalach),
        "exang": float(YES_NO[exang]), "oldpeak": float(oldpeak),
        "slope": float(SLOPE[slope]), "ca": float(ca), "thal": float(THAL[thal]),
    }])
    pred = int(model.predict(X)[0])
    p_disease = float(model.predict_proba(X)[0][1])

    if pred == 1:
        st.error(f"Prediction: Heart disease likely PRESENT  (probability {p_disease:.1%})")
    else:
        st.success(f"Prediction: Heart disease likely ABSENT  (probability of disease {p_disease:.1%})")
    st.progress(p_disease, text=f"Predicted probability of disease: {p_disease:.1%}")
    st.caption(
        "The model labels a patient as 'disease' when this probability is 50% or higher. "
        "Educational use only, not medical advice."
    )
