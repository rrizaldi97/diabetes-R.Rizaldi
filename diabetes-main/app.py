import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("diabetes-main/diabetes_xgb.pkl")

# ---- Custom CSS untuk tampilan lebih bagus ----
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .title {
        text-align: center;
        color: white;
        font-size: 40px;
        font-weight: 700;
        padding-bottom: 15px;
    }
    .card {
        background-color: #1e222a;
        padding: 25px;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0px 2px 10px rgba(255,255,255,0.07);
    }
    .pred-btn button {
        width: 100%;
        height: 55px;
        font-size: 20px;
        font-weight: 600;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ---- Judul ----
st.markdown('<div class="title">Prediksi Diabetes - XGBoost</div>', unsafe_allow_html=True)

# ---- Input Section ----
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose", 0, 300)
    bp = st.number_input("Blood Pressure", 0, 200)
    skin = st.number_input("Skin Thickness", 0, 100)

with col2:
    insulin = st.number_input("Insulin", 0, 900)
    bmi = st.number_input("BMI", 0.0, 70.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 5.0)
    age = st.number_input("Age", 1, 120)

st.markdown('</div>', unsafe_allow_html=True)

# ---- Tombol Prediksi ----
st.markdown('<div class="pred-btn">', unsafe_allow_html=True)
pred_btn = st.button("🔍 Prediksi Sekarang")
st.markdown('</div>', unsafe_allow_html=True)

# ---- Hasil Prediksi ----
if pred_btn:
    data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    pred = model.predict(data)[0]

    st.markdown('<div class="card">', unsafe_allow_html=True)

    if pred == 1:
        st.error("⚠ Hasil: Berisiko Diabetes")
    else:
        st.success("✔ Hasil: Tidak Berisiko Diabetes")

    st.markdown('</div>', unsafe_allow_html=True)
