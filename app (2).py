import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("breast_cancer_random_forest.pkl")

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

# ---------- Custom CSS ----------
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
}
h1 {
    color: #d6336c;
}
</style>
""", unsafe_allow_html=True)

# ---------- Title ----------
st.markdown("<h1>🩺 Breast Cancer Prediction System</h1>", unsafe_allow_html=True)
st.write("Provide tumor measurements to predict whether it is **Benign** or **Malignant**.")

# ---------- Input Section ----------
st.markdown("### 📥 Input Features")
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    mean_radius = st.slider("Mean Radius", 0.0, 30.0, 14.0)
    mean_texture = st.slider("Mean Texture", 0.0, 40.0, 19.0)
    mean_perimeter = st.slider("Mean Perimeter", 0.0, 200.0, 90.0)
    mean_area = st.slider("Mean Area", 0.0, 2500.0, 600.0)

with col2:
    mean_smoothness = st.slider("Mean Smoothness", 0.0, 0.2, 0.09)
    mean_compactness = st.slider("Mean Compactness", 0.0, 0.4, 0.1)
    mean_concavity = st.slider("Mean Concavity", 0.0, 0.5, 0.08)
    mean_concave_points = st.slider("Mean Concave Points", 0.0, 0.3, 0.05)

with col3:
    mean_symmetry = st.slider("Mean Symmetry", 0.0, 0.4, 0.18)
    mean_fractal_dimension = st.slider("Mean Fractal Dimension", 0.0, 0.15, 0.06)

st.markdown('</div>', unsafe_allow_html=True)

# Remaining unused features filled with zeros
other_features = [0.0] * 20

input_data = np.array([
    mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness,
    mean_compactness, mean_concavity, mean_concave_points,
    mean_symmetry, mean_fractal_dimension
] + other_features).reshape(1, -1)

# ---------- Prediction ----------
st.markdown("### 🔍 Prediction Result")

if st.button("Predict Tumor Type"):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]

    st.markdown('<div class="card">', unsafe_allow_html=True)

    if prediction == 0:
        st.success("✅ **Benign Tumor**")
    else:
        st.error("⚠️ **Malignant Tumor**")

    st.write("### 📊 Prediction Confidence")
    st.write("Benign")
    st.progress(int(proba[0] * 100))
    st.write(f"{proba[0]*100:.2f}%")

    st.write("Malignant")
    st.progress(int(proba[1] * 100))
    st.write(f"{proba[1]*100:.2f}%")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------- Footer ----------
st.markdown("---")
st.markdown("💡 *Built with Streamlit & Random Forest*")
