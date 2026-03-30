import streamlit as st
import pickle
import pandas as pd

# ---------------- LOAD MODEL ----------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI Diabetes Predictor", layout="wide")

# ---------------- CUSTOM UI (Dark Theme) ----------------
st.markdown("""
<style>

/* Background */
.main {
    background: linear-gradient(135deg, #0d0d0d, #1e1e2f); /* Dark gradient */
    color: #f5f5f5; /* Light text */
}

/* Title */
h1 {
    text-align: center;
    font-size: 42px;
    color: #00e6e6; /* Bright cyan */
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #cccccc; /* Soft gray */
}

/* Cards */
.card {
    background: #1f1f2e; /* Dark card background */
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 6px 15px rgba(0,0,0,0.6);
    text-align: center;
    transition: 0.3s;
    color: #ffffff; /* White text */
}
.card:hover {
    transform: scale(1.05);
    background: #2a2a3d; /* Slightly lighter on hover */
}

/* Tabs */
button[data-baseweb="tab"] {
    font-size: 16px;
    font-weight: 600;
    color: #00e6e6 !important; /* Cyan tabs */
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0d0d0d;
    color: #f5f5f5;
}

/* Fix sidebar text */
section[data-testid="stSidebar"] * {
    color: #f5f5f5 !important;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #00e676; /* Neon green */
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🧠 AI Diabetes Prediction Dashboard")
st.markdown("<div class='subtitle'>Real-time health risk analysis</div>", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Patient Data")

pregnancies = st.sidebar.slider("Pregnancies", 0, 20, 1)
glucose = st.sidebar.slider("Glucose", 0, 200, 120)
bp = st.sidebar.slider("Blood Pressure", 0, 140, 70)
skin = st.sidebar.slider("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.slider("Insulin", 0, 900, 80)
bmi = st.sidebar.slider("BMI", 0.0, 60.0, 25.0)
dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.sidebar.slider("Age", 10, 100, 30)

# ---------------- FEATURES ----------------
features = pd.DataFrame(
    [[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]],
    columns=['preg', 'plas', 'pres', 'skin', 'test', 'mass', 'pedi', 'age']
)

prediction = model.predict(features)[0]
prob = model.predict_proba(features)[0][1]

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["📊 Prediction", "📈 Insights", "ℹ️ About"])

# ================= TAB 1 =================
with tab1:
    st.subheader("📊 Live Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"<div class='card'>🧪<br><b>Glucose</b><br>{glucose}</div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='card'>⚖️<br><b>BMI</b><br>{bmi}</div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='card'>🎂<br><b>Age</b><br>{age}</div>", unsafe_allow_html=True)

    st.markdown("---")

    # Result Card
    if prediction == 1:
        st.markdown(
            f"<div class='card' style='background:#8b0000; color:#fff;'>⚠️ <b>High Risk</b><br>{prob*100:.2f}% probability</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='card' style='background:#006400; color:#fff;'>✅ <b>Low Risk</b><br>{(1-prob)*100:.2f}% safe</div>",
            unsafe_allow_html=True
        )

    st.progress(int(prob * 100))

# ================= TAB 2 =================
with tab2:
    st.subheader("📈 Feature Overview")

    df = pd.DataFrame({
        "Feature": ["Pregnancies","Glucose","BP","Skin","Insulin","BMI","DPF","Age"],
        "Value": [pregnancies,glucose,bp,skin,insulin,bmi,dpf,age]
    })

    st.bar_chart(df.set_index("Feature"))

# ================= TAB 3 =================
with tab3:
    st.subheader("ℹ️ About App")

    st.markdown("""
    ### 🧠 AI Diabetes Prediction System

    This application uses **Machine Learning (Logistic Regression)**  
    to predict the likelihood of diabetes.

    #### 🚀 Features:
    - Real-time prediction  
    - Interactive dashboard  
    - Dark theme UI  

    #### ⚠️ Disclaimer:
    This is not a medical diagnosis tool.
    """)

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("🚀 Built with Streamlit | Designed for Portfolio")
