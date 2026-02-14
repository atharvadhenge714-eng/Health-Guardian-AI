import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from datetime import datetime

# ==============================
# 1. PAGE CONFIGURATION
# ==============================
st.set_page_config(
    page_title="HealthGuardian AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================
# 2. CUSTOM CSS (Modern Dark UI)
# ==============================
st.markdown("""
<style>
    /* Global Settings */
    body { color: #e0e0e0; background-color: #0e1117; }
    
    /* CARD STYLING */
    .metric-card {
        background: linear-gradient(145deg, #1e1e1e, #2d2d2d);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        text-align: center;
        margin-bottom: 20px;
        border: 1px solid #333;
    }
    .metric-card:hover { transform: translateY(-5px); transition: 0.3s; }
    
    /* Risk Borders */
    .border-high { border-top: 4px solid #ff4b4b; } 
    .border-med { border-top: 4px solid #ffa500; } 
    .border-low { border-top: 4px solid #00c853; } 

    /* Text Styles */
    .card-title { font-size: 1.1rem; color: #a0a0a0; font-weight: 600; margin-bottom: 5px; }
    .card-value { font-size: 2.2rem; font-weight: 700; margin: 0; }
    .card-status { font-size: 0.9rem; font-weight: 500; margin-top: 5px; }

    /* Status Colors */
    .text-high { color: #ff4b4b; }
    .text-med { color: #ffa500; }
    .text-low { color: #00c853; }

    /* BUTTON STYLING */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3.5em;
        font-weight: 500;
        border: 1px solid #444;
        transition: 0.2s;
    }
    .stButton>button:hover {
        border-color: #00c853;
        color: #00c853;
    }
</style>
""", unsafe_allow_html=True)

# ==============================
# 3. SESSION STATE INITIALIZATION
# ==============================
if "prediction_done" not in st.session_state:
    st.session_state.prediction_done = False
if "inputs" not in st.session_state:
    st.session_state.inputs = {}
if "context" not in st.session_state:
    st.session_state.context = {}

# ==============================
# 4. LOAD MODELS
# ==============================
def safe_load(filename):
    try:
        return joblib.load(filename)
    except FileNotFoundError:
        return None

model_d = safe_load("diabetes_best_model.pkl")
model_h = safe_load("hypertension_best_model.pkl")
model_hd = safe_load("heart_best_model.pkl")

scaler_d = safe_load("scaler_diabetes.pkl")
scaler_h = safe_load("scaler_hypertension.pkl")
scaler_hd = safe_load("scaler_heart.pkl")

if not all([model_d, model_h, model_hd]):
    st.error("⚠️ Critical Error: Model files (.pkl) are missing. Please upload them to the project folder.")
    st.stop()

# ==============================
# 5. PREDICTION LOGIC
# ==============================
def get_predictions(a, b, g, sys_bp, dias_bp, c, hr, s_salt, s_stress):
    # Diabetes
    d_in = np.array([[0, g, dias_bp, 20, 80, b, 0.5, a]])
    d_prob = model_d.predict_proba(scaler_d.transform(d_in))[0][1]

    # Hypertension
    h_in = np.array([[a, b, c, g, hr, s_salt, s_stress]])
    h_prob = model_h.predict_proba(scaler_h.transform(h_in))[0][1]

    # Heart Disease
    hd_in = np.array([[a, 1, 0, sys_bp, c, 0, 1, hr, 0, 1.0, 1, 0, 2]])
    hd_prob = model_hd.predict_proba(scaler_hd.transform(hd_in))[0][1]

    return d_prob, h_prob, hd_prob

# ==============================
# 6. SIDEBAR INPUTS
# ==============================
st.sidebar.title("📝 Patient Vitals")

def input_range(label, min_v, max_v, default, safe_min, safe_max, unit, key_s):
    val = st.sidebar.slider(f"{label} ({unit})", min_v, max_v, default, key=key_s)
    if safe_min <= val <= safe_max:
        st.sidebar.caption(f"✅ Safe: {safe_min}-{safe_max}")
    else:
        st.sidebar.caption(f"⚠️ **Safe: {safe_min}-{safe_max}**")
    return val

age = input_range("Age", 18, 100, 45, 18, 100, "yrs", "in_age")
bmi = input_range("BMI", 10.0, 50.0, 26.5, 18.5, 24.9, "kg/m²", "in_bmi")
glucose = input_range("Glucose", 50, 300, 110, 70, 140, "mg/dL", "in_glu")
bp = input_range("Systolic BP", 80, 220, 125, 90, 120, "mmHg", "in_bp")
diastolic = input_range("Diastolic BP", 40, 130, 80, 60, 80, "mmHg", "in_dia")
chol = input_range("Cholesterol", 100, 400, 210, 125, 200, "mg/dL", "in_chol")
heart_rate = input_range("Heart Rate", 40, 150, 72, 60, 100, "bpm", "in_hr")

salt = 6 
stress = 5

# --- ANALYZE BUTTON ---
if st.sidebar.button("🚀 Analyze Risk", type="primary"):
    d_p, h_p, hd_p = get_predictions(age, bmi, glucose, bp, diastolic, chol, heart_rate, salt, stress)
    
    # Update Session State safely
    st.session_state.prediction_done = True
    st.session_state.inputs = {
        "age": age, "bmi": bmi, "glucose": glucose, "bp": bp, 
        "diastolic": diastolic, "chol": chol, "salt": salt, "heart_rate": heart_rate
    }
    st.session_state.context = {"d": d_p, "h": h_p, "hd": hd_p}
    
    # Save History (Robust CSV Handling)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    new_data = pd.DataFrame([[now_str, age, bmi, glucose, bp, d_p, h_p, hd_p]], 
                           columns=["Date", "Age", "BMI", "Glucose", "BP", "Diabetes", "Hypertension", "Heart"])
    
    hist_file = "history.csv"
    if os.path.exists(hist_file):
        try:
            old_df = pd.read_csv(hist_file)
            if "Date" not in old_df.columns: 
                new_data.to_csv(hist_file, index=False) 
            else:
                new_data.to_csv(hist_file, mode='a', header=False, index=False)
        except:
            new_data.to_csv(hist_file, index=False)
    else:
        new_data.to_csv(hist_file, index=False)

# ==============================
# 7. MAIN DASHBOARD
# ==============================
st.title("🩺 HealthGuardian AI Dashboard")
st.markdown("### AI-Powered Multi-Disease Risk Assessment")

if st.session_state.prediction_done:
    # Retrieve data
    d, h, hd = st.session_state.context["d"], st.session_state.context["h"], st.session_state.context["hd"]
    inp = st.session_state.inputs

    # --- RESULTS CARDS ---
    def card(title, prob, col):
        if prob < 0.3: status, border, txt = "Low Risk", "border-low", "text-low"
        elif prob < 0.7: status, border, txt = "Moderate Risk", "border-med", "text-med"
        else: status, border, txt = "High Risk", "border-high", "text-high"
        
        with col:
            st.markdown(f"""
            <div class='metric-card {border}'>
                <div class='card-title'>{title}</div>
                <div class='card-value {txt}'>{prob:.1%}</div>
                <div class='card-status {txt}'>{status}</div>
            </div>
            """, unsafe_allow_html=True)
            
    c1, c2, c3 = st.columns(3)
    card("Diabetes", d, c1)
    card("Hypertension", h, c2)
    card("Heart Disease", hd, c3)

    st.markdown("---")

    # ==============================
    # 8. HEALTH RADAR COMPARISON
    # ==============================
    st.subheader("🕸️ Health Radar Comparison")
    st.caption("Health Radar: A visual comparison of your vitals against 'Perfect Health' standards, designed to instantly highlight specific problem areas.")

    # Radar Chart Logic
    categories = ['BMI', 'Glucose', 'BP (Sys)', 'Cholesterol', 'Heart Rate']
    healthy_max = [25, 140, 130, 200, 100]
    patient_vals = [bmi, glucose, bp, chol, heart_rate]
    
    normalized_patient = []
    for val, h_max in zip(patient_vals, healthy_max):
        norm = val / h_max
        normalized_patient.append(min(norm, 1.5)) 
    
    normalized_healthy = [1.0] * 5 

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, polar=True)
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1] 
    
    stats = normalized_patient + normalized_patient[:1]
    ax.plot(angles, stats, 'o-', linewidth=2, color='#ff4b4b', label='You')
    ax.fill(angles, stats, color='#ff4b4b', alpha=0.25)
    
    stats_h = normalized_healthy + normalized_healthy[:1]
    ax.plot(angles, stats_h, '--', linewidth=2, color='#00c853', label='Healthy Limit')
    
    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    ax.set_ylim(0, 1.5)
    ax.set_yticklabels([])
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    c_chart, c_text = st.columns([2, 1])
    with c_chart: st.pyplot(fig)
    with c_text:
        st.info("💡 **Explanation:** The **Green Circle** represents the Safety Limit. If your **Red Shape** extends beyond this circle, that metric is a high-risk factor.")

    st.markdown("---")

    # ==============================
    # 9. AI HEALTH OPTIMIZER (FIXED)
    # ==============================
    st.subheader("⚡ AI Health Optimizer")
    
    max_risk = max(d, h, hd)
    
    st.markdown("**AI Health Optimizer:** A smart tool that calculates the *minimum* lifestyle adjustments required to lower your risk to the Safe Zone.")
    
    if max_risk > 0.3:
        if st.button("✨ Generate Recovery Plan"):
            opt_inputs = st.session_state.inputs.copy()
            improved = False
            steps = 0
            curr_max = max_risk
            
            with st.spinner("Calculating easiest path to health..."):
                # Try aggressively to lower risk
                while curr_max > 0.3 and steps < 100:
                    if opt_inputs['glucose'] > 90: opt_inputs['glucose'] -= 2
                    if opt_inputs['bmi'] > 22: opt_inputs['bmi'] -= 0.5
                    if opt_inputs['bp'] > 110: opt_inputs['bp'] -= 2
                    if opt_inputs['chol'] > 180: opt_inputs['chol'] -= 2
                    
                    nd, nh, nhd = get_predictions(
                        opt_inputs['age'], opt_inputs['bmi'], opt_inputs['glucose'], 
                        opt_inputs['bp'], opt_inputs['diastolic'], opt_inputs['chol'], 
                        heart_rate, salt, stress
                    )
                    curr_max = max(nd, nh, nhd)
                    steps += 1
            
            # CHECK: Did we actually lower the risk significantly?
            if curr_max < (max_risk - 0.05) or curr_max < 0.3:
                st.success("✅ Targets identified to lower risk:")
                c1, c2, c3 = st.columns(3)
                
                glu_diff = st.session_state.inputs['glucose'] - opt_inputs['glucose']
                if glu_diff > 0: c1.metric("Target Glucose", f"{int(opt_inputs['glucose'])} mg/dL", f"-{int(glu_diff)} (Reduce)", delta_color="normal")
                else: c1.info("Glucose OK")
                
                bmi_diff = st.session_state.inputs['bmi'] - opt_inputs['bmi']
                if bmi_diff > 0: c2.metric("Target BMI", f"{opt_inputs['bmi']:.1f}", f"-{bmi_diff:.1f} (Lose Weight)", delta_color="normal")
                else: c2.info("BMI OK")
                
                bp_diff = st.session_state.inputs['bp'] - opt_inputs['bp']
                if bp_diff > 0: c3.metric("Target BP", f"{int(opt_inputs['bp'])} mmHg", f"-{int(bp_diff)} (Reduce)", delta_color="normal")
                else: c3.info("BP OK")
                
                st.info(f"🎯 **Goal:** Reaching these targets will drop your Max Risk from **{max_risk:.1%}** to **{curr_max:.1%}**.")
            else:
                # Fallback if lifestyle changes are not enough
                st.error("⚠️ **Analysis:** Lifestyle changes alone are not sufficient to lower this high risk. This suggests factors like Age or Genetics are dominant.")
                st.warning("❗ **Recommendation:** Please consult a doctor immediately for medical intervention.")
    else:
        st.success("🌟 You are already in the Safe Zone! No optimization needed.")

    st.markdown("---")

    # ==============================
    # 10. HEALTH INSIGHTS Q&A (FIXED ACCURACY)
    # ==============================
    st.subheader("💡 Health Insights & FAQ")
    st.caption("Click any question below to get an instant, personalized answer based on your analysis.")

    faq_col1, faq_col2 = st.columns(2)

    with faq_col1:
        st.markdown("#### 🔍 Personalized Analysis")
        
        # 1. Diabetes Logic
        if st.button("❓ Why is my Diabetes Risk high?"):
            if d < 0.3:
                st.success("🎉 Your Diabetes risk is actually **LOW**! Your Glucose and BMI are within safe ranges.")
            else:
                reasons = []
                # STRICT checks - only add if actually high
                if inp['glucose'] >= 126: reasons.append(f"Glucose is high ({inp['glucose']} mg/dL)")
                elif inp['glucose'] >= 100: reasons.append(f"Glucose is pre-diabetic level ({inp['glucose']} mg/dL)")
                
                if inp['bmi'] >= 30: reasons.append(f"BMI indicates obesity ({inp['bmi']})")
                elif inp['bmi'] >= 25: reasons.append(f"BMI indicates overweight ({inp['bmi']})")
                
                if inp['age'] > 50: reasons.append("Age is a contributing factor")
                
                if not reasons: reasons.append("a complex combination of borderline factors")
                st.error(f"⚠️ **Reason:** Your risk is elevated due to: **{', '.join(reasons)}**.")

        # 2. Hypertension Logic
        if st.button("❓ Why is my Hypertension Risk high?"):
            if h < 0.3:
                st.success("🎉 Your Hypertension risk is **LOW**.")
            else:
                reasons = []
                if inp['bp'] >= 140: reasons.append(f"Systolic BP is very high ({inp['bp']} mmHg)")
                elif inp['bp'] >= 130: reasons.append(f"Systolic BP is elevated ({inp['bp']} mmHg)")
                
                if inp['diastolic'] >= 90: reasons.append(f"Diastolic BP is high ({inp['diastolic']} mmHg)")
                
                if inp['bmi'] >= 30: reasons.append("High BMI")
                if inp['heart_rate'] > 100: reasons.append("High Heart Rate")
                
                if not reasons: reasons.append("general health indicators")
                st.error(f"⚠️ **Reason:** High risk driven by: **{', '.join(reasons)}**.")

        # 3. Heart Disease Logic
        if st.button("❓ Why is my Heart Disease Risk high?"):
            if hd < 0.3:
                st.success("🎉 Your Heart Disease risk is **LOW**.")
            else:
                reasons = []
                if inp['chol'] >= 240: reasons.append(f"Cholesterol is dangerous ({inp['chol']} mg/dL)")
                elif inp['chol'] >= 200: reasons.append(f"Cholesterol is borderline ({inp['chol']} mg/dL)")
                
                if inp['bp'] >= 140: reasons.append("High Blood Pressure")
                if inp['age'] > 60: reasons.append("Age")
                
                if not reasons: reasons.append("overall cardiovascular stress")
                st.error(f"⚠️ **Reason:** Warning signs detected: **{', '.join(reasons)}**.")
        
        # General Education
        if st.button("🤔 What does my Risk Score mean?"):
            st.info("ℹ️ **Answer:** The percentage (e.g., 85%) is the likelihood of developing the condition based on patterns in your vitals.")

        if st.button("⚖️ How much does BMI really matter?"):
            st.info("ℹ️ **Answer:** BMI > 25 significantly stresses the heart and metabolic system, increasing risk for all three diseases.")

    with faq_col2:
        st.markdown("#### 📉 Actionable Advice")
        if st.button("📉 How can I lower Diabetes Risk?"):
            st.info("🥗 **Plan:** 1. Reduce refined sugars/carbs. 2. Aim for BMI < 25. 3. Walk 30 mins daily.")
        
        if st.button("📉 How can I lower Hypertension Risk?"):
            st.info("🧂 **Plan:** 1. Reduce salt intake (<5g/day). 2. Manage stress. 3. Eat potassium-rich foods (bananas, spinach).")
            
        if st.button("📉 How can I lower Heart Disease Risk?"):
            st.info("❤️ **Plan:** 1. Limit saturated fats (red meat/butter). 2. Cardio exercise. 3. Stop smoking/drinking.")

        # Disclaimer & Doctor
        if st.button("🩺 Is this a medical diagnosis?"):
            st.warning("⚠️ **No.** This AI tool estimates risk based on data patterns. It does NOT replace a real doctor.")

        if st.button("🕒 When should I see a doctor?"):
            if max(d, h, hd) > 0.7:
                st.error("❗ **Recommendation:** **Immediately.** Your risk scores are high. Please schedule a check-up.")
            else:
                st.success("✅ **Recommendation:** Your risks are low. A standard annual check-up is sufficient.")

    st.markdown("---")

    # ==============================
    # 11. RISK HISTORY
    # ==============================
    st.subheader("📜 Risk History")
    if st.button("🗑️ Clear History"):
        if os.path.exists("history.csv"): os.remove("history.csv")
        st.rerun()

    if os.path.exists("history.csv"):
        try:
            df = pd.read_csv("history.csv")
            if not df.empty and "Date" in df.columns:
                st.line_chart(df.set_index("Date")[["Diabetes", "Hypertension", "Heart"]])
                with st.expander("View Data"): st.dataframe(df)
            else:
                st.warning("History reset due to format update.")
                os.remove("history.csv")
        except:
            st.error("Error reading history.")
    else:
        st.info("No history yet.")

else:
    st.info("👈 Please enter vitals in the sidebar and click **'Analyze Risk'**.")