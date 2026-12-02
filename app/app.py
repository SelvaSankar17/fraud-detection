import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.features import FEATURES, REQUIRED_COLUMNS, TYPES, build_features, risk_level

st.set_page_config(page_title="Fraud Detection & Risk Intelligence", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "models" / "fraud_model.joblib")
    return model, shap.TreeExplainer(model)


@st.cache_data
def load_dashboard_data():
    return pd.read_csv(ROOT / "data" / "dashboard_sample.csv")


@st.cache_data
def global_shap():
    test = pd.read_csv(ROOT / "data" / "test_set.csv")
    frauds = test[test["isFraud"] == 1].head(300)
    legit = test[test["isFraud"] == 0].sample(1700, random_state=42)
    X = pd.concat([frauds, legit])[FEATURES]
    return explainer(X)


model, explainer = load_model()

st.title("🛡️ Financial Fraud Detection & Risk Intelligence")
st.caption("Prototype built on the synthetic PaySim dataset – not a real bank system.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Analytics Dashboard", "🔍 Single Prediction", "🧠 Explainable AI", "📁 Bulk Monitoring"])

# ---------------- Module 1: Dashboard ----------------
with tab1:
    d = load_dashboard_data()
    total = len(d)
    fraud = int(d["isFraud"].sum())
    c = st.columns(5)
    c[0].metric("Total transactions", f"{total:,}")
    c[1].metric("Fraud", f"{fraud:,}")
    c[2].metric("Legitimate", f"{total - fraud:,}")
    c[3].metric("Fraud %", f"{fraud / total * 100:.3f}%")
    c[4].metric("Flagged amount", f"{d.loc[d.isFraud == 1, 'amount'].sum():,.0f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Fraud count by type")
        st.bar_chart(d[d.isFraud == 1]["type"].value_counts())
    with col2:
        st.subheader("Fraud rate by hour of day (%)")
        st.line_chart(d.groupby("step_hour")["isFraud"].mean() * 100)

# ---------------- Module 2 + 3: single prediction + explanation ----------------
with tab2:
    st.subheader("Enter transaction details")
    a, b = st.columns(2)
    with a:
        t_type = st.selectbox("Transaction type", TYPES, index=4)
        amount = st.number_input("Amount", min_value=0.0, value=181.0, step=100.0)
        hour = st.slider("Hour of day", 0, 23, 12)
    with b:
        old_o = st.number_input("Sender old balance", min_value=0.0, value=181.0)
        new_o = st.number_input("Sender new balance", min_value=0.0, value=0.0)
        old_d = st.number_input("Receiver old balance", min_value=0.0, value=0.0)
        new_d = st.number_input("Receiver new balance", min_value=0.0, value=0.0)

    if st.button("Predict", type="primary"):
        raw = pd.DataFrame([{"step": hour, "type": t_type, "amount": amount,
                             "oldbalanceOrg": old_o, "newbalanceOrig": new_o,
                             "oldbalanceDest": old_d, "newbalanceDest": new_d}])
        st.session_state["X_single"] = build_features(raw)

    if "X_single" in st.session_state:
        X1 = st.session_state["X_single"]
        p = float(model.predict_proba(X1)[0, 1])
        level = risk_level(p)
        r = st.columns(3)
        r[0].metric("Status", "🚨 Potential Fraud" if p >= 0.5 else "✅ Legitimate")
        r[1].metric("Fraud probability", f"{p * 100:.1f}%")
        r[2].metric("Risk level", {"Low": "🟢 Low", "Medium": "🟠 Medium", "High": "🔴 High"}[level])

with tab3:
    st.subheader("Why was this transaction flagged?")
    if "X_single" not in st.session_state:
        st.info("Go to the 'Single Prediction' tab and click Predict first.")
    else:
        sv = explainer(st.session_state["X_single"])
        st.markdown("**Factors for this transaction** (red = pushes towards fraud, blue = towards legitimate)")
        plt.figure()
        shap.plots.waterfall(sv[0], max_display=10, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)

    st.markdown("---")
    st.markdown("**Global feature importance** (average impact across many transactions)")
    plt.figure()
    shap.plots.bar(global_shap(), max_display=12, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)

# ---------------- Module 4: bulk ----------------
with tab4:
    st.subheader("Upload a transaction CSV")
    st.write("Required columns:", ", ".join(REQUIRED_COLUMNS), "(optional: `step`)")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        raw = pd.read_csv(file)
        missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
        unknown = sorted(set(raw["type"].unique()) - set(TYPES)) if "type" in raw.columns else []
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            if unknown:
                st.warning(f"Unknown transaction types treated as 'other': {unknown}")
            probs = model.predict_proba(build_features(raw))[:, 1]
            out = raw.copy()
            out["fraud_probability"] = probs.round(4)
            out["prediction"] = ["Fraud" if x >= 0.5 else "Legitimate" for x in probs]
            out["risk_level"] = [risk_level(x) for x in probs]

            m = st.columns(3)
            m[0].metric("Rows scored", f"{len(out):,}")
            m[1].metric("Predicted fraud", f"{(probs >= 0.5).sum():,}")
            m[2].metric("High risk", f"{(out.risk_level == 'High').sum():,}")

            st.subheader("High-risk transactions")
            st.dataframe(out[out.risk_level == "High"].sort_values("fraud_probability", ascending=False))
            st.download_button("⬇️ Download all predictions", out.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")
