import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# Add src/ to import path for preprocess
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR / "src"))

from preprocess import clean_text  # noqa: E402

st.set_page_config(
    page_title="Support Ticket Classifier & Priority Tagger",
    page_icon="🎫",
    layout="wide",
)


@st.cache_resource
def load_models():
    cat_model = joblib.load(ROOT_DIR / "models" / "category_pipeline.pkl")
    pri_model = joblib.load(ROOT_DIR / "models" / "priority_pipeline.pkl")
    return cat_model, pri_model


@st.cache_data
def load_dataset():
    data_path = ROOT_DIR / "data" / "customer_support_tickets_custom.csv"
    if data_path.exists():
        return pd.read_csv(data_path)
    return None


def predict_ticket(text: str, cat_model, pri_model):
    cleaned = clean_text(text)
    cat_pred = cat_model.predict([cleaned])[0]
    cat_probs = cat_model.predict_proba([cleaned])[0]
    cat_conf = float(max(cat_probs))

    pri_pred = pri_model.predict([cleaned])[0]
    pri_probs = pri_model.predict_proba([cleaned])[0]
    pri_conf = float(max(pri_probs))

    return {
        "cleaned_text": cleaned,
        "predicted_category": cat_pred,
        "category_confidence": cat_conf,
        "predicted_priority": pri_pred,
        "priority_confidence": pri_conf,
    }


# Load models
try:
    category_model, priority_model = load_models()
except Exception as e:
    st.error(f"Models load aagala. Mudhalla `python src/train_model.py` run pannunga. Error: {e}")
    st.stop()

st.title("🎫 Customer Support Ticket Classification & Priority Tagger")
st.caption("NLP-powered support triage system using TF-IDF & Logistic Regression")

tab1, tab2, tab3 = st.tabs([
    "🔍 Live Ticket Classifier",
    "📂 Batch CSV Prediction",
    "📊 Support Analytics & Evaluation",
])

# --- TAB 1: Single Ticket Prediction ---
with tab1:
    st.subheader("Classify a Support Ticket")

    sample_tickets = {
        "Custom input...": "",
        "Billing Double Charge (High Priority)": "PayFlow threw error E-500 and charged the customer twice today",
        "Account Info Query (Low Priority)": "How can I find my account creation date in DocVault?",
        "GST Profile Update (Medium Priority)": "Need to update GST details on our CloudDesk billing profile",
        "App Crash / Outage (High Priority)": "Server is completely down and users are locked out since morning",
    }

    selected_sample = st.selectbox("Choose a sample ticket or type your own:", list(sample_tickets.keys()))
    ticket_input = st.text_area(
        "Customer Ticket Message",
        value=sample_tickets[selected_sample],
        height=110,
        placeholder="Enter customer support issue here...",
    )

    if st.button("Classify Ticket", type="primary"):
        if not ticket_input.strip():
            st.warning("Please enter a support ticket message.")
        else:
            result = predict_ticket(ticket_input, category_model, priority_model)

            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Predicted Category",
                    result["predicted_category"],
                    f"Confidence: {result['category_confidence']:.0%}",
                )
            with col2:
                priority_badge = {
                    "High": "🔴 High",
                    "Medium": "🟡 Medium",
                    "Low": "🟢 Low",
                }.get(result["predicted_priority"], result["predicted_priority"])
                st.metric(
                    "Assigned Priority",
                    priority_badge,
                    f"Confidence: {result['priority_confidence']:.0%}",
                )

            with st.expander("View Preprocessed Text"):
                st.code(result["cleaned_text"])

# --- TAB 2: Batch CSV Upload ---
with tab2:
    st.subheader("Upload Tickets CSV for Bulk Classification")
    st.write("Upload a CSV file containing a `ticket_text` column to classify multiple tickets at once.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if "ticket_text" not in batch_df.columns:
            st.error("CSV file-la `ticket_text` column irukkanum.")
        else:
            preds = [predict_ticket(str(t), category_model, priority_model) for t in batch_df["ticket_text"]]
            pred_df = pd.DataFrame(preds)
            output_df = pd.concat(
                [
                    batch_df,
                    pred_df[[
                        "predicted_category",
                        "category_confidence",
                        "predicted_priority",
                        "priority_confidence",
                    ]],
                ],
                axis=1,
            )

            st.dataframe(output_df, use_container_width=True)
            csv_bytes = output_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Classified Tickets CSV",
                data=csv_bytes,
                file_name="classified_support_tickets.csv",
                mime="text/csv",
            )

# --- TAB 3: Analytics & Model Evaluation ---
with tab3:
    st.subheader("Dataset Distribution & Model Performance")
    df = load_dataset()
    if df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Tickets", f"{len(df):,}")
        c2.metric("Categories", df["category"].nunique())
        c3.metric("Priority Levels", df["priority"].nunique())

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("**Tickets by Category**")
            st.bar_chart(df["category"].value_counts())
        with chart_col2:
            st.markdown("**Tickets by Priority**")
            st.bar_chart(df["priority"].value_counts())

    cm_path = ROOT_DIR / "visuals" / "confusion_matrices.png"
    if cm_path.exists():
        st.markdown("**Model Confusion Matrices**")
        st.image(str(cm_path), use_container_width=True)