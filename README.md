# Customer Support Ticket Classification & Priority Tagger

An end-to-end NLP support triage system that classifies incoming customer support tickets into categories and assigns urgency priority levels (`High`, `Medium`, `Low`), complete with model evaluation visuals and an interactive Streamlit web application.

## Task Overview
- **Goal:** Automatically classify customer support tickets and assign priority levels to help support teams respond faster and smarter.
- **Categories (5):** `Account & Access`, `Billing & Payments`, `General Inquiry`, `Order & Delivery`, `Technical Support`
- **Priority Levels (3):** `High`, `Medium`, `Low`

## Tech Stack & Tools
- **Language:** Python
- **NLP & Machine Learning:** NLTK, Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`, `train_test_split`, `classification_report`, `ConfusionMatrixDisplay`)
- **Data & Serialization:** Pandas, NumPy, Joblib
- **Visualization & Web UI:** Matplotlib, Streamlit

## Project Structure

```text
FUTURE_ML_02/
├── data/
│   └── customer_support_tickets_custom.csv
├── models/
│   ├── category_pipeline.pkl
│   └── priority_pipeline.pkl
├── src/
│   ├── generate_dataset.py
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict_ticket.py
├── visuals/
│   └── confusion_matrices.png
├── .gitignore
├── app.py
├── README.md
└── requirements.txt