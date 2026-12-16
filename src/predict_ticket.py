from pathlib import Path
import joblib
from preprocess import clean_text


def predict_ticket(ticket_text: str, cat_model, pri_model) -> dict:
    cleaned = clean_text(ticket_text)
    pred_cat = cat_model.predict([cleaned])[0]
    pred_pri = pri_model.predict([cleaned])[0]
    cat_conf = float(max(cat_model.predict_proba([cleaned])[0]))
    pri_conf = float(max(pri_model.predict_proba([cleaned])[0]))

    return {
        "ticket": ticket_text,
        "predicted_category": pred_cat,
        "category_confidence": round(cat_conf, 2),
        "predicted_priority": pred_pri,
        "priority_confidence": round(pri_conf, 2),
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"

    cat_model = joblib.load(models_dir / "category_pipeline.pkl")
    pri_model = joblib.load(models_dir / "priority_pipeline.pkl")

    sample_tickets = [
        "PayFlow threw error E-500 and charged the customer twice today",
        "How can I find my account creation date in DocVault?",
        "Need to update GST details on our CloudDesk billing profile",
    ]

    for ticket in sample_tickets:
        print(predict_ticket(ticket, cat_model, pri_model))