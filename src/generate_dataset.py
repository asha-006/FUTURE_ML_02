import os
import random
from pathlib import Path
import pandas as pd

random.seed(42)

TEMPLATES = {
    "Technical Support": {
        "High": [
            "{product} crashes immediately on startup after the latest update",
            "Production service is down with a 502 bad gateway error on {product}",
            "Data sync failed and recent changes are missing in {product}",
            "App freezes completely during checkout on {product}",
            "Critical error code {err_code} blocking users from accessing {product}",
        ],
        "Medium": [
            "Exporting large reports from {product} takes longer than expected",
            "Sync delay of a few minutes noticed between {product} and dashboard",
            "UI layout overlaps slightly on smaller screens in {product}",
            "Webhook delivery is delayed occasionally for {product}",
            "Search filter in {product} resets after switching tabs",
        ],
        "Low": [
            "Would love to see dark mode support added to {product}",
            "Suggestion to add keyboard shortcuts in {product} workspace",
            "Can you add bulk CSV import option for {product}?",
            "Minor alignment tweak requested on the {product} summary card",
            "Feature request to customize notification sounds in {product}",
        ],
    },
    "Billing & Payments": {
        "High": [
            "Customer was charged twice for the same {product} subscription",
            "Unauthorized payment deducted today for {product} billing account",
            "Payment gateway failed with error {err_code} during {product} renewal",
            "Refund for cancelled {product} order has not been credited yet",
            "Duplicate invoice generated and auto-debited for {product}",
        ],
        "Medium": [
            "Need help updating GST/tax details on our {product} billing profile",
            "Requesting a copy of last month's invoice for {product}",
            "Want to switch from monthly to annual billing for {product}",
            "Billing address needs to be updated before next {product} cycle",
            "Question about how prorated charges work when upgrading {product}",
        ],
        "Low": [
            "Where can I download historical payment receipts for {product}?",
            "General question about accepted payment methods for {product}",
            "How does automatic renewal reminder email work for {product}?",
            "Looking for clarity on annual plan discount tiers for {product}",
            "Can billing alerts be sent to a secondary email for {product}?",
        ],
    },
    "Account & Access": {
        "High": [
            "Locked out of admin account and OTP code is not arriving for {product}",
            "Suspicious login alert reported on account linked to {product}",
            "Two-factor authentication locked user out of {product} portal",
            "Cannot reset password and account access is completely blocked for {product}",
            "Permission escalation error {err_code} preventing team lead access to {product}",
        ],
        "Medium": [
            "Need to invite two new team members into our {product} workspace",
            "Unable to update profile photo in {product} account settings",
            "Role permissions need adjustment for support staff in {product}",
            "Session times out too quickly while working on {product}",
            "Need to transfer primary owner role for {product} account",
        ],
        "Low": [
            "How do I view my account creation date in {product}?",
            "Where can I change my display name in {product} profile?",
            "How to unsubscribe from weekly product digest emails for {product}?",
            "General question on managing connected devices in {product}",
            "How do I export my personal profile details from {product}?",
        ],
    },
    "Order & Delivery": {
        "High": [
            "Order marked delivered for {product} but package was never received",
            "Shipment arrived damaged and {product} is unusable out of the box",
            "Wrong item shipped instead of ordered {product} unit",
            "Express delivery for {product} is overdue with no tracking movement",
            "Missing accessories inside sealed {product} delivery box",
        ],
        "Medium": [
            "Tracking status for {product} order has not updated for 48 hours",
            "Need to reschedule delivery slot for upcoming {product} shipment",
            "Requesting delivery address update before {product} is dispatched",
            "Estimated delivery date unclear for recent {product} order",
            "Need split shipment details for multi-item {product} order",
        ],
        "Low": [
            "How can I track my {product} shipment after dispatch?",
            "Where can I find return and replacement policy for {product}?",
            "Can I leave delivery instructions for the courier on {product}?",
            "How long does standard shipping usually take for {product}?",
            "General inquiry about packaging materials used for {product}",
        ],
    },
    "General Inquiry": {
        "High": [
            "Urgent compliance question regarding data security in {product}",
            "Service availability confirmation needed before critical rollout of {product}",
            "Urgent clarification needed on SLA uptime terms for {product}",
            "Immediate help needed to verify security documentation for {product}",
            "Critical inquiry on data retention policy for {product} records",
        ],
        "Medium": [
            "How does {product} integrate with third-party reporting tools?",
            "Looking for best practices guide on setting up {product}",
            "Can you share documentation on user limits in {product}?",
            "How to compare standard and team editions of {product}?",
            "Question about onboarding checklist for new {product} users",
        ],
        "Low": [
            "Where can I read the privacy policy related to {product}?",
            "How does the customer referral program work for {product}?",
            "Where can I find release notes for recent {product} updates?",
            "How to contact the community forum for {product} tips?",
            "General question about educational discounts for {product}",
        ],
    },
}

PRODUCTS = [
    "CloudDesk", "PayFlow", "MetricPulse", "DocVault",
    "OrderTrack", "TeamSync", "FormCraft", "AlertHub",
]
ERR_CODES = ["E-401", "E-403", "E-429", "E-500", "E-502", "E-504"]
CHANNELS = ["Email", "Chat", "Web Portal", "Phone"]
STATUSES = ["Open", "In Progress", "Resolved"]

URGENCY_TAILS = {
    "High": [
        "Please treat this as urgent, it is impacting live operations.",
        "Immediate assistance required as workflow is blocked.",
        "High urgency issue affecting active users right now.",
    ],
    "Medium": [
        "Please assist when convenient so we can plan accordingly.",
        "Looking for guidance to resolve this smoothly.",
        "Would appreciate help resolving this standard issue.",
    ],
    "Low": [
        "No rush on this, just checking for future reference.",
        "Sharing this for your team's consideration.",
        "Thanks in advance for the helpful information.",
    ],
}


def generate_tickets(rows_per_bucket: int = 32) -> pd.DataFrame:
    records = []
    ticket_id = 10001

    for category, priority_map in TEMPLATES.items():
        for priority, phrase_list in priority_map.items():
            for _ in range(rows_per_bucket):
                for base_phrase in phrase_list:
                    product = random.choice(PRODUCTS)
                    err_code = random.choice(ERR_CODES)
                    tail = random.choice(URGENCY_TAILS[priority])

                    subject = base_phrase.format(product=product, err_code=err_code)
                    description = f"{subject}. {tail}"

                    records.append({
                        "ticket_id": ticket_id,
                        "ticket_subject": subject,
                        "ticket_description": description,
                        "ticket_text": f"{subject} {description}",
                        "channel": random.choice(CHANNELS),
                        "status": random.choice(STATUSES),
                        "category": category,
                        "priority": priority,
                    })
                    ticket_id += 1

    df = pd.DataFrame(records)
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df_custom = generate_tickets(rows_per_bucket=32)
    output_file = data_dir / "customer_support_tickets_custom.csv"
    df_custom.to_csv(output_file, index=False)

    print(f"Saved {len(df_custom)} rows to {output_file}")
    print("\nCategories:\n", df_custom["category"].value_counts())
    print("\nPriorities:\n", df_custom["priority"].value_counts())