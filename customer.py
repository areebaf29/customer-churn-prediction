"""The customer row the model scores, and the combinations no real customer is in.

A model will score anything it is handed. "No phone service" with four phone
lines comes back as a probability that looks like a prediction and means
nothing, so the app builds the row here and refuses to score an impossible one.

Kept apart from app.py so the rules can be tested without starting Streamlit.
"""

COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges",
    "TotalCharges",
]

INTERNET_EXTRAS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
]


def build_customer(**fields) -> dict:
    """One row in the model's column order. Missing fields are an error, not a blank."""
    missing = [c for c in COLUMNS if c not in fields]
    if missing:
        raise ValueError(f"missing field(s): {', '.join(missing)}")
    return {c: fields[c] for c in COLUMNS}


def problems(row: dict) -> list[str]:
    """Combinations a customer cannot be in, as sentences for the page.

    Empty list means the row is consistent, not that the prediction is right.
    """
    out: list[str] = []
    if row["PhoneService"] == "No" and row["MultipleLines"] != "No phone service":
        out.append(
            "This customer has no phone service, so they cannot have multiple lines."
        )
    if row["InternetService"] == "No":
        wrong = [c for c in INTERNET_EXTRAS if row[c] != "No internet service"]
        if wrong:
            out.append(
                "This customer has no internet service, so "
                + ", ".join(wrong)
                + " cannot be anything but 'No internet service'."
            )
    if row["tenure"] == 0 and row["TotalCharges"] > 0:
        out.append(
            "A customer in their first month has not been billed yet, so the total "
            "cannot be above zero."
        )
    if row["tenure"] >= 1 and row["TotalCharges"] < row["MonthlyCharges"]:
        out.append(
            "After at least one month the total charged cannot be below one month's "
            "charges."
        )
    return out
