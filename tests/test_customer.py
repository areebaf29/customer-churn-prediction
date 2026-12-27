"""A customer row the model should refuse to score."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import customer as customer_mod

VALID = dict(
    gender="Female", SeniorCitizen=0, Partner="No", Dependents="No", tenure=12,
    PhoneService="Yes", MultipleLines="No", InternetService="DSL",
    OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No",
    TechSupport="No", StreamingTV="No", StreamingMovies="No",
    Contract="Month-to-month", PaperlessBilling="Yes",
    PaymentMethod="Electronic check", MonthlyCharges=70.0, TotalCharges=840.0,
)


def row(**overrides):
    fields = dict(VALID)
    fields.update(overrides)
    return customer_mod.build_customer(**fields)


def test_a_consistent_customer_has_no_problems():
    assert customer_mod.problems(row()) == []


def test_no_phone_service_cannot_come_with_multiple_lines():
    issues = customer_mod.problems(row(PhoneService="No", MultipleLines="Yes"))
    assert len(issues) == 1 and "phone" in issues[0].lower()
    # the dataset's own wording for that state is accepted
    assert customer_mod.problems(
        row(PhoneService="No", MultipleLines="No phone service")) == []


def test_no_internet_service_cannot_come_with_internet_extras():
    issues = customer_mod.problems(row(InternetService="No", OnlineSecurity="Yes"))
    assert len(issues) == 1
    assert "OnlineSecurity" in issues[0]
    assert customer_mod.problems(row(
        InternetService="No", OnlineSecurity="No internet service",
        OnlineBackup="No internet service", DeviceProtection="No internet service",
        TechSupport="No internet service", StreamingTV="No internet service",
        StreamingMovies="No internet service")) == []


def test_a_first_month_customer_has_not_been_billed():
    assert customer_mod.problems(row(tenure=0, TotalCharges=0.0)) == []
    assert customer_mod.problems(row(tenure=0, TotalCharges=70.0)) != []


def test_the_total_cannot_be_below_one_months_charges():
    assert customer_mod.problems(row(tenure=1, MonthlyCharges=70.0,
                                     TotalCharges=70.0)) == []
    assert customer_mod.problems(row(tenure=1, MonthlyCharges=70.0,
                                     TotalCharges=10.0)) != []


def test_the_row_is_in_the_models_column_order():
    built = row()
    assert list(built) == customer_mod.COLUMNS
    assert len(built) == 19


def test_a_missing_field_is_named_not_blanked():
    fields = dict(VALID)
    del fields["tenure"]
    with pytest.raises(ValueError, match="tenure"):
        customer_mod.build_customer(**fields)
