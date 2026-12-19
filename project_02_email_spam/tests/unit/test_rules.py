"""Unit: business rules - the decision band and the credential guard."""
import pytest

from src.models.predict import decide, find_credential_request

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("spam_probability, expected", [
    (0.00, "inbox"),
    (0.49, "inbox"),
    (0.50, "review"),      # edge: REVIEW_THRESHOLD itself
    (0.74, "review"),
    (0.75, "quarantine"),  # edge: QUARANTINE_THRESHOLD itself
    (1.00, "quarantine"),
])
def test_decision_band_edges(spam_probability, expected):
    assert decide(spam_probability) == expected


@pytest.mark.parametrize("email, expected", [
    ("Please share the OTP sent to your phone", "otp"),
    ("Send your One-Time  Password!", "one time password"),  # symbols + case + double space
    ("Update your card details today", "card details"),      # plural
    ("Confirm your ATM PIN", "atm pin"),
    ("Share your bank account details for the refund", "bank account details"),
])
def test_guard_finds_credential_requests(email, expected):
    assert find_credential_request(email) == expected


@pytest.mark.parametrize("email", [
    "Our bank holiday schedule and team details are attached.",  # 'bank' and 'details' not together
    "Check the carbon footprint report",                          # 'otp' hidden inside a word
    "The pin was in the shopping bag",                            # 'pin' alone is not a phrase
])
def test_guard_ignores_normal_text(email):
    assert find_credential_request(email) is None
