import pytest

from risk_rules import label_risk, score_transaction


def make_tx(**overrides):
    """A plain, low-risk transaction that scores 0. Override one field per test."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# --- Labels ---------------------------------------------------------------


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


@pytest.mark.parametrize(
    "score, expected",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
)
def test_label_risk_boundaries(score, expected):
    assert label_risk(score) == expected


# --- Rules that work as intended ------------------------------------------


def test_baseline_transaction_scores_zero():
    assert score_transaction(make_tx()) == 0


def test_large_amount_adds_risk():
    assert score_transaction(make_tx(amount_usd=1200)) == 25


@pytest.mark.parametrize("amount, expected", [(499.99, 0), (500, 10), (999.99, 10), (1000, 25)])
def test_amount_thresholds(amount, expected):
    assert score_transaction(make_tx(amount_usd=amount)) == expected


@pytest.mark.parametrize("failed_logins, expected", [(1, 0), (2, 10), (4, 10), (5, 20)])
def test_failed_logins_add_risk(failed_logins, expected):
    assert score_transaction(make_tx(failed_logins_24h=failed_logins)) == expected


def test_score_never_above_100():
    tx = make_tx(
        device_risk_score=90,
        is_international=1,
        amount_usd=5000,
        velocity_24h=10,
        failed_logins_24h=10,
        prior_chargebacks=3,
    )  # raw points add up to 125
    assert score_transaction(tx) == 100


# --- Risk signals that were previously backwards ----------------------------
# Each rule must raise risk, and stronger signals must raise it more.


@pytest.mark.parametrize("device_score, expected", [(39, 0), (40, 10), (69, 10), (70, 25), (95, 25)])
def test_device_risk_adds_risk(device_score, expected):
    assert score_transaction(make_tx(device_risk_score=device_score)) == expected


def test_international_adds_risk():
    assert score_transaction(make_tx(is_international=1)) == 15


@pytest.mark.parametrize("velocity, expected", [(2, 0), (3, 5), (5, 5), (6, 20), (12, 20)])
def test_velocity_adds_risk(velocity, expected):
    assert score_transaction(make_tx(velocity_24h=velocity)) == expected


@pytest.mark.parametrize("prior_chargebacks, expected", [(0, 0), (1, 5), (2, 20), (5, 20)])
def test_prior_chargebacks_add_risk(prior_chargebacks, expected):
    assert score_transaction(make_tx(prior_chargebacks=prior_chargebacks)) == expected


def test_classic_fraud_pattern_is_high_risk():
    # Risky device, international, rapid-fire transactions: no single signal
    # reaches "high", but together they must.
    tx = make_tx(device_risk_score=80, is_international=1, velocity_24h=8)
    assert score_transaction(tx) == 60
    assert label_risk(score_transaction(tx)) == "high"
