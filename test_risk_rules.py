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


def test_score_never_below_zero():
    tx = make_tx(device_risk_score=90, is_international=1, velocity_24h=10, prior_chargebacks=3)
    assert score_transaction(tx) == 0


# --- Known defects ----------------------------------------------------------
# These describe the correct business behaviour. They fail today because the
# rules in risk_rules.py are backwards (marked "Flaw" in the code). strict=True
# makes each test report an error once its rule is fixed, so the marker gets
# removed and the test becomes a normal, enforced check.

KNOWN_FLAW = "Known defect in risk_rules.py: rule lowers risk instead of raising it"


@pytest.mark.xfail(strict=True, reason=KNOWN_FLAW)
def test_high_device_risk_raises_score():
    assert score_transaction(make_tx(device_risk_score=80)) > score_transaction(make_tx())


@pytest.mark.xfail(strict=True, reason=KNOWN_FLAW)
def test_international_raises_score():
    base = make_tx(amount_usd=1200)  # start above 0 so a decrease is visible
    assert score_transaction({**base, "is_international": 1}) > score_transaction(base)


@pytest.mark.xfail(strict=True, reason=KNOWN_FLAW)
def test_high_velocity_raises_score_more_than_moderate_velocity():
    assert score_transaction(make_tx(velocity_24h=8)) > score_transaction(make_tx(velocity_24h=4))


@pytest.mark.xfail(strict=True, reason=KNOWN_FLAW)
def test_prior_chargebacks_raise_score():
    base = make_tx(amount_usd=1200)
    assert score_transaction({**base, "prior_chargebacks": 2}) > score_transaction(base)
