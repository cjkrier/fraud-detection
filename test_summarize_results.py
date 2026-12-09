import pandas as pd
import pytest

from analyze_fraud import summarize_results


def make_scored():
    # One example per situation the summary must handle:
    #   1: low, fraud            2: low, legitimate
    #   3: medium, fraud         4: medium, legitimate (false positive)
    #   5: high, fraud           6: high, legitimate (false positive)
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5, 6],
            "amount_usd": [100.0, 200.0, 300.0, 400.0, 1000.0, 2000.0],
            "risk_label": ["low", "low", "medium", "medium", "high", "high"],
        }
    )


def make_chargebacks():
    # Losses are deliberately smaller than the payment amounts (partial
    # recoveries), so the tests can tell loss dollars from payment dollars.
    return pd.DataFrame(
        {
            "transaction_id": [1, 3, 5],
            "loss_amount_usd": [80.0, 250.0, 900.0],
        }
    )


def empty_chargebacks():
    return pd.DataFrame(
        {
            "transaction_id": pd.Series(dtype="int64"),
            "loss_amount_usd": pd.Series(dtype="float64"),
        }
    )


def row(summary, label):
    return summary.set_index("risk_label").loc[label]


# --- Layout ---------------------------------------------------------------


def test_all_risk_levels_shown_in_risk_order():
    scored = make_scored()
    scored = scored[scored["risk_label"] != "high"]  # no high-risk transactions
    summary = summarize_results(scored, make_chargebacks())

    assert list(summary["risk_label"]) == ["high", "medium", "low"]
    high = row(summary, "high")
    assert high["transactions"] == 0
    assert high["chargebacks"] == 0
    assert high["fraud_loss_usd"] == 0
    assert high["chargeback_rate"] == 0


def test_no_missing_values_in_summary():
    scored = make_scored()
    scored = scored[scored["risk_label"] != "high"]
    summary = summarize_results(scored, make_chargebacks())
    assert not summary.isna().any().any()


# --- Volume columns -------------------------------------------------------


def test_transaction_counts_and_amounts_by_level():
    summary = summarize_results(make_scored(), make_chargebacks())

    assert row(summary, "low")["transactions"] == 2
    assert row(summary, "low")["total_amount_usd"] == pytest.approx(300.0)
    assert row(summary, "low")["avg_amount_usd"] == pytest.approx(150.0)

    assert row(summary, "high")["transactions"] == 2
    assert row(summary, "high")["total_amount_usd"] == pytest.approx(3000.0)
    assert row(summary, "high")["avg_amount_usd"] == pytest.approx(1500.0)


# --- Fraud columns --------------------------------------------------------


def test_chargeback_rate_is_fraud_count_over_transactions():
    scored = pd.concat(
        [make_scored(), pd.DataFrame({"transaction_id": [7], "amount_usd": [50.0], "risk_label": ["low"]})],
        ignore_index=True,
    )
    summary = summarize_results(scored, make_chargebacks())
    # Low now has 3 transactions, 1 of them fraud.
    assert row(summary, "low")["chargebacks"] == 1
    assert row(summary, "low")["chargeback_rate"] == pytest.approx(1 / 3)


def test_fraud_loss_dollars_reported_by_level():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert row(summary, "low")["fraud_loss_usd"] == pytest.approx(80.0)
    assert row(summary, "medium")["fraud_loss_usd"] == pytest.approx(250.0)
    assert row(summary, "high")["fraud_loss_usd"] == pytest.approx(900.0)
    # Fraud loss is separate from total payment volume.
    assert row(summary, "low")["total_amount_usd"] == pytest.approx(300.0)


def test_false_positives_count_only_flagged_legitimate_transactions():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert row(summary, "high")["false_positives"] == 1    # transaction 6
    assert row(summary, "medium")["false_positives"] == 1  # transaction 4
    # Low-risk transactions are never false positives, even legitimate ones.
    assert row(summary, "low")["false_positives"] == 0


def test_share_of_fraud_by_level():
    summary = summarize_results(make_scored(), make_chargebacks())
    for label in ["high", "medium", "low"]:
        assert row(summary, label)["share_of_fraud"] == pytest.approx(1 / 3)
    assert summary["share_of_fraud"].sum() == pytest.approx(1.0)


# --- Chargeback data quirks -----------------------------------------------


def test_duplicate_chargeback_rows_do_not_double_count():
    chargebacks = make_chargebacks()
    duplicated = pd.concat([chargebacks, chargebacks.iloc[[0]]], ignore_index=True)
    summary = summarize_results(make_scored(), duplicated)

    low = row(summary, "low")
    assert low["chargebacks"] == 1
    assert low["chargeback_rate"] == pytest.approx(0.5)
    assert low["fraud_loss_usd"] == pytest.approx(80.0)


def test_partial_chargebacks_add_dollars_but_count_once():
    # Two different chargeback records against the same transaction.
    chargebacks = pd.DataFrame({"transaction_id": [1, 1], "loss_amount_usd": [60.0, 40.0]})
    summary = summarize_results(make_scored(), chargebacks)

    low = row(summary, "low")
    assert low["chargebacks"] == 1
    assert low["fraud_loss_usd"] == pytest.approx(100.0)


def test_no_chargebacks_gives_zeros_not_errors():
    summary = summarize_results(make_scored(), empty_chargebacks())
    assert summary["chargebacks"].sum() == 0
    assert summary["fraud_loss_usd"].sum() == 0
    assert (summary["share_of_fraud"] == 0).all()
    assert not summary.isna().any().any()
    # Every flagged transaction is then a false positive.
    assert summary["false_positives"].sum() == 4


def test_chargeback_for_unknown_transaction_is_ignored():
    chargebacks = pd.concat(
        [make_chargebacks(), pd.DataFrame({"transaction_id": [999], "loss_amount_usd": [5000.0]})],
        ignore_index=True,
    )
    summary = summarize_results(make_scored(), chargebacks)
    assert summary["chargebacks"].sum() == 3
    assert summary["fraud_loss_usd"].sum() == pytest.approx(1230.0)


# --- Reconciliation -------------------------------------------------------


def test_summary_totals_reconcile_to_inputs():
    scored = make_scored()
    chargebacks = make_chargebacks()
    summary = summarize_results(scored, chargebacks)

    assert summary["transactions"].sum() == len(scored)
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_inputs_are_not_modified():
    scored = make_scored()
    chargebacks = make_chargebacks()
    scored_before = scored.copy()
    chargebacks_before = chargebacks.copy()

    summarize_results(scored, chargebacks)

    pd.testing.assert_frame_equal(scored, scored_before)
    pd.testing.assert_frame_equal(chargebacks, chargebacks_before)
