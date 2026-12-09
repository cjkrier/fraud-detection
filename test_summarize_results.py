import pandas as pd

from analyze_fraud import summarize_results


def make_scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4],
            "amount_usd": [100.0, 200.0, 300.0, 400.0],
            "risk_label": ["low", "low", "medium", "medium"],
        }
    )


def make_chargebacks():
    # Transaction 1 (low) and transaction 3 (medium) were fraud.
    return pd.DataFrame(
        {
            "transaction_id": [1, 3],
            "loss_amount_usd": [100.0, 300.0],
        }
    )


def row(summary, label):
    return summary.set_index("risk_label").loc[label]


def test_all_risk_levels_shown_in_risk_order():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert list(summary["risk_label"]) == ["high", "medium", "low"]
    high = row(summary, "high")
    assert high["transactions"] == 0
    assert high["chargebacks"] == 0
    assert high["chargeback_rate"] == 0


def test_duplicate_chargeback_rows_do_not_double_count():
    chargebacks = make_chargebacks()
    duplicated = pd.concat([chargebacks, chargebacks.iloc[[0]]], ignore_index=True)
    summary = summarize_results(make_scored(), duplicated)
    low = row(summary, "low")
    assert low["transactions"] == 2
    assert low["chargebacks"] == 1
    assert low["chargeback_rate"] == 0.5
    assert low["fraud_loss_usd"] == 100.0


def test_fraud_loss_dollars_reported_by_level():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert row(summary, "low")["fraud_loss_usd"] == 100.0
    assert row(summary, "medium")["fraud_loss_usd"] == 300.0
    assert row(summary, "high")["fraud_loss_usd"] == 0
    # Fraud loss is separate from total payment volume.
    assert row(summary, "low")["total_amount_usd"] == 300.0


def test_false_positives_count_only_flagged_legitimate_transactions():
    summary = summarize_results(make_scored(), make_chargebacks())
    # Transaction 4 is medium risk and not fraud.
    assert row(summary, "medium")["false_positives"] == 1
    # Low-risk transactions are never counted as false positives.
    assert row(summary, "low")["false_positives"] == 0


def test_share_of_fraud_sums_to_one():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert row(summary, "low")["share_of_fraud"] == 0.5
    assert row(summary, "medium")["share_of_fraud"] == 0.5
    assert summary["share_of_fraud"].sum() == 1.0
