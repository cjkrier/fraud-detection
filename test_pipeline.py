"""Checks on the real CSV files: the pipeline must not lose, duplicate or
invent transactions or fraud dollars on the way to the risk summary.

These tests check totals only, not which label each transaction gets, so they
keep passing when the scoring rules are fixed.
"""
from pathlib import Path

import pandas as pd
import pytest

from analyze_fraud import score_transactions, summarize_results
from features import build_model_frame

REPO_DIR = Path(__file__).resolve().parent
# The CSVs currently sit next to the code; use data/ instead if it exists.
CSV_DIR = REPO_DIR / "data" if (REPO_DIR / "data").is_dir() else REPO_DIR


@pytest.fixture(scope="module")
def inputs():
    accounts = pd.read_csv(CSV_DIR / "accounts.csv")
    transactions = pd.read_csv(CSV_DIR / "transactions.csv")
    chargebacks = pd.read_csv(CSV_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def test_every_transaction_matches_one_account(inputs):
    accounts, transactions, _ = inputs
    frame = build_model_frame(transactions, accounts)
    assert len(frame) == len(transactions)
    assert frame["customer_name"].notna().all()


def test_every_chargeback_matches_a_transaction(inputs):
    _, transactions, chargebacks = inputs
    assert chargebacks["transaction_id"].isin(transactions["transaction_id"]).all()


def test_chargeback_flag_agrees_with_chargeback_file(inputs):
    _, transactions, chargebacks = inputs
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_scores_are_between_0_and_100(inputs):
    accounts, transactions, _ = inputs
    scored = score_transactions(transactions, accounts)
    assert scored["risk_score"].between(0, 100).all()
    assert scored["risk_label"].isin(["high", "medium", "low"]).all()


def test_summary_reconciles_to_real_data(inputs):
    accounts, transactions, chargebacks = inputs
    summary = summarize_results(score_transactions(transactions, accounts), chargebacks)

    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["share_of_fraud"].sum() == pytest.approx(1.0)
    assert not summary.isna().any().any()
