import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline  # noqa: E402

SNAP = pd.Timestamp("2011-06-01")


@pytest.fixture(scope="module")
def data():
    return pipeline.load()


def raw(rows):
    cols = ["Invoice", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    d = pd.DataFrame(rows, columns=cols)
    d["InvoiceDate"] = pd.to_datetime(d.InvoiceDate)
    return d


def test_sheet_overlap_is_removed_once():
    line = ["1", 2, "2010-12-03", 5.0, 7, "France"]
    other = ["2", 2, "2011-03-03", 5.0, 7, "France"]
    buys, _ = pipeline.clean(raw([line, line, other, other]))
    assert sorted(buys.invoice) == ["1", "2", "2"]


def test_cancelled_order_counts_only_until_it_is_cancelled():
    buys, returns = pipeline.clean(raw([["1", 100, "2011-01-01 10:00", 2.0, 7, "France"],
                                        ["C2", -100, "2011-02-01 10:00", 2.0, 7, "France"]]))
    assert len(returns) == 1
    assert pipeline.orders_known_at(buys, pd.Timestamp("2011-01-15")).amount.sum() == 200
    assert pipeline.orders_known_at(buys, pd.Timestamp("2011-03-01")).empty


def test_features_do_not_see_the_future(data):
    buys, returns = data
    past = buys[buys.date <= SNAP].copy()
    past.loc[past.reversed_on > SNAP, "reversed_on"] = pd.NaT
    pd.testing.assert_frame_equal(pipeline.features(buys, returns, SNAP),
                                  pipeline.features(past, returns[returns.date <= SNAP], SNAP))


def test_labels():
    f = pd.DataFrame(index=pd.Index([1, 2, 3], name="customer_id"))
    buys = pd.DataFrame({"customer_id": [1, 2, 3], "date": [SNAP + pd.Timedelta(days=d) for d in (5, 60, 91)],
                         "amount": [100.0, 50.0, 70.0], "reversed_on": pd.NaT})
    y = pipeline.labels(f, buys, SNAP)
    assert y.churned.tolist() == [0, 0, 1]
    assert y.buy_30d.tolist() == [1, 0, 0]
    assert y.spend_90.tolist() == [100.0, 50.0, 0.0]


def test_high_risk_never_gets_upsell_advice():
    out = pd.read_csv(ROOT / "outputs" / "customer_predictions.csv")
    assert not out[out.churn_risk == "High"].recommended_action.str.contains("cross-sell|VIP").any()


def test_outputs_are_valid():
    out = pd.read_csv(ROOT / "outputs" / "customer_predictions.csv")
    assert out.customer_id.is_unique
    assert out.churn_probability.between(0, 1).all()
    assert out.purchase_prob_30d.between(0, 1).all()
    assert (out.predicted_clv_90d >= 0).all()
