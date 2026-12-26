"""Train the models, score customers and refresh the dashboard.

Run:  python pipeline.py

Time-based design (nothing after a snapshot date is used to build its features):
    train on older snapshots -> pick models on a validation snapshot
    -> refit -> report metrics once on the newest (test) snapshot.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).parent
SEED = 42
FEATURES = ["recency_days", "frequency", "monetary", "tenure_days", "avg_order_value", "avg_gap_days",
            "orders_90", "spend_90", "spend_prev_90", "returns", "active_months", "uk"]
LABELS = {
    "recency_days": "Last purchase ko kaafi din ho gaye", "frequency": "Saal bhar ke orders",
    "monetary": "Saal bhar ka spend", "tenure_days": "Customer kitna purana hai",
    "avg_order_value": "Average order value", "avg_gap_days": "Orders ke beech ka gap",
    "orders_90": "Pichle 90 din ke orders", "spend_90": "Pichle 90 din ka spend",
    "spend_prev_90": "Usse pehle ke 90 din ka spend", "returns": "Returns / cancellations",
    "active_months": "Kitne mahino mein kharida", "uk": "Country",
}
EUROPE = {"Austria", "Belgium", "Channel Islands", "Cyprus", "Czech Republic", "Denmark", "EIRE", "European Community",
          "Finland", "France", "Germany", "Greece", "Iceland", "Italy", "Lithuania", "Malta", "Netherlands",
          "Norway", "Poland", "Portugal", "Spain", "Sweden", "Switzerland"}


def clean(raw):
    """Turn raw invoice lines into purchases (with the date they were reversed, if ever) and returns."""
    d = raw.rename(columns={"Invoice": "invoice", "Quantity": "qty", "InvoiceDate": "date", "Price": "price",
                            "Customer ID": "customer_id", "Country": "country"}).dropna(subset=["customer_id"])
    d = d.astype({"customer_id": int, "invoice": str})

    # The two Excel sheets both contain 1-9 December 2010. Keep one copy.
    both = (d.date >= "2010-12-01") & (d.date < "2010-12-10")
    part = d[both]
    keys = list(d.columns)
    nth = part.groupby(keys).cumcount()
    size = part.groupby(keys).qty.transform("size")
    if len(part) and (size % 2 == 0).all():
        d = pd.concat([d[~both], part[nth < size // 2]])

    d = d[d.price > 0].sort_values("date", kind="stable").reset_index(drop=True)
    cancel = d.invoice.str.startswith("C") & (d.qty < 0)
    buys = d[(d.qty > 0) & ~d.invoice.str.startswith("C")].copy()
    returns = d[cancel].copy()

    # A cancellation reverses the latest earlier purchase with the same customer, price and quantity.
    open_lines = {}
    for i, c, price, qty, date, is_cancel in zip(d.index, d.customer_id, d.price, d.qty, d.date, cancel):
        key = (c, price, abs(qty))
        if is_cancel:
            if open_lines.get(key):
                buys.loc[open_lines[key].pop(), "reversed_on"] = date
        elif qty > 0:
            open_lines.setdefault(key, []).append(i)
    if "reversed_on" not in buys:
        buys["reversed_on"] = pd.NaT
    buys["amount"] = buys.qty * buys.price
    return buys, returns


def load(path=ROOT / "data" / "retail.zip"):
    return clean(pd.read_csv(path, parse_dates=["InvoiceDate"], dtype={"Invoice": str}))


def orders_known_at(buys, snap):
    """One row per invoice, using only what was known on `snap`."""
    known = buys[(buys.date <= snap) & ~(buys.reversed_on <= snap)]
    return known.groupby("invoice", as_index=False).agg(
        customer_id=("customer_id", "first"), date=("date", "min"), amount=("amount", "sum"), country=("country", "first"))


def features(buys, returns, snap):
    """One row per customer active in the year before `snap`, using only data up to `snap`."""
    day = lambda n: pd.Timedelta(days=n)
    past = orders_known_at(buys, snap).sort_values(["customer_id", "date"])
    year = past[past.date > snap - day(365)]
    g = year.groupby("customer_id")
    f = pd.DataFrame({"frequency": g.size(), "monetary": g.amount.sum(), "avg_order_value": g.amount.mean()})
    f["recency_days"] = (snap - g.date.max()).dt.days
    f["active_months"] = year.date.dt.to_period("M").groupby(year.customer_id).nunique()
    gap = past.groupby("customer_id").date.diff().dt.total_seconds() / 86400
    f["avg_gap_days"] = gap.groupby(past.customer_id).mean().reindex(f.index).fillna(365)
    last90 = year[year.date > snap - day(90)].groupby("customer_id").amount
    prev90 = year[(year.date <= snap - day(90)) & (year.date > snap - day(180))].groupby("customer_id").amount
    f["orders_90"] = last90.size().reindex(f.index).fillna(0)
    f["spend_90"] = last90.sum().reindex(f.index).fillna(0)
    f["spend_prev_90"] = prev90.sum().reindex(f.index).fillna(0)
    recent = returns[(returns.date <= snap) & (returns.date > snap - day(365))]
    f["returns"] = recent.groupby("customer_id").invoice.nunique().reindex(f.index).fillna(0)
    f["tenure_days"] = (snap - past.groupby("customer_id").date.min().reindex(f.index)).dt.days
    country = g.country.last()
    f["uk"] = (country == "United Kingdom").astype(int)
    f["region"] = np.select([country == "United Kingdom", country.isin(EUROPE)], ["United Kingdom", "Europe"], "Other")
    f["regular_buyer"] = (f.active_months >= 3).astype(int)
    return f


def labels(f, buys, snap):
    """What happened after `snap`: churn (no order in 90 days), buy in 30 days, spend in 90 days."""
    end = snap + pd.Timedelta(days=90)
    after = buys[(buys.date > snap) & (buys.date <= end) & ~(buys.reversed_on <= end)]
    spend = after.groupby("customer_id").amount.sum().reindex(f.index).fillna(0)
    soon = after[after.date <= snap + pd.Timedelta(days=30)].customer_id.unique()
    return pd.DataFrame({"churned": (spend == 0).astype(int), "buy_30d": f.index.isin(soon).astype(int),
                         "spend_90": spend}, index=f.index)


def dataset(buys, returns, snaps):
    parts = [(features(buys, returns, s), s) for s in snaps]
    return (pd.concat([f for f, _ in parts]), pd.concat([labels(f, buys, s) for f, s in parts]))


def classifiers():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(300, min_samples_leaf=8, random_state=SEED, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=SEED),
    }


def regressors():
    return {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge()),
        "Random Forest": RandomForestRegressor(300, min_samples_leaf=8, random_state=SEED, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=SEED),
    }


def clf_scores(y, p):
    hit = (p >= 0.5).astype(int)
    out = dict(accuracy=accuracy_score(y, hit), precision=precision_score(y, hit), recall=recall_score(y, hit),
               f1=f1_score(y, hit), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
               brier=brier_score_loss(y, p))
    return {k: round(float(v), 4) for k, v in out.items()}


def reg_scores(y, p):
    return {"mae": round(float(mean_absolute_error(y, p)), 2),
            "rmse": round(float(mean_squared_error(y, p) ** 0.5), 2), "r2": round(float(r2_score(y, p)), 4)}


def compete(kind, train, val, full, test, target):
    """Rank models on validation, refit on train+validation, score once on test."""
    is_clf = kind == "clf"
    (xa, ya), (xv, yv), (xf, yf), (xt, yt) = train, val, full, test
    predict = lambda m, x: m.predict_proba(x[FEATURES])[:, 1] if is_clf else np.clip(m.predict(x[FEATURES]), 0, None)
    metric = (lambda y, p: roc_auc_score(y, p)) if is_clf else (lambda y, p: -mean_absolute_error(y, p))
    models = classifiers() if is_clf else regressors()

    # small grid search for XGBoost, on the validation snapshot only
    cls = XGBClassifier if is_clf else XGBRegressor
    best = None
    for params in ParameterGrid({"max_depth": [2, 3, 4], "n_estimators": [100, 250], "learning_rate": [0.03, 0.08]}):
        m = cls(**params, subsample=0.9, random_state=SEED, n_jobs=1).fit(xa[FEATURES], ya[target])
        score = metric(yv[target], predict(m, xv))
        if best is None or score > best[0]:
            best = (score, params)
    models["XGBoost (tuned)"] = cls(**best[1], subsample=0.9, random_state=SEED, n_jobs=1)

    results = []
    for name, model in models.items():
        v = metric(yv[target], predict(model.fit(xa[FEATURES], ya[target]), xv))
        model.fit(xf[FEATURES], yf[target])
        pred = predict(model, xt)
        scores = clf_scores(yt[target], pred) if is_clf else reg_scores(yt[target], pred)
        results.append((v, name, model, pred, scores))
    results.sort(key=lambda r: -r[0])  # first = chosen on validation, not on test
    table = [{"model": r[1], **r[4]} for r in results]
    return table, results[0][2], results[0][3]


def segment(f):
    """K-Means on recency, frequency, spend; clusters are named from their centres."""
    x = StandardScaler().fit_transform(np.log1p(f[["recency_days", "frequency", "monetary"]]))
    sil = {str(k): round(float(silhouette_score(x, KMeans(k, n_init=10, random_state=SEED).fit_predict(x))), 4)
           for k in range(2, 8)}
    cluster = pd.Series(KMeans(4, n_init=10, random_state=SEED).fit_predict(x), index=f.index)
    centre = f.groupby(cluster)[["recency_days", "frequency", "monetary"]].median()
    names = {}
    names[centre.monetary.idxmax()] = "Champions"
    rest = centre.drop(index=list(names))
    names[rest.recency_days.idxmax()] = "Lost / Inactive"
    rest = centre.drop(index=list(names))
    names[rest.recency_days.idxmin()] = "Potential Loyalists"
    names[centre.drop(index=list(names)).index[0]] = "At Risk"
    return cluster.map(names), sil


def drivers(model, x, typical):
    """Top reasons for risk: how much does churn probability fall if a value is made 'typical'?"""
    base = model.predict_proba(x[FEATURES])[:, 1]
    drop = {}
    for col in FEATURES:
        changed = x[FEATURES].copy()
        changed[col] = typical[col]
        drop[col] = base - model.predict_proba(changed)[:, 1]
    drop = pd.DataFrame(drop, index=x.index)
    return drop.apply(lambda r: "  ·  ".join(LABELS[k] for k, v in r.nlargest(3).items() if v > 0.01)
                      or "Koi bada risk factor nahi", axis=1)


def action(row):
    """Risk decides the message first, value and segment refine it."""
    if row.churn_risk == "High":
        if row.clv_tier == "High":
            return "Urgent: high-value customer chhodne wala hai, personal call aur retention offer do."
        return "Win-back campaign ya low-cost email bhejo."
    if row.churn_risk == "Medium":
        return "Kam active ho rahe: personalised discount / reminder bhejo."
    if row.segment == "Champions":
        return "Best customers: VIP rewards, early access, referral program."
    return "Achhe customers: loyalty program mein add karo, cross-sell karo."


def refresh_dashboard(pred, metrics, html=ROOT / "index.html"):
    short = {"customer_id": "i", "segment": "s", "avg_order_value": "a", "region": "t", "regular_buyer": "l",
             "returns": "c", "frequency": "f", "monetary": "m", "recency_days": "r", "tenure_days": "te",
             "churn_probability": "cp", "purchase_prob_30d": "pp", "predicted_clv_90d": "clv",
             "future_spend_90": "fs", "churn_risk": "rk", "clv_tier": "ct", "churned": "ch",
             "churn_drivers": "dr", "recommended_action": "ac"}
    data = pred.rename(columns=short).to_json(orient="records", force_ascii=False)
    lines = html.read_text(encoding="utf-8").split("\n")
    at = next(i for i, line in enumerate(lines) if line.startswith("let D="))
    lines[at] = f"let D={data},M={json.dumps(metrics, separators=(',', ':'))};"
    html.write_text("\n".join(lines), encoding="utf-8")


def main():
    buys, returns = load()
    end = buys.date.max().normalize()
    ago = lambda n: end - pd.Timedelta(days=n)
    train = dataset(buys, returns, [ago(360), ago(270)])
    val = dataset(buys, returns, [ago(180)])
    full = dataset(buys, returns, [ago(360), ago(270), ago(180)])
    test = dataset(buys, returns, [ago(90)])

    churn, churn_model, cp = compete("clf", train, val, full, test, "churned")
    purchase, _, pp = compete("clf", train, val, full, test, "buy_30d")
    clv, _, value = compete("reg", train, val, full, test, "spend_90")

    f, y = test
    seg, sil = segment(f)
    out = pd.DataFrame({
        "customer_id": f.index, "segment": seg, "avg_order_value": f.avg_order_value.round().astype(int), "region": f.region,
        "regular_buyer": f.regular_buyer, "returns": f.returns.astype(int),
        "frequency": f.frequency, "monetary": f.monetary.round().astype(int),
        "recency_days": f.recency_days, "tenure_days": f.tenure_days,
        "churn_probability": cp.astype(float).round(3), "purchase_prob_30d": pp.astype(float).round(3),
        "predicted_clv_90d": value.round().astype(int), "future_spend_90": y.spend_90.round().astype(int),
    }, index=f.index)
    out["churn_risk"] = np.where(out.churn_probability >= 0.6, "High",
                                 np.where(out.churn_probability >= 0.3, "Medium", "Low"))
    out["clv_tier"] = pd.qcut(out.predicted_clv_90d.rank(method="first"), [0, .4, .8, 1],
                              labels=["Low", "Medium", "High"]).astype(str)
    out["churned"] = y.churned
    out["churn_drivers"] = drivers(churn_model, f, full[0][FEATURES].median())
    out["recommended_action"] = out.apply(action, axis=1)

    metrics = {"churn": churn, "purchase": purchase, "clv": clv,
               "best_models": {"churn": churn[0]["model"], "purchase": purchase[0]["model"], "clv": clv[0]["model"]},
               "silhouette_by_k": sil}
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    out.to_csv(outputs / "customer_predictions.csv", index=False)
    (outputs / "metrics.json").write_text(json.dumps(metrics, indent=2))
    refresh_dashboard(out, metrics)

    print(f"Test snapshot {ago(90):%Y-%m-%d}: {len(out):,} customers, churn rate {y.churned.mean():.1%}, "
          f"mean predicted {cp.mean():.1%}")
    for name, table in (("Churn", churn), ("Purchase", purchase), ("CLV", clv)):
        print(f"\n{name}\n{pd.DataFrame(table).to_string(index=False)}")
    base = roc_auc_score(y.churned, f.recency_days)
    print(f"\nBaseline (recency only) churn ROC-AUC: {base:.4f}\nSilhouette: {sil}")
    print(out.segment.value_counts().to_string(), "\n", out.churn_risk.value_counts().to_string())


if __name__ == "__main__":
    main()
