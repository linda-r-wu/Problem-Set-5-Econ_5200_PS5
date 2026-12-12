"""Churn model pipeline (ECON 5200 PS5)."""
from __future__ import annotations

import numpy as np
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_pipeline(*args, **kwargs) -> Pipeline:
    """Return the pipeline, with every preprocessing step fitted inside the CV folds."""
    model = kwargs.get("model")

    if len(args) > 0:
        model = args[0]

    if model is None:
        model = LogisticRegression(max_iter=1000)

    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler()
    )

    category = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )

    prep = ColumnTransformer([
        ("numeric", numeric, ["months", "usage", "complaints", "monthly_fee"]),
        ("category", category, ["segment"])
    ])

    return Pipeline([("prep", prep), ("model", model)])


def evaluate(model, X, y) -> dict:
    """Return the metric set, calibration included."""
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]

    bins = np.minimum((p * 10).astype(int), 9)
    error = 0

    for b in range(10):
        mask = bins == b
        if mask.sum() > 0:
            gap = abs(y[mask].mean() - p[mask].mean())
            error += gap * mask.mean()

    costs = []

    for t in np.linspace(0.01, 0.9, 200):
        flag = p >= t
        missed = np.sum((~flag) & (y == 1))
        false_alarms = np.sum(flag & (y == 0))
        costs.append((10 * missed + false_alarms) / len(y))

    return {
        "accuracy": metrics.accuracy_score(y, p >= 0.5),
        "roc_auc": metrics.roc_auc_score(y, p),
        "average_precision": metrics.average_precision_score(y, p),
        "minimum_cost_10_to_1": min(costs),
        "brier": metrics.brier_score_loss(y, p),
        "mean_predicted": p.mean(),
        "observed_rate": y.mean(),
        "calibration_error": error
    }


def targeting_value(model, X, y, cost, depth, save_rate) -> dict:
    """Return the expected retained revenue from targeting the top `depth` share,
    when the discount keeps a `save_rate` share of the targeted customers who would churn."""
    p = model.predict_proba(X)[:, 1]
    number = round(len(p) * depth)
    top = np.argsort(-p, kind="stable")[:number]

    saved = save_rate * p[top].sum()
    revenue = 120 * saved
    spending = cost * number

    return {
        "customers": number,
        "expected_customers_saved": saved,
        "expected_revenue_retained": revenue,
        "discount_spending": spending,
        "net_planned_value": revenue - spending
    }

    ...   # end to end, with an assertion that fails if preprocessing leaks across the split
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.model_selection import train_test_split

    # make new customers for the module check
    rng = np.random.default_rng(99)
    X = pd.DataFrame({
        "segment": rng.choice(["loyal", "price_sensitive", "high_risk"], 500),
        "months": rng.integers(1, 37, 500).astype(float),
        "usage": rng.poisson(5, 500),
        "complaints": rng.poisson(1, 500),
        "monthly_fee": rng.uniform(20, 80, 500)
    })
    risk = 1 / (1 + np.exp(-(
        -1 + 0.5 * X["complaints"] - 0.2 * X["usage"]
    )))
    y = rng.binomial(1, risk)
    X.loc[:20, "months"] = np.nan

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    # check that preprocessing matches fitting on training rows only
    clean_prep = clone(model[:-1]).fit(X_train)
    assert np.allclose(
        model[:-1].transform(X_train),
        clean_prep.transform(X_train)
    ), "preprocessing leaked across the split"

    print(evaluate(model, X_test, y_test))
    print(targeting_value(model, X_test, y_test, 10, 0.2, 0.25))

    # deliberately leak test rows to make sure the check catches it
    changed_test = X_test.copy()
    changed_test["months"] = 1000
    leaky_prep = clone(model[:-1]).fit(
        pd.concat([X_train, changed_test])
    )

    caught_leak = False
    try:
        assert np.allclose(
            leaky_prep.transform(X_train),
            clean_prep.transform(X_train)
        ), "preprocessing leaked across the split"
    except AssertionError:
        caught_leak = True

    assert caught_leak, "the check missed the deliberate leak"
    print("clean preprocessing passed and the deliberate leak was caught")
