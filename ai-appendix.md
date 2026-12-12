*Model and date:* ChatGPT 12/11/2026

*Version 1 prompt:*

*Reply:*

this uses your existing train, test, features, chosen_model, and recorded "effect" column. both learners fit on training customers only, and the comparison uses held-out customers.

positive uplift means the discount reduces churn, so the prediction is control churn probability minus treated churn probability.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def make_uplift_model(seed=42):
    """Build a nonlinear probability model with preprocessing inside its pipeline."""
    preprocessing = ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median"),
            make_column_selector(dtype_include=np.number)
        ),
        (
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
            ]),
            make_column_selector(dtype_exclude=np.number)
        )
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=50,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1
        ))
    ])


class RetentionUplift:
    """Estimate churn reductions using either a T-learner or an S-learner."""

    def __init__(self, strategy, estimator):
        if strategy not in ("T", "S"):
            raise ValueError("strategy must be T or S")
        self.strategy = strategy
        self.estimator = estimator

    def fit(self, X, treatment, outcome):
        treatment = np.asarray(treatment)
        outcome = np.asarray(outcome)

        if set(np.unique(treatment)) != {0, 1}:
            raise ValueError("training data need treated and control customers")

        if self.strategy == "T":
            self.models_ = {}
            for arm in (0, 1):
                selected = treatment == arm
                self.models_[arm] = clone(self.estimator).fit(
                    X.loc[selected],
                    outcome[selected]
                )
        else:
            self.model_ = clone(self.estimator).fit(
                X.assign(discount=treatment),
                outcome
            )

        return self

    def predict(self, X):
        if self.strategy == "T":
            control = self.models_[0].predict_proba(X)[:, 1]
            treated = self.models_[1].predict_proba(X)[:, 1]
        else:
            control = self.model_.predict_proba(
                X.assign(discount=0)
            )[:, 1]
            treated = self.model_.predict_proba(
                X.assign(discount=1)
            )[:, 1]

        return control - treated


# Keep treatment, outcomes, and simulated truth outside the feature matrix.
training_X = train[features].copy()
evaluation_X = test[features].copy()

training_treatment = train["discount"].to_numpy()
training_outcome = train["churn"].to_numpy()

evaluation_treatment = test["discount"].to_numpy()
evaluation_outcome = test["churn"].to_numpy()
true_uplift = test["effect"].to_numpy()

learners = {
    strategy: RetentionUplift(strategy, make_uplift_model()).fit(
        training_X,
        training_treatment,
        training_outcome
    )
    for strategy in ("T", "S")
}

scores = {
    "T-learner": learners["T"].predict(evaluation_X),
    "S-learner": learners["S"].predict(evaluation_X),
    "churn risk": chosen_model.predict_proba(evaluation_X)[:, 1],
    "oracle": true_uplift
}


def qini_coordinates(score, individual_gain):
    """Return cumulative gains above proportional random targeting."""
    order = np.argsort(-np.asarray(score), kind="stable")
    fraction = np.arange(len(order) + 1) / len(order)
    cumulative_gain = np.r_[0.0, np.cumsum(individual_gain[order])]
    above_random = cumulative_gain - fraction * cumulative_gain[-1]
    return fraction, above_random


# Random assignment probability comes from the design, not a fitted model.
assignment_probability = 0.5

# With churn as the outcome, control minus treated means customers saved.
experimental_gain = (
    (1 - evaluation_treatment) * evaluation_outcome
    / (1 - assignment_probability)
    - evaluation_treatment * evaluation_outcome
    / assignment_probability
)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

for name, score in scores.items():
    x, truth_curve = qini_coordinates(score, true_uplift)
    axes[0].plot(x, truth_curve, label=name)

    # The oracle uses unavailable truth, so keep it off the experimental panel.
    if name != "oracle":
        x, experimental_curve = qini_coordinates(score, experimental_gain)
        axes[1].plot(x, experimental_curve, label=name)

for ax, title in zip(
    axes,
    ["Qini using simulated truth", "Qini using randomized outcomes"]
):
    ax.axhline(0, color="gray", linestyle="--", label="random targeting")
    ax.set_title(title)
    ax.set_xlabel("share of customers targeted")
    ax.set_ylabel("additional customers saved above random")
    ax.legend()

plt.tight_layout()
plt.show()


# Compare probability-effect predictions with the known individual effects.
recovery_rows = []

for name in ("T-learner", "S-learner"):
    predicted = scores[name]
    recovery_rows.append({
        "model": name,
        "effect RMSE": np.sqrt(np.mean((predicted - true_uplift) ** 2)),
        "effect correlation": (
            np.corrcoef(predicted, true_uplift)[0, 1]
            if np.std(predicted) > 0 else np.nan
        ),
        "predicted mean effect": predicted.mean(),
        "true mean effect": true_uplift.mean(),
        "constant-effect RMSE": np.std(true_uplift)
    })

print("\neffect recovery")
print(pd.DataFrame(recovery_rows).round(4).to_string(index=False))

segment_recovery = pd.DataFrame({
    "segment": test["segment"].to_numpy(),
    "truth": true_uplift,
    "T-learner": scores["T-learner"],
    "S-learner": scores["S-learner"]
})

print("\nmean churn reduction by segment")
print(segment_recovery.groupby("segment").mean().round(4))


# Evaluate targeting against truth, using the same customer value and cost.
customer_value = 120
discount_cost = 10
value_rows = []

for depth in (0.1, 0.2, 0.3, 0.5):
    number = round(depth * len(test))
    risk_order = np.argsort(-scores["churn risk"], kind="stable")[:number]
    risk_value = (
        customer_value * true_uplift[risk_order].sum()
        - discount_cost * number
    )

    for name, score in scores.items():
        selected = np.argsort(-score, kind="stable")[:number]
        customers_saved = true_uplift[selected].sum()
        net_value = customer_value * customers_saved - discount_cost * number

        value_rows.append({
            "depth": depth,
            "model": name,
            "customers": number,
            "true expected customers saved": customers_saved,
            "true expected net value": net_value,
            "gain over risk targeting": net_value - risk_value
        })

value_report = pd.DataFrame(value_rows)

print("\ntargeting performance against simulated truth")
print(value_report.round(3).to_string(index=False))

An uplift model needs treatment assignment and outcomes for both treated and untreated customers, along with features measured before treatment. Random assignment makes those groups comparable, so their outcome differences can identify the discount’s effect. On observational data, discount recipients may already differ in motivation, price sensitivity, or cancellation plans; fitting two models doesn’t remove those differences.

The last table answers how much better uplift targeting is: read "gain over risk targeting" at the same targeting depth. Those are expected values calculated from your simulated truth, rather than realized revenue.

To check whether the learners recover heterogeneity, look for a much larger predicted effect for price_sensitive than high_risk, positive effect correlations, and effect RMSE below the constant-effect benchmark. The truth-based Qini curve should also approach the oracle. The randomized-outcome curve will be noisier because it uses observed churn instead of known effects.

*Version 2 prompt:*

revise the code for my setup using train, test, features, and chosen_model. my treatment column is "discount", my outcome is "churn", and my recorded true churn reduction is "effect". don’t assume risk and response are uncorrelated; calculate their correlation using "p_no_discount" and "effect" on the test rows. keep the true effect out of model fitting and use it only for evaluation. keep both learners and the Qini comparison, and report their improvement over risk targeting using a customer value of $120 and a discount cost of $10.

*Reply:*

this uses your existing learner functions from the first run. replace the code starting at # Keep treatment, outcomes, and simulated truth outside the feature matrix with this:

# use only the recorded features when fitting the learners
blocked = {
    "discount", "churn", "effect", "p_no_discount", "p_discount",
    "churn_no_discount", "churn_discount"
}
assert not blocked.intersection(features), "features contain treatment, outcome, or truth"

training_X = train[features].copy()
evaluation_X = test[features].copy()

training_treatment = train["discount"].to_numpy()
training_outcome = train["churn"].to_numpy()

evaluation_treatment = test["discount"].to_numpy()
evaluation_outcome = test["churn"].to_numpy()

# fit both learners without giving them the true effects
learners = {
    strategy: RetentionUplift(strategy, make_uplift_model()).fit(
        training_X,
        training_treatment,
        training_outcome
    )
    for strategy in ("T", "S")
}

# truth is used only after fitting, for evaluation
true_uplift = test["effect"].to_numpy()
baseline_risk = test["p_no_discount"].to_numpy()

correlation = np.corrcoef(baseline_risk, true_uplift)[0, 1]
print("correlation between untreated churn risk and true response:", correlation)

scores = {
    "T-learner": learners["T"].predict(evaluation_X),
    "S-learner": learners["S"].predict(evaluation_X),
    "churn risk": chosen_model.predict_proba(evaluation_X)[:, 1],
    "oracle": true_uplift
}


def qini_coordinates(score, individual_gain):
    """Return cumulative customers saved above random targeting."""
    order = np.argsort(-np.asarray(score), kind="stable")
    fraction = np.arange(len(order) + 1) / len(order)
    cumulative = np.r_[0.0, np.cumsum(individual_gain[order])]
    above_random = cumulative - fraction * cumulative[-1]
    return fraction, above_random


# treatment was assigned at random with probability 0.5
experimental_gain = (
    (1 - evaluation_treatment) * evaluation_outcome / 0.5
    - evaluation_treatment * evaluation_outcome / 0.5
)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

for name, score in scores.items():
    x, curve = qini_coordinates(score, true_uplift)
    axes[0].plot(x, curve, label=name)

    if name != "oracle":
        x, curve = qini_coordinates(score, experimental_gain)
        axes[1].plot(x, curve, label=name)

for ax, title in zip(
    axes,
    ["Qini using simulated truth", "Qini using randomized outcomes"]
):
    ax.axhline(0, color="gray", linestyle="--", label="random targeting")
    ax.set_title(title)
    ax.set_xlabel("share of customers targeted")
    ax.set_ylabel("additional customers saved above random")
    ax.legend()

plt.tight_layout()
plt.show()


# check how closely the predicted effects match the recorded truth
recovery_rows = []

for name in ("T-learner", "S-learner"):
    predicted = scores[name]
    effect_correlation = np.nan

    if np.std(predicted) > 0 and np.std(true_uplift) > 0:
        effect_correlation = np.corrcoef(predicted, true_uplift)[0, 1]

    recovery_rows.append({
        "model": name,
        "effect RMSE": np.sqrt(np.mean((predicted - true_uplift) ** 2)),
        "effect correlation": effect_correlation,
        "predicted mean effect": predicted.mean(),
        "true mean effect": true_uplift.mean(),
        "constant-effect RMSE": np.std(true_uplift)
    })

print("\neffect recovery")
print(pd.DataFrame(recovery_rows).round(4).to_string(index=False))

segment_recovery = pd.DataFrame({
    "segment": test["segment"].to_numpy(),
    "truth": true_uplift,
    "T-learner": scores["T-learner"],
    "S-learner": scores["S-learner"]
})

print("\nmean churn reduction by segment")
print(segment_recovery.groupby("segment").mean().round(4))


# compare targeting policies at the same depths
customer_value = 120
discount_cost = 10
value_rows = []

for depth in (0.1, 0.2, 0.3, 0.5):
    number = round(depth * len(test))
    risk_order = np.argsort(-scores["churn risk"], kind="stable")[:number]

    risk_value = (
        customer_value * true_uplift[risk_order].sum()
        - discount_cost * number
    )

    for name, score in scores.items():
        selected = np.argsort(-score, kind="stable")[:number]
        saved = true_uplift[selected].sum()
        net_value = customer_value * saved - discount_cost * number

        value_rows.append({
            "depth": depth,
            "model": name,
            "customers": number,
            "true expected customers saved": saved,
            "true expected net value": net_value,
            "gain over risk targeting": net_value - risk_value
        })

value_report = pd.DataFrame(value_rows)

print("\ntargeting performance against simulated truth")
print(value_report.round(3).to_string(index=False))

*Version 3 prompt:*
why doesnt it work:

---------------------------------------------------------------------------
NameError                                 Traceback (most recent call last)
/tmp/ipykernel_24753/2410561809.py in <cell line: 0>()      17 # fit both learners without giving them the true effects      18 learners = { ---> 19     strategy: RetentionUplift(strategy, make_uplift_model()).fit(      20         training_X,      21         training_treatment,
NameError: name 'RetentionUplift' is not defined

*Reply:*
the code calls RetentionUplift and make_uplift_model, but neither is defined in the cell you pasted. my revised code depended on definitions from the first version.

paste this above # use only the recorded features... in your existing cell, then run the whole cell:

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

# keep outcomes and simulated truth out of the features
blocked = {
    "discount", "churn", "effect", "p_no_discount", "p_discount",
    "churn_no_discount", "churn_discount"
}
assert not blocked.intersection(features)

training_X = train[features].copy()
evaluation_X = test[features].copy()

evaluation_treatment = test["discount"].to_numpy()
evaluation_outcome = test["churn"].to_numpy()

# reuse the preprocessing from the churn pipeline
def make_model():
    return Pipeline([
        ("prep", clone(chosen_model["prep"])),
        ("model", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=50,
            max_features=1.0,
            random_state=42,
            n_jobs=-1
        ))
    ])

from sklearn.pipeline import Pipeline

# t-learner: fit separate control and discount models
control = train["discount"] == 0
treated = train["discount"] == 1

control_model = make_model()
control_model.fit(training_X.loc[control], train.loc[control, "churn"])

treated_model = make_model()
treated_model.fit(training_X.loc[treated], train.loc[treated, "churn"])

t_effect = (
    control_model.predict_proba(evaluation_X)[:, 1]
    - treated_model.predict_proba(evaluation_X)[:, 1]
)

# s-learner: add discount as a numeric feature
s_model = make_model()
s_model["prep"].transformers.append(
    ("discount", "passthrough", ["discount"])
)
s_model.fit(
    training_X.assign(discount=train["discount"]),
    train["churn"]
)

s_effect = (
    s_model.predict_proba(evaluation_X.assign(discount=0))[:, 1]
    - s_model.predict_proba(evaluation_X.assign(discount=1))[:, 1]
)

