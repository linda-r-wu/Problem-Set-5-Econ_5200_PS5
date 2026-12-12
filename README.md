[README.md](https://github.com/user-attachments/files/36252036/README.md)
# Churn Prediction and Retention Targeting

## Objective

I built and evaluated a churn model, then tested whether targeting customers by churn risk actually makes retention discounts worthwhile.

## Methodology

- I simulated 8,000 customers with behavioral features, three customer segments, and known churn probabilities with and without a discount. I randomly assigned discounts to half of the customers and recorded their true responses.
- I built a scikit-learn pipeline with imputation, scaling, encoding, and an estimator, keeping preprocessing inside cross-validation folds.
- I measured preprocessing leakage and compared it with a deliberately leaky feature-selection step that used outcomes before cross-validation.
- I tuned penalized logistic regression and a random forest using nested cross-validation, then compared held-out average precision with individual and paired bootstrap intervals.
- I evaluated accuracy, ROC AUC, average precision, Brier score, calibration error, and minimum cost under a 10:1 error-cost ratio.
- I calculated top-decile lift and planned retention value at several targeting depths, using a customer value of $120, a $10 discount, and an assumed save rate of 25%.
- I compared risk targeting, random targeting, and targeting by the known true discount effect, then planned a randomized experiment to estimate response by segment.
- I packaged the prediction pipeline in `src/churn_pipeline.py`, with `build_pipeline`, `evaluate`, and `targeting_value`, an end-to-end example, and an assertion that caught a deliberate preprocessing leak. I also evaluated the pipeline on 5,000 newly simulated customers.
- I used AI to implement T-learner and S-learner uplift models, then revised the code for my objects and columns, added a check for the correlation between baseline risk and response, and kept simulated truth out of model fitting. I compared both learners using Qini curves and recorded true effects.
- I wrote a memo for the growth lead and a final notebook cell recording the simulation settings and the source of every number in the memo.

## Key Findings

### The churn model predicts risk reasonably well

I selected logistic regression because its mean nested cross-validation average precision was 0.4782, compared with 0.4641 for the forest. Its held-out advantage was much less certain:

| Model | Test average precision | 95% bootstrap interval |
|---|---:|---:|
| Logistic regression | 0.4613 | 0.4168–0.5116 |
| Random forest | 0.4566 | 0.4119–0.5055 |

The paired average-precision gap was 0.0047, with an interval of −0.0113 to 0.0203, so I could not claim a clear test-set winner.

| Logistic regression metric | Held-out result |
|---|---:|
| Accuracy at 0.5 | 0.831 |
| ROC AUC | 0.770 |
| Average precision | 0.461 |
| Minimum cost, 10:1 | 0.677 |
| Brier score | 0.125 |
| Calibration error | 0.0210 |
| Top-decile lift | 3.11 |

Mean predicted churn was 18.47%, compared with observed churn of 18.21%. I treated the probabilities as reasonably calibrated for the existing randomized discount policy, rather than as untreated churn probabilities. The minimum-cost figure searches thresholds on the evaluation rows, so it is a descriptive best-case result rather than an independently validated decision rule.

### Leakage can be small without being harmless in general

Preprocessing before cross-validation increased average precision by only 0.000023, which was small relative to the variation across folds. The deliberately leaky outcome-based feature selection raised average precision from 0.2356 to 0.4432, showing that the comparison could detect a substantial leak.

### High churn risk does not mean a strong discount response

The high-risk segment had an average untreated churn probability of 0.416 and no true discount effect. Price-sensitive customers had lower untreated risk of 0.216 but an average churn reduction of 0.178, while loyal customers had a smaller reduction of 0.022.

Under the assumed 25% save rate, targeting 20% of customers appeared to produce the highest planned net value among the tested depths, at $2,040.59. The recorded truth showed why that assumption was misleading: risk targeting at the same depth instead had a true expected net value of −$4,048.75.

For the highest-risk tenth, 239 of the 240 targeted customers had no true response, wasting $2,390 in discounts and producing a true expected net loss of $2,345.13.

### Uplift targeting recovered useful differences in response

| Effect-recovery measure | T-learner | S-learner |
|---|---:|---:|
| Effect RMSE | 0.072 | 0.056 |
| Correlation with true effect | 0.769 | 0.837 |
| Predicted effect for high-risk customers | 0.006 | 0.003 |
| Predicted effect for price-sensitive customers | 0.181 | 0.180 |

Both learners improved on the constant-effect RMSE benchmark of 0.091. The S-learner recovered individual effects more accurately overall, although the T-learner produced slightly higher value at some targeting depths.

| Targeting depth | Risk targeting: true expected net value | T-learner: true expected net value | S-learner: true expected net value |
|---|---:|---:|---:|
| 10% | −$2,345.13 | $4,450.28 | $4,367.55 |
| 20% | −$4,048.75 | $7,320.48 | $7,278.52 |
| 30% | −$2,864.70 | $7,521.73 | $8,342.72 |
| 50% | $287.98 | $5,356.82 | $6,174.15 |

At 20% targeting, the T-learner improved true expected net value over risk targeting by $11,369.23. These are expected values calculated from simulated truth, not realized revenue or guaranteed returns in a real business. Choosing a depth after examining these results would need another independent evaluation.

## Recommendation

I would use the churn model to monitor cancellation risk and test a discount policy based on estimated response before expanding it. The quantity the business needs is the reduction in churn caused by offering a discount, conditional on customer features, rather than the probability of churn under the existing policy.

My proposed experiment randomly assigns discounts within customer segments and compares churn over the same follow-up period. The planning calculation calls for 1,908 customers and a $9,540 discount budget, excluding operating costs. The simulated data already contain randomized treatment, which makes the uplift comparison possible; fitting the same learners to observational discounts alone would not remove confounding.

## Tools

Python, NumPy, pandas, SciPy, scikit-learn, and Matplotlib.
