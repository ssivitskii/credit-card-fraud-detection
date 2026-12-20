# Credit Card Fraud Detection

Flags fraudulent credit card transactions with scikit-learn models trained on the
[ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
Only 0.17% of the transactions are fraud, so the project is about imbalanced classification:
models are compared by average precision (area under the precision–recall curve), and the
alert threshold is chosen on validation data.

> Educational project, not a production fraud system.

## Data

284,807 transactions made by European cardholders over two days in September 2013; 492 (0.17%)
are fraud. For confidentiality the original features were replaced by 28 PCA components
`V1`…`V28`. Only `Time` (seconds since the first transaction) and `Amount` are given as is.
`Class` is 1 for fraud.

The dataset was collected by Worldline and the Machine Learning Group of Université Libre de
Bruxelles (Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced
Classification*, IEEE SSCI 2015). On Kaggle it is published under the Open Database License
with contents under the Database Contents License. The CSV file is 150 MB, which exceeds
GitHub's file size limit, so it is not in the repository. `python -m fraud_detection download` fetches
the original file from the copy that TensorFlow hosts for its imbalanced data tutorial and checks its
MD5.

## Method

- **Split by time**: the oldest 60% of transactions train the models, the next 20% are for
  validation, and the newest 20% (the last ~8 hours) are the test set. This is closer to real use
  than a random split, where the model would see transactions from the future.
- **Features**: `V1`…`V28` and `Amount` (log-transformed for the linear model). `Time` is left out:
  it only counts seconds within two days and doesn't carry over to new data.
- **Models**:
  - baseline: `LogisticRegression` with `class_weight="balanced"` on standardized features;
  - challenger: `HistGradientBoostingClassifier` with L2 regularization. Its built-in early
    stopping is off because its random 10% split holds too few frauds.
- **Model choice**: the challenger replaces the baseline only if the 95% bootstrap interval of
  its validation gain in average precision lies above zero.
- **Threshold**: the one with the best F1 score on validation.
- **Test**: evaluated once, with a bootstrap 95% interval for average precision.

## Results

Output of `python -m fraud_detection train` (scikit-learn 1.10; other versions may differ in the
third decimal):

```
train       170884 transactions, 360 frauds
validation   56961 transactions,  57 frauds
test         56962 transactions,  75 frauds

Validation average precision (PR AUC):
  logistic_regression  0.756
  gradient_boosting    0.771
  boosting gain over baseline, 95% CI: [-0.021, +0.055]
Chosen model: logistic_regression, threshold 0.999985 (best F1 on validation)

Test average precision: 0.747 (95% CI 0.631-0.856)
Test ROC AUC: 0.982
Test precision 0.961, recall 0.653, F1 0.778 at threshold 0.999985
Confusion matrix (rows = true, columns = predicted; legit, fraud):
[[56885     2]
 [   26    49]]
```

Gradient boosting looks slightly better on validation, but the difference is within noise, so
the simpler logistic regression is kept. On the test period it catches 49 of 75 frauds with 2
false alarms among 56,887 legitimate transactions.

Limitations:

- The validation and test sets hold only 57 and 75 frauds, so all metrics are rough
  (see the interval for average precision).
- With `class_weight="balanced"` the outputs are ranking scores, not calibrated probabilities.
  This is why the threshold is so close to 1.
- The data covers two days and the features are anonymized, so there is little room for feature
  engineering, and the results may not carry over to other periods.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m fraud_detection download
```

## Usage

Run the commands from the repository root.

Train, choose and evaluate the model (prints the output above):

```bash
python -m fraud_detection train
```

The model is saved to `models/fraud_model.joblib`. To change the path, put `--model-path PATH`
before the subcommand.

Score transactions from a CSV file with columns `V1`…`V28` and `Amount` (other columns are
ignored). For example, take the last 5,000 transactions of the dataset:

```bash
(head -n 1 data/creditcard.csv; tail -n 5000 data/creditcard.csv) > recent.csv
python -m fraud_detection predict recent.csv -o scores.csv
```

```
3 of 5000 transactions flagged as fraud
```

`scores.csv` has the columns `row`, `fraud_probability` and `is_fraud`. Without `-o`, the scores are
printed to stdout.

## Tests

```bash
python -m pytest
```

Most tests use small synthetic data. The test on the real dataset runs only after `download`.

## Project structure

```
fraud_detection/
  data.py       # download with checksum, loading, time-based split
  model.py      # models, training and selection, threshold, evaluation, scoring
  __main__.py   # command-line interface
tests/
  test_fraud_detection.py
```
