<div align="center">

# 💳 Credit Card Fraud Detection

**Catch fraudulent card transactions when only 1 in 580 of them is fraud.**

[![Tests](https://github.com/ssivitskii/credit-card-fraud-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/ssivitskii/credit-card-fraud-detection/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Test PR AUC](https://img.shields.io/badge/test%20PR%20AUC-0.747-6C5CE7)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<img src="docs/overview.png" alt="Precision-recall curves of both models on validation and of the chosen model on the test set" width="860">

</div>

> [!NOTE]
> This is an educational project, not a production fraud system.

## ✨ Overview

The model looks at a card transaction and returns a fraud score. A transaction with a score
above the alert threshold is flagged for review.

- **Data:** the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
  284,807 transactions over two days, 492 of them fraud (0.17%)
- **Split by time:** train on the oldest 60%, choose on the next 20%, test on the newest 20%.
  The model never sees transactions from the future
- **Models:** logistic regression as the baseline, gradient boosting as the challenger
- **Metric:** average precision (PR AUC). With so few frauds, accuracy and even ROC AUC look
  great for almost any model and say little
- **Honest choice:** the model, the threshold and every setting are picked on validation. The
  test set is scored once, with a bootstrap confidence interval
- **Interface:** a command-line tool with `download`, `train` and `predict` commands

## 🚀 Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/ssivitskii/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m fraud_detection download   # 150 MB, checked by MD5
python -m fraud_detection train
```

## 📊 Results

| Split | Period | Transactions | Frauds |
|---|---|---:|---:|
| Train | hours 0–33 | 170,884 | 360 |
| Validation | hours 33–40 | 56,961 | 57 |
| Test | hours 40–48 | 56,962 | 75 |

**Which model?** On validation, gradient boosting scores a little higher: average precision
0.771 against 0.756 for logistic regression. The 95% bootstrap interval of that gain is
[−0.021, +0.055], so the gain may well be noise. The rule is simple: the challenger wins only if
the whole interval is above zero. Here it is not, so the simpler logistic regression stays.

**How well does it work?** On the test period:

| Metric | Value |
|---|---:|
| Average precision (PR AUC) | **0.747** (95% CI 0.631–0.856) |
| ROC AUC | 0.982 |
| Frauds caught (recall) | 49 of 75 (65%) |
| Alerts that are fraud (precision) | 49 of 51 (96%) |
| False alarms | 2 of 56,887 legitimate transactions |

The threshold maximises F1 on validation. A lower one would catch more fraud at the cost of more
false alarms; the right trade-off depends on how expensive a missed fraud is compared with a
review.

**Limitations:**

- Validation and test hold only 57 and 75 frauds, so every number above is rough.
- Gradient boosting with default settings breaks on this data: its early stopping holds out a
  random 10% with only a few dozen frauds and stops after ~10 trees. It needs early stopping
  off and L2 regularization.
- `class_weight="balanced"` pushes the scores towards 1, so they rank transactions well but are
  not real probabilities. That is why the threshold is 0.999985.
- The data covers two days and the features are anonymized, so the results may not carry over
  to other periods or banks.

## 🛠 Usage

Run the commands from the repository root.

### Train

```bash
python -m fraud_detection train
```

```text
train       170884 transactions, 360 frauds
validation   56961 transactions,  57 frauds
test         56962 transactions,  75 frauds

Validation average precision (PR AUC):
  logistic_regression  0.756
  gradient_boosting    0.771
  boosting gain over baseline, 95% CI: [-0.021, +0.055]
Chosen model: logistic_regression, threshold 0.999985 (best F1 on validation)

Test average precision: 0.747 (95% CI 0.631-0.856)
...
Model saved to models/fraud_model.joblib
```

The full output also shows ROC AUC, precision, recall and the confusion matrix. The numbers above
come from scikit-learn 1.10; other versions may differ in the third decimal.

### Predict

Give it a CSV file with the columns `V1`…`V28` and `Amount`. Other columns are ignored. For
example, take the last 5,000 transactions of the dataset:

```bash
(head -n 1 data/creditcard.csv; tail -n 5000 data/creditcard.csv) > recent.csv
python -m fraud_detection predict recent.csv -o scores.csv
```

```text
3 of 5000 transactions flagged as fraud
```

`scores.csv` has the columns `row`, `fraud_probability` and `is_fraud`. Without `-o` the scores
go to stdout.

Use `--model-path PATH` before the command to store or load the model elsewhere,
for example `python -m fraud_detection --model-path my_model.joblib train`.

## 📚 Data

The transactions were made by European cardholders in September 2013. To protect them, the
original features were replaced by 28 PCA components `V1`…`V28`. Only `Time` (seconds since
the first transaction) and `Amount` are left as they were. `Class` is 1 for fraud.

`Time` is not used as a feature: it only counts seconds within these two days and means nothing
for new data. `Amount` is log-transformed for the logistic regression.

The dataset was collected by Worldline and the Machine Learning Group of Université Libre de
Bruxelles (Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced
Classification*, IEEE SSCI 2015). On Kaggle it is published under the Open Database License, its
contents under the Database Contents License.

The 150 MB file is too big for GitHub, so it is not in the repository. `download` takes the
original file from the copy that TensorFlow hosts for its
[imbalanced data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data)
and checks its MD5.

## 🧪 Tests

```bash
python -m pytest
```

Most tests run on small synthetic data with the real schema. They cover the time split, the
threshold choice, training, scoring and input checks, the checksum on download and the CLI. One
more test trains on the real dataset; it runs once you have downloaded it. GitHub Actions runs
the tests on Python 3.11–3.13 and the full download, train and predict cycle on 3.13.

## 📁 Project structure

```text
credit-card-fraud-detection/
├── fraud_detection/
│   ├── data.py         # download with checksum, loading, time-based split
│   ├── model.py        # models, model choice, threshold, evaluation, scoring
│   └── __main__.py     # command-line interface
├── tests/
│   └── test_fraud_detection.py
├── docs/
│   └── overview.png
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

## 📄 License

The code is released under the [MIT License](LICENSE). The dataset keeps its original terms (see [Data](#-data)).
