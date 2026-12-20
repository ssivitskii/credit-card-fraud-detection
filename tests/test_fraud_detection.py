import hashlib

import numpy as np
import pandas as pd
import pytest

from fraud_detection import data as d
from fraud_detection import model as m
from fraud_detection.__main__ import main


def synthetic_transactions(n: int = 4000, fraud_rate: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Small dataset with the real schema; frauds are shifted in V1..V3 and spend more."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df[["V1", "V2", "V3"]] += 3 * y[:, None]
    df["Amount"] = rng.exponential(50, n) * (1 + 3 * y)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Class"] = y
    return df


@pytest.fixture(scope="module")
def synthetic_result():
    return m.train(synthetic_transactions())


def test_time_split_is_chronological_and_complete():
    df = synthetic_transactions(n=1000)
    train, val, test = d.time_split(df)
    assert (len(train), len(val), len(test)) == (600, 200, 200)
    assert train["Time"].max() <= val["Time"].min()
    assert val["Time"].max() <= test["Time"].min()


def test_best_f1_threshold_separates_perfectly_ranked_scores():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    threshold = m.best_f1_threshold(y, proba)
    assert ((proba >= threshold).astype(int) == y).all()


def test_train_on_synthetic_data(synthetic_result):
    r = synthetic_result
    assert r.model_name in m.build_models()
    assert set(r.val_ap) == set(m.build_models())
    assert r.test_ap_ci[0] <= r.test_ap <= r.test_ap_ci[1]
    assert r.test_ap > 0.9 and r.test_recall > 0.8
    assert r.test_confusion.sum() == r.split_sizes["test"][0]


def test_score_flags_by_saved_threshold(synthetic_result, tmp_path):
    path = tmp_path / "model.joblib"
    m.save(synthetic_result, path)
    bundle = m.load(path)
    df = synthetic_transactions(n=500, seed=1)
    scores = m.score(bundle, df)
    assert scores["fraud_probability"].between(0, 1).all()
    assert (scores["is_fraud"] == (scores["fraud_probability"] >= bundle["threshold"])).all()
    flagged_rate = scores.groupby(df["Class"])["is_fraud"].mean()
    assert flagged_rate[1] > 0.8 > 0.05 > flagged_rate[0]


@pytest.mark.parametrize(
    "change",
    [
        lambda df: df.drop(columns="V7"),
        lambda df: df.assign(Amount=-1.0),
        lambda df: df.assign(V1=np.nan),
    ],
)
def test_score_rejects_invalid_input(synthetic_result, change):
    bundle = {"model": synthetic_result.model, "threshold": synthetic_result.threshold}
    with pytest.raises(ValueError):
        m.score(bundle, change(synthetic_transactions(n=50)))


def test_download_verifies_checksum(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("Time,Class\n0,0\n")
    target = tmp_path / "data" / "creditcard.csv"
    good_md5 = hashlib.md5(source.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="Checksum mismatch"):
        d.download(target, url=source.as_uri(), md5="0" * 32)
    assert not target.exists() and not target.with_suffix(".csv.part").exists()

    assert d.download(target, url=source.as_uri(), md5=good_md5) == target
    assert target.read_bytes() == source.read_bytes()


def test_cli_predict(synthetic_result, tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    m.save(synthetic_result, model_path)
    transactions = tmp_path / "transactions.csv"
    synthetic_transactions(n=20, seed=2).to_csv(transactions, index=False)
    output = tmp_path / "scores.csv"

    assert main(["--model-path", str(model_path), "predict", str(transactions), "-o", str(output)]) == 0
    scores = pd.read_csv(output)
    assert list(scores.columns) == ["row", "fraud_probability", "is_fraud"]
    assert len(scores) == 20
    assert "transactions flagged as fraud" in capsys.readouterr().err


def test_cli_predict_without_model(tmp_path, capsys):
    transactions = tmp_path / "transactions.csv"
    synthetic_transactions(n=5).to_csv(transactions, index=False)
    assert main(["--model-path", str(tmp_path / "missing.joblib"), "predict", str(transactions)]) == 1
    assert "Run `python -m fraud_detection train` first" in capsys.readouterr().err


@pytest.mark.skipif(not d.DATA_PATH.exists(), reason="run `python -m fraud_detection download` first")
def test_real_dataset_quality():
    df = d.load_data()
    assert df.shape == (284_807, 31) and df["Class"].sum() == 492
    result = m.train(df)
    assert result.test_ap >= 0.6
    assert result.test_roc_auc >= 0.95
