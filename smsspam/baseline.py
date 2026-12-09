"""B1 pipeline shared by the notebooks: TF-IDF + logistic regression with the settings from
configs/experiments.toml. P variants only change the text that goes in."""

import time
import tomllib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from smsspam.data import ROOT
from smsspam.preprocess import Transform, identity


def load_experiments() -> dict:
    with open(ROOT / "configs" / "experiments.toml", "rb") as f:
        return tomllib.load(f)


def make_vectorizer(exp: dict) -> TfidfVectorizer:
    tf = exp["b1"]["tfidf"]
    return TfidfVectorizer(**{**tf, "ngram_range": tuple(tf["ngram_range"])})


def make_logreg(exp: dict, C: float) -> LogisticRegression:
    lr = exp["b1"]["logreg"]
    return LogisticRegression(C=C, solver=lr["solver"], l1_ratio=lr["l1_ratio"], max_iter=lr["max_iter"],
                              class_weight=None if lr["class_weight"] == "none" else lr["class_weight"],
                              random_state=42)


def fit_score(exp: dict, C: float, train_text, y_train, eval_texts: dict, transform: Transform = identity):
    """Fit TF-IDF + LR on transformed train text; return P(spam) for each eval set and timings."""
    t0 = time.perf_counter()
    vec = make_vectorizer(exp)
    X = vec.fit_transform([transform(t) for t in train_text])
    model = make_logreg(exp, C).fit(X, np.asarray(y_train))
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    scores = {k: model.predict_proba(vec.transform([transform(t) for t in v]))[:, 1] for k, v in eval_texts.items()}
    return scores, {"fit_s": fit_s, "predict_s": time.perf_counter() - t0, "n_features": X.shape[1]}
