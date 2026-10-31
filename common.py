"""Общие функции для всех лабораторных: загрузка данных, разбиение, метрики, сохранение результатов."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

CLF_TARGET = "NObeyesdad"
REG_TARGET = "Rings"


def _fetch(uci_id: int, name: str) -> pd.DataFrame:
    """Скачивает датасет с UCI один раз и кэширует в data/."""
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    from ucimlrepo import fetch_ucirepo

    df = fetch_ucirepo(id=uci_id).data.original
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


CLF_CLASSES = [
    "Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II",
    "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III",
]


def load_obesity():
    """Obesity Levels (UCI 544). Полные дубликаты удаляются до разбиения, чтобы не было утечки train/test.

    Классы кодируются числами 0–6 по возрастанию степени ожирения (названия в CLF_CLASSES):
    KNeighborsClassifier в sklearn 1.6 падает на строковых метках при weights='uniform'.
    """
    df = _fetch(544, "obesity").drop_duplicates().reset_index(drop=True)
    unknown = set(df[CLF_TARGET]) - set(CLF_CLASSES)
    if unknown:
        raise ValueError(f"Неизвестные классы в {CLF_TARGET}: {sorted(unknown)}")
    y = df[CLF_TARGET].map({name: i for i, name in enumerate(CLF_CLASSES)}).astype(int)
    return df.drop(columns=CLF_TARGET), y


def load_abalone():
    """Abalone (UCI 1)."""
    df = _fetch(1, "abalone")
    return df.drop(columns=REG_TARGET), df[REG_TARGET]


def split_clf(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def split_reg(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def clf_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict:
    m = {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    if y_proba is not None:
        m["roc_auc_ovr"] = roc_auc_score(y_true, y_proba, multi_class="ovr", labels=classes)
    return m


def reg_metrics(y_true, y_pred) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }


def evaluate_clf(model, X_tr, y_tr, X_te, y_te) -> dict:
    """Обучает классификатор на train и считает метрики на test."""
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te) if hasattr(model, "predict_proba") else None
    return clf_metrics(y_te, model.predict(X_te), proba, getattr(model, "classes_", None))


def evaluate_reg(model, X_tr, y_tr, X_te, y_te) -> dict:
    """Обучает регрессор на train и считает метрики на test."""
    model.fit(X_tr, y_tr)
    return reg_metrics(y_te, model.predict(X_te))


def save_results(name: str, df: pd.DataFrame) -> Path:
    """Сохраняет таблицу метрик лабораторной в results/<name>.csv (читается в summary.ipynb)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path
