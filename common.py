"""Общие функции для всех лабораторных: данные, разбиение, предобработка, проверка гипотез, метрики, результаты."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)

RANDOM_STATE = 42
N_JOBS = 6  # число параллельных процессов для GridSearchCV и ансамблей
TEST_SIZE = 0.2
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

CLF_TARGET = "NObeyesdad"
REG_TARGET = "Rings"

CLF_CLASSES = [
    "Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II",
    "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III",
]
CLF_CAT = ["Gender", "family_history_with_overweight", "FAVC", "CAEC", "SMOKE", "SCC", "CALC", "MTRANS"]
ORD_COLS = ["CAEC", "CALC"]  # порядковые шкалы частоты
ORD_LEVELS = ["no", "Sometimes", "Frequently", "Always"]

REG_CAT = ["Sex"]
REG_NUM = ["Length", "Diameter", "Height", "Whole_weight", "Shucked_weight", "Viscera_weight", "Shell_weight"]


# ---------- данные ----------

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


def _require_columns(df: pd.DataFrame, cols, name: str) -> None:
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: нет ожидаемых столбцов {sorted(missing)}")


def load_obesity():
    """Obesity Levels (UCI 544). Полные дубликаты удаляются до разбиения, чтобы не было утечки train/test.

    Классы кодируются числами 0–6 по возрастанию степени ожирения (названия в CLF_CLASSES):
    KNeighborsClassifier в sklearn 1.6 падает на строковых метках при weights='uniform'.
    """
    df = _fetch(544, "obesity").drop_duplicates().reset_index(drop=True)
    _require_columns(df, CLF_CAT + [CLF_TARGET], "Obesity")
    unknown = set(df[CLF_TARGET]) - set(CLF_CLASSES)
    if unknown:
        raise ValueError(f"Неизвестные классы в {CLF_TARGET}: {sorted(unknown)}")
    for col in ORD_COLS:
        extra = set(df[col]) - set(ORD_LEVELS)
        if extra:
            raise ValueError(f"Неожиданные значения порядковой шкалы {col}: {sorted(extra)}")
    y = df[CLF_TARGET].map({name: i for i, name in enumerate(CLF_CLASSES)}).astype(int)
    return df.drop(columns=CLF_TARGET), y


def load_abalone():
    """Abalone (UCI 1)."""
    df = _fetch(1, "abalone")
    _require_columns(df, REG_CAT + REG_NUM + [REG_TARGET], "Abalone")
    return df.drop(columns=REG_TARGET), df[REG_TARGET]


def split_clf(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def split_reg(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


# ---------- предобработка ----------

def add_bmi(X):
    """Добавляет индекс массы тела: вес (кг) / рост (м)^2."""
    X = X.copy()
    X["BMI"] = X["Weight"] / X["Height"] ** 2
    return X


def abalone_outliers(X) -> pd.Series:
    """Физически невозможная высота 0 и явные выбросы по высоте (> 0.4)."""
    return (X["Height"] == 0) | (X["Height"] > 0.4)


def make_clf_pipe(model, scale=False, bmi=False, ordinal=False):
    """Пайплайн классификации Obesity. Флаги включают техники улучшения бейзлайна."""
    nominal = [c for c in CLF_CAT if not (ordinal and c in ORD_COLS)]
    transformers = [("cat", OneHotEncoder(handle_unknown="ignore"), nominal)]
    if ordinal:
        ord_pipe = Pipeline([
            ("enc", OrdinalEncoder(categories=[ORD_LEVELS] * len(ORD_COLS))),
            ("scale", StandardScaler() if scale else "passthrough"),
        ])
        transformers.append(("ord", ord_pipe, ORD_COLS))
    transformers.append(("num", StandardScaler() if scale else "passthrough",
                         make_column_selector(dtype_include=np.number)))
    steps = [("bmi", FunctionTransformer(add_bmi))] if bmi else []
    steps += [("prep", ColumnTransformer(transformers, sparse_threshold=0)), ("model", model)]
    return Pipeline(steps)


def make_reg_pipe(model, scale=False, log_target=False, poly=False):
    """Пайплайн регрессии Abalone.

    poly — квадраты и попарные произведения числовых признаков (до масштабирования);
    log_target — модель обучается на log(1 + Rings), предсказания возвращаются в исходной шкале.
    """
    num_steps = []
    if poly:
        num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    if scale:
        num_steps.append(("scale", StandardScaler()))
    if not num_steps:
        num = "passthrough"
    elif len(num_steps) == 1:
        num = num_steps[0][1]
    else:
        num = Pipeline(num_steps)
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), REG_CAT),
        ("num", num, REG_NUM),
    ], sparse_threshold=0)
    pipe = Pipeline([("prep", prep), ("model", model)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


# ---------- проверка гипотез ----------

def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def cv_score(pipe, X, y, cv, metric, train_drop=None) -> float:
    """Средняя метрика на кросс-валидации.

    train_drop — булева маска (с тем же индексом, что X); отмеченные объекты удаляются
    только из обучающих фолдов, валидационные фолды не меняются.
    """
    if train_drop is not None and not train_drop.index.equals(X.index):
        raise ValueError("train_drop должен иметь тот же индекс, что и X")
    scores = []
    for tr, va in cv.split(X, y):
        X_fit, y_fit = X.iloc[tr], y.iloc[tr]
        if train_drop is not None:
            keep = ~train_drop.iloc[tr].to_numpy()
            X_fit, y_fit = X_fit[keep], y_fit[keep]
        fitted = clone(pipe).fit(X_fit, y_fit)
        scores.append(metric(y.iloc[va], fitted.predict(X.iloc[va])))
    return float(np.mean(scores))


def greedy_hypotheses(evaluate, hypotheses, metric_name, higher_is_better=True):
    """Последовательная проверка гипотез: каждая добавляется к уже принятым и принимается,
    только если CV-метрика строго улучшилась.

    evaluate(cfg) -> score; hypotheses — список (название, флаг).
    Возвращает (принятая конфигурация, её CV-метрика, таблица решений).
    """
    cfg = {}
    best = evaluate(cfg)
    rows = [("бейзлайн", best, "—")]
    for title, flag in hypotheses:
        trial = {**cfg, flag: True}
        score = evaluate(trial)
        better = score > best if higher_is_better else score < best
        if better:
            cfg, best = trial, score
        rows.append((title, score, "принята" if better else "отклонена"))
    table = pd.DataFrame(rows, columns=["гипотеза", metric_name, "решение"]).round(4)
    return cfg, best, table


# ---------- метрики ----------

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


# ---------- результаты ----------

def save_results(name: str, df: pd.DataFrame) -> Path:
    """Сохраняет таблицу метрик лабораторной в results/<name>.csv (читается в summary.ipynb)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


class ResultsLog:
    """Журнал метрик моделей одной лабораторной."""

    def __init__(self, lab: int, algorithm: str):
        self.lab, self.algorithm, self.rows = lab, algorithm, []

    def add(self, task, stage, model_name, metrics) -> pd.Series:
        """Добавляет метрики модели и возвращает их для показа."""
        self.rows.append({"lab": self.lab, "algorithm": self.algorithm, "task": task,
                          "stage": stage, "model": model_name, **metrics})
        return pd.Series(metrics, name=f"{model_name} / {stage}").round(4)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def show(self) -> None:
        """Отдельная таблица метрик для классификации и для регрессии."""
        from IPython.display import display

        res = self.frame()
        for task in ("classification", "regression"):
            sub = res[res.task == task]
            if len(sub):
                display(sub.dropna(axis=1, how="all").set_index(["stage", "model"])
                        .drop(columns=["lab", "algorithm", "task"]).round(4))

    def save(self, name: str) -> Path:
        return save_results(name, self.frame())
