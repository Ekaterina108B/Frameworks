"""Собственная реализация дерева решений CART (классификация и регрессия).

Создаётся ячейкой в lab3_decision_tree.ipynb; используется в лабораторных 3–5.
"""
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

FEATURE_EPS = 1e-7  # значения признака, отличающиеся меньше, считаются равными (как в sklearn)


class _BaseTree(BaseEstimator):
    """Общая часть: жадное построение дерева и предсказание. Подклассы задают критерий разбиения."""

    def _check_params(self):
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError(f"max_depth должен быть >= 1 или None, получено {self.max_depth}")
        if self.min_samples_split < 2:
            raise ValueError(f"min_samples_split должен быть >= 2, получено {self.min_samples_split}")
        if self.min_samples_leaf < 1:
            raise ValueError(f"min_samples_leaf должен быть >= 1, получено {self.min_samples_leaf}")

    def _n_split_features(self, n_features):
        """Сколько признаков рассматривать в каждом узле (параметр max_features)."""
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, Integral) and not isinstance(mf, bool) and mf >= 1:
            return min(int(mf), n_features)
        if isinstance(mf, Real) and 0 < mf <= 1:
            return max(1, int(mf * n_features))
        raise ValueError(f"Недопустимое max_features: {mf!r}")

    def _fit_tree(self, X, y):
        self._check_params()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0 or len(X) != len(y):
            raise ValueError(f"Ожидается непустая матрица X и y той же длины, получено {X.shape} и {len(y)}")
        self.n_features_in_ = X.shape[1]
        self._n_candidates = self._n_split_features(X.shape[1])
        self._rng = np.random.default_rng(self.random_state)
        self._nodes = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}
        self._depth_seen = 0
        self._grow(X, y, depth=0)
        self.feature_ = np.array(self._nodes["feature"], dtype=int)
        self.threshold_ = np.array(self._nodes["threshold"], dtype=float)
        self.left_ = np.array(self._nodes["left"], dtype=int)
        self.right_ = np.array(self._nodes["right"], dtype=int)
        self.value_ = np.array(self._nodes["value"], dtype=float)
        self.depth_ = self._depth_seen
        self.n_leaves_ = int((self.left_ < 0).sum())
        del self._nodes, self._rng, self._depth_seen, self._n_candidates
        return self

    def _grow(self, X, y, depth):
        """Создаёт узел для объектов (X, y) и рекурсивно строит поддерево. Возвращает номер узла."""
        nodes = self._nodes
        node = len(nodes["feature"])
        nodes["feature"].append(-1)
        nodes["threshold"].append(np.nan)
        nodes["left"].append(-1)
        nodes["right"].append(-1)
        nodes["value"].append(self._leaf_value(y))
        self._depth_seen = max(self._depth_seen, depth)

        n = len(y)
        if ((self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split or n < 2 * self.min_samples_leaf or self._is_pure(y)):
            return node
        split = self._best_split(X, y)
        if split is None:  # нет допустимого порога ни по одному признаку
            return node
        f, thr = split
        go_left = X[:, f] <= thr
        nodes["feature"][node] = f
        nodes["threshold"][node] = thr
        nodes["left"][node] = self._grow(X[go_left], y[go_left], depth + 1)
        nodes["right"][node] = self._grow(X[~go_left], y[~go_left], depth + 1)
        return node

    def _best_split(self, X, y):
        """Лучшее разбиение (признак, порог) среди кандидатов или None."""
        n, m = len(y), self.min_samples_leaf
        stats = self._split_stats(y)
        n_left = np.arange(1, n)  # разрез после позиции i: слева i + 1 объектов
        size_ok = (n_left >= m) & (n - n_left >= m)
        if self._n_candidates >= X.shape[1]:
            features, limit = range(X.shape[1]), X.shape[1]
        else:
            # Случайный порядок признаков. Как в sklearn, в лимит max_features засчитываются все
            # просмотренные признаки, в том числе постоянные в узле; дальше просмотр продолжается,
            # только если все просмотренные признаки оказались постоянными
            features, limit = self._rng.permutation(X.shape[1]), self._n_candidates
        best_cost, best, visited, nonconst = np.inf, None, 0, False
        for f in features:
            if visited >= limit and nonconst:
                break
            visited += 1
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            if xs[-1] <= xs[0] + FEATURE_EPS:  # признак постоянен в узле
                continue
            nonconst = True
            valid = size_ok & (xs[1:] > xs[:-1] + FEATURE_EPS)  # порог только между различными значениями
            if not valid.any():
                continue
            cost = np.where(valid, self._split_cost(stats[order], n_left), np.inf)
            i = int(np.argmin(cost))
            if cost[i] < best_cost:
                thr = (xs[i] + xs[i + 1]) / 2
                if thr == xs[i + 1]:  # защита от ошибки округления
                    thr = xs[i]
                best_cost, best = cost[i], (int(f), thr)
        return best

    def find_best_split(self, X, y):
        """Лучшее разбиение (признак, порог) для объектов (X, y) по всем признакам или None.

        Не меняет обученное дерево; используется для проверки корректности поиска разбиений.
        """
        self._n_candidates, self._rng = np.asarray(X).shape[1], None
        try:
            return self._best_split(np.asarray(X, dtype=float), self._encode(y))
        finally:
            del self._n_candidates, self._rng

    def apply(self, X):
        """Номер листа для каждого объекта: все объекты спускаются по дереву одновременно."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Ожидается {self.n_features_in_} признаков, получено {X.shape}")
        node = np.zeros(len(X), dtype=int)
        while True:
            rows = np.flatnonzero(self.left_[node] >= 0)  # объекты, ещё не дошедшие до листа
            if len(rows) == 0:
                return node
            cur = node[rows]
            go_left = X[rows, self.feature_[cur]] <= self.threshold_[cur]
            node[rows] = np.where(go_left, self.left_[cur], self.right_[cur])


class MyDecisionTreeClassifier(ClassifierMixin, _BaseTree):
    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        if self.criterion not in ("gini", "entropy"):
            raise ValueError(f"criterion должен быть 'gini' или 'entropy', получено {self.criterion!r}")
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        self._onehot = np.eye(len(self.classes_))
        return self._fit_tree(X, codes)

    def _encode(self, y):
        """Метки классов -> номера в classes_ (только для классов, известных после fit)."""
        y = np.asarray(y)
        codes = np.searchsorted(self.classes_, y)
        known = codes < len(self.classes_)
        if not known.all() or (self.classes_[codes] != y).any():
            raise ValueError("В y есть классы, которых не было при обучении")
        return codes

    def _leaf_value(self, y):
        return np.bincount(y, minlength=len(self.classes_)) / len(y)  # распределение классов в листе

    def _is_pure(self, y):
        return bool((y == y[0]).all())

    def _split_stats(self, y):
        return self._onehot[y]

    def _split_cost(self, stats, n_left):
        """Взвешенная неоднородность потомков для каждого разреза (длина n − 1)."""
        n = len(stats)
        left = np.cumsum(stats, axis=0)[:-1]  # счётчики классов слева
        right = stats.sum(axis=0) - left
        n_l, n_r = n_left[:, None], (n - n_left)[:, None]
        if self.criterion == "gini":
            return n - (left ** 2).sum(axis=1) / n_left - (right ** 2).sum(axis=1) / (n - n_left)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent_l = -np.where(left > 0, left * np.log(left / n_l), 0.0).sum(axis=1)
            ent_r = -np.where(right > 0, right * np.log(right / n_r), 0.0).sum(axis=1)
        return ent_l + ent_r

    def predict_proba(self, X):
        return self.value_[self.apply(X)]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MyDecisionTreeRegressor(RegressorMixin, _BaseTree):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None,
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        return self._fit_tree(X, np.asarray(y, dtype=float))

    def _encode(self, y):
        return np.asarray(y, dtype=float)

    def _leaf_value(self, y):
        return y.mean()

    def _is_pure(self, y):
        return bool(np.ptp(y) == 0)

    def _split_stats(self, y):
        return y - y.mean()  # центрирование уменьшает ошибки округления в накопленных суммах

    def _split_cost(self, stats, n_left):
        """SSE потомков без постоянного слагаемого Σy²: −(s_l²/n_l + s_r²/n_r)."""
        s_l = np.cumsum(stats)[:-1]
        s_r = stats.sum() - s_l
        return -(s_l ** 2 / n_left + s_r ** 2 / (len(stats) - n_left))

    def predict(self, X):
        return self.value_[self.apply(X)]
