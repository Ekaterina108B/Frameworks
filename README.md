# Машинное обучение: лабораторные работы 1–5

## Лабораторные работы

| № | Алгоритм | Ноутбук |
|---|----------|---------|
| 1 | KNN | `lab1_knn.ipynb` |
| 2 | Логистическая и линейная регрессия | `lab2_linear.ipynb` |
| 3 | Решающее дерево | `lab3_decision_tree.ipynb` |
| 4 | Случайный лес | `lab4_random_forest.ipynb` |
| 5 | Градиентный бустинг | `lab5_gradient_boosting.ipynb` |
| — | Итоги и сравнение всех алгоритмов | `summary.ipynb` |

## Наборы данных

- **Классификация:** [Estimation of Obesity Levels Based on Eating Habits and Physical Condition, UCI 544](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition). Целевая переменная `NObeyesdad` (7 классов). Задача: скрининг риска ожирения по анкете о питании и образе жизни.
- **Регрессия:** [Abalone, UCI 1](https://archive.ics.uci.edu/dataset/1/abalone). Целевая переменная `Rings` (возраст = Rings + 1.5). Задача: оценка возраста моллюска по физическим измерениям вместо трудоёмкого подсчёта колец под микроскопом.

## Метрики

- **Классификация:** macro-F1 (основная), accuracy, ROC-AUC (one-vs-rest)
- **Регрессия:** MAE (основная), RMSE, R²

## Результаты (улучшенные бейзлайны sklearn, test)

| Алгоритм | Obesity macro-F1 | Obesity ROC-AUC | Abalone MAE | Abalone R² |
|---|---|---|---|---|
| KNN | 0.964 | 0.980 | **1.501** | 0.542 |
| Логистическая / линейная (Ridge) | 0.966 | 0.997 | 1.555 | **0.569** |
| Решающее дерево | 0.975 | 0.986 | 1.620 | 0.495 |
| Случайный лес | **0.983** | **0.9999** | 1.510 | 0.553 |
| Градиентный бустинг | 0.980 | **0.9999** | 1.543 | 0.530 |