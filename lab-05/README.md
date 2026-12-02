# Лабораторная работа №5 — методы имитации явлений природы

**Вариант 4.** Минимизация функции Розенброка на $[-2,2]\times[-1,3]$ гибридом генетического алгоритма BLX-α и BFGS с численным градиентом.

## Файлы

- [Отчёт](report.md) — постановка, алгоритм, параметры, все 90 запусков и вывод.
- [Оптимизатор](optimizer.py) — реализация методов и функция `optimize()` для «Битвы методов».
- [Запуск экспериментов](run.py), [построение графиков](plots.py) и [зависимости](requirements.txt).
- [Сходимость](img/convergence.svg), [распределение ошибок](img/boxplot.svg) и [траектории поиска](img/contours.svg).

## Google Colab

[Открыть ноутбук в Google Colab](https://colab.research.google.com/github/Doney888/methods-of-optimization/blob/main/lab-05/lab05.ipynb) · [Файл ноутбука](lab05.ipynb)

Ноутбук содержит сохранённый вывод запуска, сравнительную таблицу и графики. Для повторного расчёта выбери «Среда выполнения → Выполнить все».

## Запуск

Из каталога `lab-05`:

```bash
python -m pip install -r requirements.txt
python run.py --seed 1
python run.py --runs 30 --plots
```

## Результат

Точный минимум — $f(1,1)=0$. Порог ошибки $10^{-4}$ достигнут в 30 из 30 запусков гибрида, в 28 из 30 запусков ГА и в 30 из 30 запусков BFGS.

[Исходное задание](https://drive.google.com/file/d/1rkLVIRMeYevZesi6xYaheDq9caJRvK63/view).
