import argparse
import platform
from time import perf_counter

import numpy as np

from optimizer import optimize, optimize_bfgs, optimize_ga


BOUNDS = [(-2.0, 2.0), (-1.0, 3.0)]
F_MIN = 0.0
SUCCESS = 1e-4
METHODS = {
    "Гибрид": optimize,
    "ГА BLX-α": optimize_ga,
    "BFGS": optimize_bfgs,
}


def rosenbrock(point):
    x1, x2 = point
    return (1 - x1) ** 2 + 100 * (x2 - x1 ** 2) ** 2


def run(method, seed, max_nfe):
    start = perf_counter()
    result = method(rosenbrock, BOUNDS, max_nfe=max_nfe, seed=seed)
    elapsed = perf_counter() - start
    return dict(result, seed=seed, error=abs(result["f"] - F_MIN), elapsed=elapsed)


def statistics(rows):
    values = [row["f"] for row in rows]
    errors = np.array([row["error"] for row in rows])
    return [
        f"{min(values):.6e}",
        f"{max(values):.6e}",
        f"{np.mean(errors):.6e}",
        f"{np.median(errors):.6e}",
        f"{np.count_nonzero(errors <= SUCCESS)}/{len(errors)} ({np.mean(errors <= SUCCESS):.1%})",
        f"{np.mean([row['elapsed'] for row in rows]):.6f}",
        f"{np.mean([row['nfe'] for row in rows]):.1f}",
    ]


def print_table(label, rows):
    print(f"\n### {label}\n")
    print("| seed | x₁ | x₂ | f(x) | Ошибка | Время, с | NFE |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        x1, x2 = row["x"]
        print(f"| {row['seed']} | {x1:.10f} | {x2:.10f} | {row['f']:.6e} | "
              f"{row['error']:.6e} | {row['elapsed']:.6f} | {row['nfe']} |")


def print_summary(results):
    names = ["Лучшее f(x)", "Худшее f(x)", "Средняя ошибка", "Медианная ошибка",
             "Успешные запуски", "Среднее время, с", "Среднее NFE"]
    print("\n### Сравнение методов\n")
    print("| Метрика | " + " | ".join(results) + " |")
    print("|---|---:|---:|---:|")
    for name, values in zip(names, zip(*(statistics(rows) for rows in results.values()))):
        print("| " + " | ".join((name, *values)) + " |")


def main():
    parser = argparse.ArgumentParser(description="Сравнение методов на функции Розенброка")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=1)
    seeds.add_argument("--runs", type=int)
    parser.add_argument("--max-nfe", type=int, default=10000)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_nfe <= 10000:
        parser.error("--max-nfe должен быть в диапазоне 1–10000")
    if args.seed < 0 or (args.runs is not None and args.runs < 1):
        parser.error("seed должен быть неотрицательным, число запусков — положительным")
    if args.plots and (args.runs is None or args.max_nfe < 2):
        parser.error("--plots требует --runs и бюджет от двух вычислений")

    seed_values = [args.seed] if args.runs is None else range(1, args.runs + 1)
    results = {
        name: [run(method, seed, args.max_nfe) for seed in seed_values]
        for name, method in METHODS.items()
    }
    print(f"Среда эксперимента: {platform.system()} {platform.release()}, "
          f"{platform.processor() or platform.machine()}, Python {platform.python_version()}, "
          f"NumPy {np.__version__}.")
    for name, rows in results.items():
        print_table(name, rows)
    if args.runs is not None:
        print_summary(results)
    if args.plots:
        from plots import save_plots

        save_plots(results, args.max_nfe)


if __name__ == "__main__":
    main()

