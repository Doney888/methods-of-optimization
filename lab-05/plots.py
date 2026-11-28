"""Векторные графики для отчёта. SVG позволяет открыть их в браузере."""

from html import escape
from pathlib import Path

import numpy as np


COLORS = ("#124e83", "#b85817", "#207563")
GRID = "#dce4ea"
INK = "#25394a"
ERROR_FLOOR = 1e-24


class Chart:
    def __init__(self, width, height, title):
        self.width, self.height = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img">',
            f"<title>{escape(title)}</title>",
            "<style>text{font-family:Arial,sans-serif;fill:#25394a}</style>",
            f'<rect width="{width}" height="{height}" fill="white"/>',
        ]
        self.text(width / 2, 28, title, size=19)

    def text(self, x, y, value, size=12, anchor="middle"):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
                          f'text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, dash="", width=1):
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def path(self, x, y, color, width=1.5):
        points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
        self.parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                          f'stroke-width="{width}" stroke-linejoin="round"/>')

    def dot(self, x, y, color, radius=4, fill=None):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" '
                          f'fill="{fill or color}" stroke="{color}" stroke-width="1.4"/>')

    def save(self, path):
        Path(path).write_text("\n".join([*self.parts, "</svg>"]), encoding="utf-8")


def error_logs(values):
    return np.log10(np.maximum(values, ERROR_FLOOR))


def log_grid(chart, exponents, left, right, y):
    for tick in exponents:
        chart.line(left, y(tick), right, y(tick))
        chart.text(left - 8, y(tick) + 4, f"1e{tick:+d}", anchor="end")


def convergence(results, budget, target):
    chart = Chart(850, 440, "Сходимость на функции Розенброка, seed = 1")
    first = [rows[0] for rows in results.values()]
    histories = [error_logs(row["history"]) for row in first]
    low = 4 * int(np.floor(min(-4, *(np.min(h) for h in histories)) / 4))
    high = 4 * int(np.ceil(max(0, *(np.max(h) for h in histories)) / 4))
    x = lambda nfe: 70 + 748 * np.log10(nfe) / np.log10(budget)
    y = lambda value: 340 - 275 * (value - low) / (high - low)
    chart.text(70, 51, "Ошибка, лог. шкала", anchor="start")
    log_grid(chart, range(low, high + 1, 4), 70, 818, y)
    ticks = sorted({1, budget, *(tick for tick in (10, 100, 1000) if tick < budget / 1.5)})
    for tick in ticks:
        chart.line(x(tick), 65, x(tick), 340)
        chart.text(x(tick), 361, str(tick))
    for switch in first[0]["switches"]:
        chart.line(x(switch), 65, x(switch), 340, color="#9baebd", dash="3 4")
    for (label, _), history, color, legend_x in zip(results.items(), histories, COLORS, (76, 237, 419)):
        changes = np.flatnonzero(np.r_[True, history[1:] < history[:-1]])
        steps = np.repeat(changes + 1, 2)[1:]
        levels = np.repeat(history[changes], 2)[:-1]
        chart.path(x(np.r_[steps, len(history)]), y(np.r_[levels, history[-1]]), color, 2)
        chart.dot(x(len(history)), y(history[-1]), color, 2.8)
        chart.line(legend_x, 413, legend_x + 22, 413, color, width=2)
        chart.text(legend_x + 28, 417, label, anchor="start")
    chart.line(595, 413, 617, 413, color="#9baebd", dash="3 4")
    chart.text(623, 417, "Смена метода в гибриде", anchor="start")
    chart.text(444, 383, "Вычисления целевой функции (NFE), лог. шкала")
    chart.save(target)


def boxplot(results, target):
    chart = Chart(750, 426, "Распределение ошибок по запускам")
    datasets = [error_logs([row["error"] for row in rows]) for rows in results.values()]
    low = 4 * int(np.floor(min(-4, *(np.min(d) for d in datasets)) / 4))
    high = 4 * int(np.ceil(max(-4, *(np.max(d) for d in datasets)) / 4))
    if low == high:
        high += 4
    y = lambda value: 347 - 280 * (value - low) / (high - low)
    chart.text(70, 52, "Абсолютная ошибка, лог. шкала", anchor="start")
    log_grid(chart, range(low, high + 1, 4), 70, 715, y)
    chart.line(70, y(-4), 715, y(-4), color="#9c3d39", dash="6 4")
    chart.text(712, max(62, y(-4) - 6), "Порог 10⁻⁴", anchor="end")
    for x, label, data, color in zip((177, 391, 605), results, datasets, COLORS):
        q1, median, q3 = np.quantile(data, [0.25, 0.5, 0.75])
        gap = 1.5 * (q3 - q1)
        inside = data[(data >= q1 - gap) & (data <= q3 + gap)]
        bottom, top = inside.min(), inside.max()
        chart.line(x, y(bottom), x, y(top), color)
        for cap in (bottom, top):
            chart.line(x - 16, y(cap), x + 16, y(cap), color)
        chart.parts.append(f'<rect x="{x - 37}" y="{y(q3):.2f}" width="74" '
                           f'height="{max(1, y(q1) - y(q3)):.2f}" '
                           f'fill="white" stroke="{color}" stroke-width="2"/>')
        chart.line(x - 37, y(median), x + 37, y(median), color, width=2)
        for outlier in data[(data < bottom) | (data > top)]:
            chart.dot(x, y(outlier), color, 3, "white")
        chart.text(x, 373, label, size=14)
    chart.text(376, 405, "Квартили и усы 1,5 IQR рассчитаны на шкале log₁₀")
    chart.save(target)


def contours(results, target):
    chart = Chart(1040, 427, "Траектории лучших точек на функции Розенброка, seed = 1")
    y = lambda b: 335 - 62.5 * (b + 1)
    for offset, (label, rows), color in zip((56, 397, 738), results.items(), COLORS):
        x = lambda a: offset + 62.5 * (a + 2)
        chart.text(offset + 125, 58, label, size=15)
        for tick in range(-2, 3):
            chart.line(x(tick), y(-1), x(tick), y(3))
            chart.text(x(tick), 354, tick)
        for tick in range(-1, 4):
            chart.line(x(-2), y(tick), x(2), y(tick))
            chart.text(x(-2) - 8, y(tick) + 4, tick, anchor="end")
        chart.text(x(0), 375, "x₁")
        chart.text(x(-2) - 34, y(1) + 3, "x₂")

        # На уровне c уравнение f(x)=c даёт две явные ветви по x₂.
        for level in (0.05, 0.25, 1, 4, 16, 64, 256, 1024):
            radius = np.sqrt(level)
            a = np.linspace(max(-2, 1 - radius), min(2, 1 + radius), 750)
            delta = np.sqrt(np.maximum(0, (level - (1 - a) ** 2) / 100))
            for b in (a ** 2 + delta, a ** 2 - delta):
                inside = np.flatnonzero((b >= -1) & (b <= 3))
                pieces = np.split(inside, np.flatnonzero(np.diff(inside) != 1) + 1)
                for piece in pieces:
                    if len(piece) > 1:
                        chart.path(x(a[piece]), y(b[piece]), "#a9b6c0", 1)
        a, b = rows[0]["trajectory"].T
        chart.path(x(a), y(b), color, 1.8)
        chart.dot(x(1), y(1), INK, 6, "white")
        chart.dot(x(a[0]), y(b[0]), color, 4, "white")
        chart.dot(x(a[-1]), y(b[-1]), color, 2.8)
    chart.text(520, 405, "Пустые маркеры: первая точка и известный минимум (1; 1). Цветная точка: итог поиска.")
    chart.save(target)


def save_plots(results, max_nfe):
    out = Path(__file__).resolve().parent / "img"
    out.mkdir(exist_ok=True)
    convergence(results, max_nfe, out / "convergence.svg")
    boxplot(results, out / "boxplot.svg")
    contours(results, out / "contours.svg")

