import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import params as p
from learning import logistic

COLOR = '#e76f51'
GRADE_COLORS = {1: '#d62828', 2: '#f4a261', 3: '#2a9d8f', 4: '#264653'}
GRADE_NAMES = {1: 'забыл', 2: 'трудно', 3: 'хорошо', 4: 'легко'}


def _finish(ax, title, path):
    ax.set_title(title)
    ax.set_xlabel('Время, дни')
    ax.set_ylabel('Уровень освоения')
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


def draw(ax, t, L, reviews, theta):
    """Кривая уровня, порог, конец обучения и повторения, раскрашенные по оценке."""
    ax.plot(t, L, color=COLOR, label='Уровень освоения (FSRS)')
    ax.axvline(p.T_LEARN, ls=':', color='gray', label='Конец обучения')
    ax.axhline(theta, ls='--', color='red', label=f'Порог θ = {theta}')
    shown = set()
    for day, G in reviews:
        label = f'Повторение: {G} — {GRADE_NAMES[G]}' if G not in shown else None
        shown.add(G)
        ax.axvline(day, color=GRADE_COLORS[G], alpha=0.5, label=label)


def plot_learning(path):
    """График 1: логистическая модель обучения."""
    t = np.linspace(0, p.T_LEARN, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t, logistic(t, p.L_MAX, p.K, p.T0), label='Логистическая кривая', color='#264653')
    ax.axhline(p.L_MAX, ls=':', color='black', label='Потолок L_max')
    ax.plot(p.T0, p.L_MAX / 2, 'o', color='#264653')
    ax.annotate(f't₀ = {p.T0}: самый быстрый рост', (p.T0, p.L_MAX / 2),
                xytext=(10, -15), textcoords='offset points')
    _finish(ax, 'Модель обучения', path)


def plot_learning_forgetting(t, L, path):
    """График 2: обучение, затем забывание без повторений."""
    fig, ax = plt.subplots(figsize=(10, 5))
    draw(ax, t, L, [], p.THETA)
    below = np.where((t > p.T_LEARN) & (L <= p.THETA))[0]
    if len(below):
        i = below[0]
        ax.plot(t[i], L[i], 'o', color='red')
        ax.annotate(f'порог достигнут\nна {t[i]:.1f} день', (t[i], L[i]),
                    xytext=(10, 15), textcoords='offset points')
    _finish(ax, 'Обучение и забывание без повторений', path)


def plot_reviews(t, L, reviews, title, path):
    """Графики 3–4: повторения с заданными оценками."""
    fig, ax = plt.subplots(figsize=(11, 5))
    draw(ax, t, L, reviews, p.THETA)
    _finish(ax, f'{title} (повторений: {len(reviews)})', path)
