import math
import numpy as np

import params as p
from learning import logistic
from forgetting import fsrs_R, fsrs_init, fsrs_next_D, fsrs_next_S, fsrs_interval


def learning_phase():
    """Фаза обучения по логистической кривой. Возвращает время, уровень и уровень в конце."""
    t = np.arange(0, p.T_LEARN + p.DT / 2, p.DT)
    L = logistic(t, p.L_MAX, p.K, p.T0)
    return t, L, L[-1]


def grade_at(grades, i):
    """Оценка номер i (0 — после обучения, 1.. — повторения); если её нет, оценка по умолчанию."""
    return grades[i] if i < len(grades) else p.FSRS_GRADE


def next_review(t_last, S, theta, L_end, w):
    """День следующего повторения: когда уровень дойдёт до порога, с округлением вниз.
    Не раньше чем через 1 день."""
    interval = fsrs_interval(S, theta / L_end, w)
    return t_last + max(1, math.floor(interval))


def simulate(with_reviews=True, theta=None, grades=None):
    """Траектория одного студента: обучение, затем забывание по FSRS с повторениями.

    grades: список оценок 1..4 — первая после обучения, дальше по одной на повторение.
    Параметры, не переданные явно, берутся из params.py.
    Возвращает массив времени, массив уровня и список повторений (день, оценка).
    """
    theta = p.THETA if theta is None else theta
    grades = p.FSRS_GRADES if grades is None else grades
    w = p.FSRS_W

    t_learn, L_learn, L_end = learning_phase()
    times = list(t_learn)
    levels = list(L_learn)
    reviews = []

    # начальное состояние по оценке после обучения
    S, D = fsrs_init(grade_at(grades, 0), w)
    t_last = p.T_LEARN
    t_review = next_review(t_last, S, theta, L_end, w)

    t = p.T_LEARN
    while t < p.HORIZON:
        t = round(t + p.DT, 10)
        level = L_end * fsrs_R(t - t_last, S, w)

        # повторение в назначенный день
        if with_reviews and t >= t_review and len(reviews) < p.MAX_REVIEWS:
            G = grade_at(grades, len(reviews) + 1)
            times.append(t)
            levels.append(level)                # уровень перед повторением
            reviews.append((int(round(t)), G))
            R = level / L_end
            D_new = fsrs_next_D(D, G, w)
            S = fsrs_next_S(D, S, R, G, w)
            D = D_new
            t_last = t
            t_review = next_review(t_last, S, theta, L_end, w)
            level = L_end                       # повторение восстанавливает уровень

        times.append(t)
        levels.append(level)

    return np.array(times), np.array(levels), reviews
