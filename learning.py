import numpy as np


def logistic(t, L_max, k, t0):
    """Логистическая модель: медленный старт, быстрый рост, выход на плато L_max."""
    return L_max / (1 + np.exp(-k * (t - t0)))
