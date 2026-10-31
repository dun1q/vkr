import math


# ---------- FSRS-6 ----------

def fsrs_factor(w):
    """Коэффициент, при котором R(S, S) = 0.9."""
    return 0.9 ** (-1 / w[20]) - 1


def fsrs_R(t, S, w):
    """Вероятность вспомнить через t дней при стабильности S: (1 + factor*t/S)^(-w20)."""
    return (1 + fsrs_factor(w) * t / S) ** (-w[20])


def fsrs_interval(S, r, w):
    """Через сколько дней вероятность вспомнить упадёт до r (обратная к fsrs_R)."""
    return S / fsrs_factor(w) * (r ** (-1 / w[20]) - 1)


def fsrs_init(G, w):
    """Начальные стабильность и сложность после первой оценки G (1..4)."""
    S = w[G - 1]
    D = w[4] - math.exp(w[5] * (G - 1)) + 1
    return S, min(max(D, 1), 10)


def fsrs_next_D(D, G, w):
    """Новая сложность: сдвиг по оценке, линейное затухание, возврат к среднему."""
    dD = -w[6] * (G - 3)
    D1 = D + dD * (10 - D) / 9
    D0_easy = w[4] - math.exp(w[5] * 3) + 1          # D0(4)
    D2 = w[7] * D0_easy + (1 - w[7]) * D1
    return min(max(D2, 1), 10)


def fsrs_recall_S(D, S, R, G, w):
    """Новая стабильность после успешного вспоминания (G = 2, 3, 4)."""
    hard = w[15] if G == 2 else 1
    easy = w[16] if G == 4 else 1
    growth = math.exp(w[8]) * (11 - D) * S ** (-w[9]) * (math.exp(w[10] * (1 - R)) - 1)
    return S * (growth * hard * easy + 1)


def fsrs_forget_S(D, S, R, w):
    """Новая стабильность после провала (G = 1). Не может стать больше прежней."""
    S_f = w[11] * D ** (-w[12]) * ((S + 1) ** w[13] - 1) * math.exp(w[14] * (1 - R))
    return min(S_f, S)


def fsrs_next_S(D, S, R, G, w):
    """Новая стабильность после повторения с оценкой G (1..4)."""
    if G == 1:
        return fsrs_forget_S(D, S, R, w)
    return fsrs_recall_S(D, S, R, G, w)
