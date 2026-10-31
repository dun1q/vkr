import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import params as p
from plots import draw, GRADE_NAMES
from simulation import learning_phase, simulate

st.set_page_config(page_title='Модель FSRS', layout='wide')

GRADES = [1, 2, 3, 4]
fmt = lambda G: f'{G} — {GRADE_NAMES[G]}'

_, _, L_END = learning_phase()            # уровень в конце обучения (параметры по умолчанию)
THETA_MAX = float(np.floor((L_END - 0.01) * 100) / 100)

# ---------- Левая панель: общие параметры ----------
with st.sidebar:
    st.header('Параметры')
    theta = st.number_input(
        f'Порог θ (от 0.05 до {THETA_MAX})', min_value=0.05, max_value=THETA_MAX,
        value=p.THETA, step=0.05,
        help='Уровень освоения, ниже которого знания не должны опускаться. '
             f'Должен быть меньше уровня в конце обучения ({L_END:.2f}).')

    with_reviews = st.checkbox('Моделировать повторения', value=False,
                               help='Без повторений строится чистое забывание после обучения.')

    st.subheader('Оценки студента')
    g0 = st.selectbox(
        'После обучения', GRADES, index=GRADES.index(p.FSRS_GRADES[0]), format_func=fmt,
        help='Задаёт начальную стабильность S₀ = w[G−1] и сложность D₀. '
             'Все 21 вес FSRS — значения по умолчанию.')

# оценки повторений берём из уже выбранных полей (при первом запуске — по умолчанию)
grades = [g0] + [st.session_state.get(f'g{i}', p.FSRS_GRADE) for i in range(1, p.MAX_REVIEWS + 1)]


# ---------- Валидация (дублирует ограничения полей на случай некорректных значений) ----------
def validate(theta, grades):
    errors = []
    if not 0 < theta < L_END:
        errors.append(f'Порог должен быть больше 0 и меньше уровня в конце обучения ({L_END:.2f}).')
    if any(G not in GRADES for G in grades):
        errors.append('Оценки должны быть от 1 до 4.')
    return errors


# ---------- Правая часть: график ----------
st.title('Обучение и забывание: FSRS')
errors = validate(theta, grades)
if errors:
    for e in errors:
        st.error(e)
    st.stop()

t, L, reviews = simulate(with_reviews=with_reviews, theta=theta, grades=grades)

# поля оценок для каждого повторения, которое случилось
if with_reviews and reviews:
    with st.sidebar:
        for i, (day, _) in enumerate(reviews, start=1):
            st.selectbox(f'Повторение {i} (день {day})', GRADES,
                         index=GRADES.index(p.FSRS_GRADE), format_func=fmt, key=f'g{i}')
        st.caption('1 — провал: стабильность падает. После любого повторения '
                   'уровень восстанавливается, меняется только скорость забывания.')

fig, ax = plt.subplots(figsize=(11, 5))
draw(ax, t, L, reviews, theta)

below = np.where((t > p.T_LEARN) & (L <= theta))[0]
if not with_reviews and len(below):
    i = below[0]
    ax.plot(t[i], L[i], 'o', color='red')
    ax.annotate(f'порог достигнут\nна {t[i]:.1f} день', (t[i], L[i]),
                xytext=(10, 15), textcoords='offset points')

ax.set_xlabel('Время, дни')
ax.set_ylabel('Уровень освоения')
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)

if with_reviews:
    if reviews:
        st.write(f'**Повторений за {p.HORIZON} дней:** {len(reviews)}. Дни: '
                 + ', '.join(f'{d} ({GRADE_NAMES[G]})' for d, G in reviews))
        if len(reviews) == p.MAX_REVIEWS:
            st.warning(f'Достигнут предел в {p.MAX_REVIEWS} повторений.')
    else:
        st.write(f'За {p.HORIZON} дней повторения не понадобились.')
elif len(below):
    st.write(f'**Порог достигнут на {t[below[0]]:.1f} день.**')
else:
    st.write(f'За {p.HORIZON} дней уровень не опустился до порога.')

st.caption(f'Обучение (по умолчанию): {p.T_LEARN} дней, L_max = {p.L_MAX}, '
           f'k = {p.K}, t₀ = {p.T0}. Горизонт: {p.HORIZON} дней. '
           'Дни повторений округляются вниз.')
