import numpy as np
import streamlit as st

import params as p
from plots import GRADE_NAMES
from interactive_plots import build_interactive_plot, plot_config, review_details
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

# ---------- Интерактивное отображение (расчёт модели не меняется) ----------
with st.expander('Настройки графика', expanded=False):
    focus_forgetting = st.checkbox(
        'Детали забывания', value=False,
        help='Увеличить область после обучения по обеим осям. '
             'Все исходные точки сохраняются.')
    show_review_lines = st.checkbox('Показывать вертикальные линии повторений', value=True)
    scroll_zoom = st.checkbox('Масштабировать колёсиком мыши', value=True)

st.session_state.setdefault('chart_view_revision', 0)
if st.button('Сбросить масштаб', help='Вернуться к исходному виду выбранного режима.'):
    st.session_state.chart_view_revision += 1

view_revision = repr((theta, with_reviews, tuple(grades), focus_forgetting,
                      show_review_lines, st.session_state.chart_view_revision))
fig = build_interactive_plot(
    t, L, reviews, theta,
    focus_forgetting=focus_forgetting,
    show_review_lines=show_review_lines,
    view_revision=view_revision,
)
config = plot_config(scroll_zoom)
st.plotly_chart(fig, width='stretch', config=config, key='fsrs-trajectory')
st.caption(
    'Наведи на кривую или вертикаль повторения — появятся значения. '
    'Выдели мышью прямоугольник, чтобы приблизить область сразу по двум осям. '
    'Колёсико — приблизить/отдалить; «Pan» на панели — перемещать график. '
    'Двойной щелчок или «Сбросить масштаб» — исходный вид. '
    'Деления осей подстраиваются автоматически. Клик по легенде скрывает серию.')

below = np.where((t > p.T_LEARN) & (L <= theta))[0]
details = review_details(t, L, reviews)
if details:
    with st.expander('Подробности повторений', expanded=False):
        st.dataframe([
            {
                '№': row['number'],
                'День': row['day'],
                'Оценка': fmt(row['grade']),
                'До': f"{row['before']:.4f} ({row['before']:.2%})",
                'После': f"{row['after']:.4f} ({row['after']:.2%})",
                'Падение, п.п.': round(row['drop_pp'], 3),
                'Интервал, дней': row['interval'],
            }
            for row in details
        ], hide_index=True, width='stretch')
        st.caption('Интервал — от конца обучения либо предыдущего повторения. '
                   'Падение — разница между восстановленным уровнем и уровнем до повторения, '
                   'в процентных пунктах (не относительных процентах).')

with st.expander('Сохранить график', expanded=False):
    st.caption('HTML сохраняет интерактивность и открывается без интернета. '
               'Для PNG нажми значок камеры на панели графика. '
               'HTML открывается в исходном масштабе выбранного режима; '
               'текущий масштаб браузера сохраняется только в PNG.')
    st.download_button(
        'Скачать интерактивный HTML',
        data=fig.to_html(full_html=True, include_plotlyjs=True, config=config),
        file_name='fsrs-chart.html', mime='text/html',
    )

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
