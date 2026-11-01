"""Интерактивное представление готовой траектории; модель не пересчитывается."""

import numpy as np
import plotly.graph_objects as go

import params as p
from plots import COLOR, GRADE_COLORS, GRADE_NAMES


def review_details(t, levels, reviews):
    """Извлекает значения до/после из двух точек с одинаковым временем.

    simulate() записывает обе точки в момент повторения. Интерполяция
    здесь недопустима: она могла бы скрыть скачок уровня.
    """
    t = np.asarray(t, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if t.ndim != 1 or levels.ndim != 1 or len(t) != len(levels) or not len(t):
        raise ValueError('Ожидаются непустые одномерные массивы одинаковой длины.')
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(levels)):
        raise ValueError('Время и уровень должны содержать конечные числа.')
    if np.any(np.diff(t) < 0):
        raise ValueError('Массив времени должен быть упорядочен.')

    jumps = np.flatnonzero(np.diff(t) == 0)
    if len(jumps) != len(reviews):
        raise ValueError('Количество скачков траектории не совпадает с числом повторений.')
    result = []
    last = float(p.T_LEARN)
    for number, (index, (day, grade)) in enumerate(zip(jumps, reviews), start=1):
        actual_time = float(t[index])
        if int(round(actual_time)) != day:
            raise ValueError('День повторения не совпадает со скачком траектории.')
        before, after = float(levels[index]), float(levels[index + 1])
        result.append({
            'number': number, 'day': int(day), 'grade': int(grade),
            'time': actual_time, 'index': int(index),
            'before': before, 'after': after,
            'drop_pp': 100 * (after - before),
            'interval': actual_time - last,
            'next_interval': None,
        })
        last = actual_time
    for current, following in zip(result, result[1:]):
        current['next_interval'] = following['time'] - current['time']
    return result


def plot_config(scroll_zoom=True):
    return {
        'scrollZoom': bool(scroll_zoom),
        'displayModeBar': True,
        'displaylogo': False,
        'responsive': True,
        'doubleClick': 'reset',
        'modeBarButtonsToRemove': ['select2d', 'lasso2d'],
        'toImageButtonOptions': {
            'format': 'png', 'filename': 'fsrs-chart', 'scale': 2,
        },
    }


def _review_tooltip(row):
    next_text = (
        f"Через {row['next_interval']:g} дн."
        if row['next_interval'] is not None
        else 'Нет в пределах горизонта'
    )
    return (
        f"<b>Повторение №{row['number']} · день {row['day']}</b>"
        f"<br>Оценка: {row['grade']} — {GRADE_NAMES[row['grade']]}"
        f"<br>До: {row['before']:.4f} ({row['before']:.2%})"
        f"<br>После: {row['after']:.4f} ({row['after']:.2%})"
        f"<br>Падение до повторения: {row['drop_pp']:.3f} п.п."
        f"<br>После предыдущего события: {row['interval']:g} дн."
        f"<br>Следующее повторение: {next_text}"
        '<extra></extra>'
    )


def build_interactive_plot(t, levels, reviews, theta, *,
                           focus_forgetting=False, show_review_lines=True,
                           view_revision='default'):
    """Строит фигуру из исходных точек без изменения результатов simulate()."""
    t = np.asarray(t, dtype=float)
    levels = np.asarray(levels, dtype=float)
    details = review_details(t, levels, reviews)
    phase = np.where(t <= p.T_LEARN, 'Обучение', 'Забывание').astype(object)
    for row in details:
        phase[row['index']] = 'Перед повторением'
        phase[row['index'] + 1] = 'После повторения'

    fig = go.Figure()
    # Порог — отдельная серия, чтобы его можно было скрыть через легенду.
    fig.add_trace(go.Scatter(
        x=t, y=np.full(len(t), theta), mode='lines',
        line=dict(color='#d62828', dash='dash', width=1.5),
        name=f'Порог θ = {theta:g}', legendgroup='threshold', legendrank=2,
        hovertemplate='Порог: %{y:.4f}<extra></extra>',
    ))
    end_indices = np.flatnonzero(t <= p.T_LEARN)
    end_level = float(levels[end_indices[-1]]) if len(end_indices) else float(levels[0])
    fig.add_trace(go.Scatter(
        x=[p.T_LEARN, p.T_LEARN], y=[0, 1.02], mode='lines',
        line=dict(color='#888888', dash='dot', width=1.5),
        name='Конец обучения', legendgroup='learning-end', legendrank=1,
        hovertemplate=(f'<b>Конец обучения · день {p.T_LEARN:g}</b>'
                       f'<br>Уровень: {end_level:.4f} ({end_level:.2%})'
                       '<extra></extra>'),
    ))

    # В режиме x unified подсказка появляется по всей высоте вертикали.
    # add_vline() не используется: у обычных shapes нет hovertemplate.
    for grade in sorted({row['grade'] for row in details}):
        group = [row for row in details if row['grade'] == grade]
        color = GRADE_COLORS[grade]
        group_name = f'review-{grade}'
        legend_name = f'Повторение: {grade} — {GRADE_NAMES[grade]}'
        if show_review_lines:
            xs, ys, tooltips = [], [], []
            for row in group:
                tooltip = _review_tooltip(row)
                xs.extend([row['time'], row['time'], None])
                ys.extend([0, 1.02, None])
                tooltips.extend([tooltip, tooltip, ''])
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode='lines', connectgaps=False,
                line=dict(color=color, width=1.5), opacity=0.45,
                name=legend_name, legendgroup=group_name,
                legendrank=10 + grade, hovertemplate=tooltips,
            ))

    # Сохраняем обе точки скачка и линейное соединение: без сглаживания,
    # усреднения, удаления дубликатов времени и добавления новых уровней.
    customdata = [
        [str(stage), float(level * 100), f'{(level - theta) * 100:+.3f}']
        for stage, level in zip(phase, levels)
    ]
    fig.add_trace(go.Scatter(
        x=t, y=levels, mode='lines',
        line=dict(color=COLOR, width=2.5, shape='linear', simplify=False),
        name='Уровень освоения (FSRS)', legendrank=0,
        customdata=customdata,
        hovertemplate=(
            '<b>%{customdata[0]}</b>'
            '<br>День: %{x:.2f}'
            '<br>Уровень: %{y:.4f} (%{customdata[1]:.2f}%)'
            '<br>От порога: %{customdata[2]} п.п.'
            '<extra></extra>'
        ),
    ))
    for grade in sorted({row['grade'] for row in details}):
        group = [row for row in details if row['grade'] == grade]
        xs, ys, symbols, tooltips = [], [], [], []
        for row in group:
            xs.extend([row['time'], row['time']])
            ys.extend([row['before'], row['after']])
            symbols.extend(['circle-open', 'circle'])
            tooltips.extend([_review_tooltip(row)] * 2)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode='markers',
            marker=dict(color=GRADE_COLORS[grade], size=8, symbol=symbols,
                        line=dict(width=1.5, color=GRADE_COLORS[grade])),
            name=f'Повторение: {grade} — {GRADE_NAMES[grade]}',
            legendgroup=f'review-{grade}', legendrank=10 + grade,
            showlegend=not show_review_lines,
            hovertemplate=None if show_review_lines else tooltips,
            hoverinfo='skip' if show_review_lines else 'all',
        ))

    below = np.flatnonzero((t > p.T_LEARN) & (levels <= theta))
    if not reviews and len(below):
        index = below[0]
        fig.add_trace(go.Scatter(
            x=[t[index]], y=[levels[index]], mode='markers',
            marker=dict(color='#d62828', size=9, symbol='diamond'),
            name='Порог достигнут',
            hovertemplate=('<b>Первый шаг на пороге или ниже</b>'
                           '<br>День: %{x:.2f}<br>Уровень: %{y:.4f}'
                           '<extra></extra>'),
        ))

    x_range, y_range = [float(t[0]), float(t[-1])], [0, 1.02]
    post_learning = levels[t >= p.T_LEARN]
    if focus_forgetting and len(post_learning):
        low = min(float(np.min(post_learning)), float(theta))
        high = float(np.max(post_learning))
        padding = max(0.003, (high - low) * 0.15)
        x_range = [max(float(t[0]), p.T_LEARN - 0.5), float(t[-1])]
        y_range = [max(0, low - padding), min(1.02, high + padding)]

    fig.update_layout(
        template='plotly_white', height=560,
        margin=dict(l=24, r=24, t=24, b=32),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(size=14),
        hovermode='x unified', hoverdistance=8,
        hoverlabel=dict(namelength=-1, align='left', font_size=13),
        dragmode='zoom', uirevision=str(view_revision),
        legend=dict(orientation='h', x=0, y=-0.18, yanchor='top',
                    groupclick='togglegroup', font_size=12),
        xaxis=dict(title='Время, дни', type='linear', range=x_range,
                   tickmode='auto', nticks=10, fixedrange=False,
                   tickangle=0, automargin=True, hoverformat='.2f',
                   showgrid=True, gridcolor='rgba(128,128,128,0.18)',
                   showspikes=True, spikemode='across', spikesnap='cursor',
                   spikedash='dot', spikethickness=1, zeroline=False),
        yaxis=dict(title='Уровень освоения', range=y_range,
                   tickmode='auto', nticks=8, fixedrange=False,
                   automargin=True, hoverformat='.4f',
                   showgrid=True, gridcolor='rgba(128,128,128,0.18)',
                   zeroline=False),
    )
    return fig
