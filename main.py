import os

from simulation import simulate
import plots

OUT = 'output'
os.makedirs(OUT, exist_ok=True)


def report(name, reviews):
    days = ', '.join(f'{d} (G={G})' for d, G in reviews)
    print(f'{name}: {len(reviews)} повторений; дни: {days}')


# 1. Модель обучения
plots.plot_learning(f'{OUT}/1_learning.png')

# 2. Обучение и забывание без повторений
t, L, _ = simulate(with_reviews=False)
plots.plot_learning_forgetting(t, L, f'{OUT}/2_learning_forgetting.png')

# 3. Повторения, на каждом оценка «хорошо»
t, L, reviews = simulate()
plots.plot_reviews(t, L, reviews, 'Повторения: везде «хорошо»', f'{OUT}/3_reviews_good.png')
report('Везде «хорошо»', reviews)

# 4. Повторения с провалом на первом повторении
grades = [3, 1]
t, L, reviews = simulate(grades=grades)
plots.plot_reviews(t, L, reviews, 'Повторения: провал на 1-м повторении',
                   f'{OUT}/4_reviews_lapse.png')
report('С провалом', reviews)

print(f'Графики сохранены в папку {OUT}/')
