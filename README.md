# Matrix Factorization Recommender System

Проект реализует рекомендательную систему для MovieLens 1M на основе матричной факторизации. Внутри есть две модели:

- SVD: регуляризованный baseline по пользователям/фильмам плюс усеченное SVD через `scipy.sparse.linalg.svds`.
- PMF: вероятностная матричная факторизация с bias-термами, SGD, L2-регуляризацией и early stopping.

Результаты обучения сохраняются в `reports/`, а интерактивный интерфейс запускается через Streamlit.

## Структура

```text
.
├── app.py
├── train.py
├── requirements.txt
├── requirement.txt
├── Movie_Recommender_System.ipynb
├── data/
│   ├── ratings.dat
│   ├── users.dat
│   └── movies.dat
├── models/
│   ├── svd_model.py
│   └── pmf_model.py
├── utils/
│   ├── data_loader.py
│   ├── matrix_creation.py
│   └── recommendation.py
├── processed/
│   ├── user_item_matrix.csv
│   ├── mappings.json
│   ├── train_ratings.csv
│   └── test_ratings.csv
└── reports/
    ├── model_metrics.json
    ├── svd_predictions.npy
    ├── pmf_predictions.npy
    ├── pmf_convergence.png
    ├── rmse_comparison.png
    ├── predicted_vs_actual.png
    ├── user_comparison.png
    ├── top_recommendations.png
    ├── movie_similarity_heatmap.png
    └── pmf_factors/
```

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Проверка основных зависимостей:

```bash
python -c "import numpy, pandas, scipy, streamlit, matplotlib"
```

## Обучение и отчеты

Одна команда скачивает MovieLens 1M, готовит данные, обучает SVD и PMF, считает метрики и строит графики:

```bash
python train.py
```

Датасет загружается автоматически с GroupLens в `data/`. Разбиение train/test воспроизводимое: `random_state = 42`.

После запуска должны появиться:

- `processed/user_item_matrix.csv` - нормализованная user-item матрица.
- `reports/model_metrics.json` - RMSE для baseline, SVD и PMF.
- `reports/svd_predictions.npy` и `reports/pmf_predictions.npy` - предсказания для всех пользователей и фильмов.
- `reports/pmf_factors/U.npy`, `reports/pmf_factors/V.npy` - латентные факторы пользователей и фильмов.
- `reports/pmf_convergence.png` - train/validation MSE по эпохам.
- `reports/rmse_comparison.png`, `reports/predicted_vs_actual.png`, `reports/user_comparison.png`, `reports/top_recommendations.png`.
- `reports/user_<id>_recommendations.csv` - рекомендации для трех проверочных пользователей.

## Запуск интерфейса

```bash
streamlit run app.py
```

Если команда `streamlit` не находится в `PATH`, используйте эквивалент:

```bash
python -m streamlit run app.py
```

В интерфейсе можно выбрать `User ID`, увидеть историю высоких оценок пользователя, рекомендации SVD и PMF, а также сравнение предсказанных оценок. Если введен неизвестный пользователь, приложение показывает ошибку и не падает.

## Подход

1. Данные MovieLens очищаются от пропусков и приводятся к числовым типам.
2. Создаются стабильные индексы пользователей и фильмов.
3. SVD обучается на разреженной матрице остатков после регуляризованного baseline. Это снижает влияние пользовательских и предметных смещений.
4. PMF обучается по наблюдаемым рейтингам. В модель входят глобальное среднее, bias пользователя, bias фильма и произведение латентных факторов.
5. Переобучение контролируется L2-регуляризацией, validation MSE и early stopping. Остановка оправдана, когда validation RMSE перестает улучшаться несколько эпох подряд.
6. Рекомендации фильтруют уже просмотренные фильмы и возвращают top-N с максимальной предсказанной оценкой.

## Интерпретируемость

Глобальная интерпретируемость сохраняется в `reports/latent_factor_analysis.csv`: для нескольких PMF-факторов показаны фильмы с наибольшими и наименьшими весами. Это помогает понять, какие жанровые или стилевые группы кодирует фактор.

Локальная интерпретируемость добавляется в `reports/user_<id>_recommendations.csv`: для рекомендаций PMF указаны общие жанры с понравившимися фильмами пользователя и похожие фильмы по cosine similarity в латентном пространстве.

Дополнительно `reports/movie_similarity_heatmap.png` показывает матрицу похожести популярных фильмов по PMF-факторам.

## Ноутбук

`Movie_Recommender_System.ipynb` содержит краткий EDA-план: загрузка MovieLens, статистика рейтингов, распределения, популярные фильмы и просмотр итоговых метрик. Основной воспроизводимый пайплайн находится в `train.py`.
