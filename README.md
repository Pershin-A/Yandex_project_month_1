# Heart Attack Risk Predictor

Приложение на FastAPI для предсказания риска сердечного приступа с использованием обученной модели CatBoost.

---

## 📂 Структура проекта


```
project_month_1/
├── data/
│ └── heart_train.csv # Данные для обучения
├── src/
│ ├── app.py # FastAPI приложение
│ ├── predictor.py # Класс для предсказания
│ ├── model_wrapper.py # Обертка для модели
│ ├── train_and_save_model.py # Скрипт для обучения модели
│ ├── utils.py # Утилиты для предобработки данных
│ └── trainer.py # Класс тренера модели
├── model.pkl # Сохранённая модель (генерируется после обучения)
├── tmp/ # Временная папка для загруженных CSV
└── README.md
```

---

## ⚙️ Установка

### 1. Клонируем репозиторий
```
git clone <URL_репозитория>
cd project_month_1
```

2. Создаём и активируем виртуальное окружение
```
conda create -n fastAPIenv python=3.11 -y
conda activate fastAPIenv
```


или через `venv`:

```
python -m venv fastAPIenv
fastAPIenv\Scripts\activate     # Windows
source fastAPIenv/bin/activate  # Linux/Mac
```

3. Устанавливаем зависимости
```
pip install -r requirements.txt
```


Пример содержимого requirements.txt:

```
fastapi
uvicorn
pandas
scikit-learn
catboost
joblib
```

🏋️‍♂️ Обучение модели

Перед запуском API необходимо обучить модель на data/heart_train.csv:

```
python -m src.train_and_save_model
```

Скрипт:

* Предобрабатывает данные

* Обучает CatBoostClassifier

* Сохраняет модель в model.pkl

🚀 Запуск API

Запускаем сервер FastAPI:

```
uvicorn src.app:app --reload
```

API будет доступно по адресу:

```
http://127.0.0.1:8000
```

* Проверка здоровья сервиса: GET /health

* Swagger-документация: http://127.0.0.1:8000/docs

* OpenAPI JSON: http://127.0.0.1:8000/openapi.json

📊 Предсказание риска сердечного приступа

Отправляем CSV файл с данными пациентов на endpoint /predict:

curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@heart_test.csv;type=text/csv"


Пример ответа:
```
{
  "status": "success",
  "predictions": [
    {
      "prediction": 0,
      "probability": 0.1428
    },
    {
      "prediction": 1,
      "probability": 0.6040
    }
  ]
}
```

* prediction — 0 = низкий риск, 1 = высокий риск

* probability — вероятность, рассчитанная моделью

⚡ Примечания

* Тестовый CSV должен содержать точно такие же столбцы и порядок, как указано в TRAIN_COLUMNS в utils.py.

* Модель ожидает числовые значения; категориальные признаки уже преобразованы.

* Если обновите TRAIN_COLUMNS — необходимо переобучить модель перед предсказаниями.