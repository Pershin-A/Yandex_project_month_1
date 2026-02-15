import joblib
import pandas as pd
import os

from src.utils import select_columns, cast_types


class Predictor:
    def __init__(self, model_path: str, threshold: float = 0.5):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.model = joblib.load(model_path)
        self.threshold = threshold

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:

        drop_cols = [
                    "Gender",
                    "Diet",
                    "id",
                    "Unnamed: 0"
                ]
        df = df.drop(columns=drop_cols, errors="ignore")

        # 2. Оставляем только нужные колонки в правильном порядке
        df = select_columns(df)

        # 3. Приведение типов (как при обучении)
        df = cast_types(df)

        return df

    def predict(self, file_path: str) -> pd.DataFrame:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Читаем CSV
        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError("Input CSV is empty")

        # Препроцессинг
        X = self._preprocess(df)

        # Предсказания
        probs = self.model.predict_proba(X)[:, 1]
        preds = (probs >= self.threshold).astype(int)

        # Возвращаем результат
        result = pd.DataFrame({
            "prediction": preds,
            "probability": probs
        })

        return result
