import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from catboost import CatBoostClassifier

from src.utils import select_columns, cast_types
from src.model_wrapper import ModelWrapper

TARGET = 'Heart Attack Risk (Binary)'

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "heart_train.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")



if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Train file not found: {DATA_PATH}")

    
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["Unnamed: 0", "index"], errors="ignore")

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in dataset")

    y = df[TARGET]

    DROP_COLUMNS = [TARGET, 'Diet', 'Gender', 'id']
    X = df.drop(columns=DROP_COLUMNS, errors="ignore")

    # КРИТИЧЕСКО: одинаковый preprocessing как в predict
    X = X.drop(columns=["Unnamed: 0", "index"], errors="ignore")
    X = select_columns(X)
    X = cast_types(X)

    print("Final train columns:", list(X.columns))

    # модель отдельно
    model = CatBoostClassifier(
        loss_function='Logloss',
        random_seed=42,
        verbose=False,
        depth=8,
        iterations=1000,
        learning_rate=0.11875279537736541,
        l2_leaf_reg=7.311518285485084
    )
    
    model.fit(X, y)


    wrapped_model = ModelWrapper(model)

    joblib.dump(wrapped_model, MODEL_PATH)
    print(f"Model successfully trained and saved to: {MODEL_PATH}")
