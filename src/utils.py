import pandas as pd

TRAIN_COLUMNS = [
    'Age', 'Cholesterol', 'Heart rate', 'Obesity',
    'Exercise Hours Per Week', 'Stress Level', 'Sedentary Hours Per Day',
    'Income', 'BMI', 'Triglycerides', 'Physical Activity Days Per Week',
    'Sleep Hours Per Day', 'Blood sugar', 'CK-MB', 'Troponin',
    'Systolic blood pressure', 'Diastolic blood pressure'
]

NUMERIC_COLUMNS = [
    'Age', 'Cholesterol', 'Heart rate',
    'Exercise Hours Per Week', 'Stress Level', 'Sedentary Hours Per Day',
    'Income', 'BMI', 'Triglycerides',
    'Physical Activity Days Per Week', 'Sleep Hours Per Day',
    'Blood sugar', 'CK-MB', 'Troponin',
    'Systolic blood pressure', 'Diastolic blood pressure'
]

CATEGORICAL_COLUMNS = ['Obesity']

CHANGE_TYPE_COLUMNS = ['Obesity', 'Physical Activity Days Per Week', 'Stress Level']


def select_columns(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")

    missing_cols = set(TRAIN_COLUMNS) - set(X.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in input data: {missing_cols}")

    return X[TRAIN_COLUMNS].copy()


def cast_types(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()

    for col in CHANGE_TYPE_COLUMNS:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0).astype(int)

    return X
