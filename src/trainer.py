import joblib


class Trainer:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def fit(self, X, y):
        self.pipeline.fit(X, y)

    def save(self, path: str):
        joblib.dump(self.pipeline, path)
