from fastapi import FastAPI, UploadFile, HTTPException
import shutil
import os
from src.predictor import Predictor

app = FastAPI(title="Heart Attack Risk Predictor")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
TMP_DIR = os.path.join(BASE_DIR, "tmp")

os.makedirs(TMP_DIR, exist_ok=True)

predictor = Predictor(MODEL_PATH, threshold=0.5)


@app.get("/health")
def health():
    return {"status": "OK"}


@app.post("/predict")
async def predict(file: UploadFile):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")

    file_path = os.path.join(TMP_DIR, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = predictor.predict(file_path)

        return {
            "status": "success",
            "predictions": result.to_dict(orient="records")
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
